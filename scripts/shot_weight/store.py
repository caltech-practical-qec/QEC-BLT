"""
The study's shards and decode records on disk.

A shard is a range of one bin's rounds: the shots, the truth, the drawn
mechanisms and each shot's weight
(`<root>/shots/weight_b<lo>_<tag>_r<from>-<to>.npz`). A record is one decoder's
outcome on a shard (`<root>/records/<decoder>/<shard>`). Bit arrays are packed
(little bit order), mechanisms are CSR, meta is JSON. A `LossShard` also holds
each shot's loss flags, loss locations and fired coins. The functions that name
or list shards take the design module, `weight` (the default) or `loss_design`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from scripts.shot_weight import weight

#: The label of a shot no stage accepted (`alg_decoder.protocol`).
NONE = "none"

Bits = npt.NDArray[np.bool_]


def _pack(a: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    return np.packbits(np.asarray(a, dtype=bool), axis=1, bitorder="little")


def _unpack(a: npt.NDArray[np.uint8], n: int) -> Bits:
    return np.unpackbits(a, axis=1, count=n, bitorder="little").astype(bool)


def _write(path: Path, **arrays: Any) -> Path:
    """Write an `.npz` atomically: a temporary file renamed into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    return path


def shard_name(basis: str, lo: int, start: int, stop: int, design: Any = weight) -> str:
    """Name the shard of rounds `[start, stop)` of a bin of `design`."""
    return f"weight_b{lo:03d}_{design.tag(basis, lo)}_r{start:06d}-{stop:06d}"


def shard_rounds(path: Path) -> tuple[int, int]:
    """Read a shard's round range off its name."""
    start, stop = Path(path).stem.rsplit("_r", 1)[1].split("-")
    return int(start), int(stop)


def bin_shards(root: Path, basis: str, lo: int, design: Any = weight) -> list[Path]:
    """List the shards of a bin of `design` under `root`, in round order."""
    name = f"weight_b{lo:03d}_{design.tag(basis, lo)}_r*.npz"
    return sorted((Path(root) / "shots").glob(name))


def _csr(indptr: Any, indices: Any, columns: int) -> sp.csr_matrix:
    """A bool CSR matrix from its index arrays."""
    return sp.csr_matrix(
        (np.ones(indices.shape[0], dtype=bool), indices, indptr),
        shape=(indptr.shape[0] - 1, columns),
    )


@dataclasses.dataclass
class Shard:
    """
    Labeled shots of one bin.

    Attributes:
        det, obs: bool, the shots as a decoder sees them (FLIP), and the truth.
        pauli: bool CSR `[n, n_mech]` the drawn mechanisms.
        weight: int64 `[n]` each shot's greedy w(d).
        drawn: int64 `[n]` its number of drawn mechanisms.
        meta: the bin, its rate, rounds, seed and sources.

    """

    det: Bits
    obs: Bits
    pauli: sp.csr_matrix
    weight: npt.NDArray[np.int64]
    drawn: npt.NDArray[np.int64]
    meta: dict[str, Any]

    @property
    def n(self) -> int:
        """Number of shots."""
        return int(self.det.shape[0])

    def save(self, path: Path) -> Path:
        """Write the shard."""
        meta = dict(
            self.meta,
            n_det=int(self.det.shape[1]),
            n_obs=int(self.obs.shape[1]),
            n_mech=int(self.pauli.shape[1]),
        )
        return _write(
            path,
            det=_pack(self.det),
            obs=_pack(self.obs),
            pauli_indptr=self.pauli.indptr.astype(np.int64),
            pauli_indices=self.pauli.indices.astype(np.int32),
            weight=self.weight.astype(np.int64),
            drawn=self.drawn.astype(np.int64),
            meta=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: Path) -> Shard:
        """Read a shard `save` wrote."""
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            ip, idx = z["pauli_indptr"], z["pauli_indices"]
            pauli = sp.csr_matrix(
                (np.ones(idx.shape[0], dtype=bool), idx, ip),
                shape=(ip.shape[0] - 1, meta["n_mech"]),
            )
            return cls(
                det=_unpack(z["det"], meta["n_det"]),
                obs=_unpack(z["obs"], meta["n_obs"]),
                pauli=pauli,
                weight=z["weight"],
                drawn=z["drawn"],
                meta=meta,
            )


def shard_atoms(path: Path) -> npt.NDArray[np.int64] | None:
    """
    Give the atoms each shot of a shard lost, None for a loss-free shard: the
    locations it holds (`LossShard.atoms`).
    """
    with np.load(path) as z:
        if "loc_indptr" not in z.files:
            return None
        return np.diff(z["loc_indptr"]).astype(np.int64)


@dataclasses.dataclass
class LossShard(Shard):
    """
    Labeled shots with atom loss of one bin (`loss_model`).

    Attributes:
        lost: bool `[n, n_meas]` the loss flags, as a decoder sees them.
        locations: bool CSR `[n, n_loc]` each shot's loss locations.
        coins: bool CSR `[n, n_loss]` the loss mechanisms that fired.
        atoms: int64 `[n]` the atoms each shot lost: the number of loss
            locations it holds, one per wire, so each lost atom counts once
            (`load` derives it from the locations, not the stored field).
        absorbed: int64 `[n]` its drawn Pauli mechanisms that lie in its gauge.
        in_class: bool `[n]` the weight search's pattern has the true error's
            observables up to the gauge.

    """

    lost: Bits
    locations: sp.csr_matrix
    coins: sp.csr_matrix
    atoms: npt.NDArray[np.int64]
    absorbed: npt.NDArray[np.int64]
    in_class: Bits

    def save(self, path: Path) -> Path:
        """
        Write the shard.

        Raises:
            ValueError: If `atoms` is not the locations each shot holds.

        """
        meta = dict(
            self.meta,
            n_det=int(self.det.shape[1]),
            n_obs=int(self.obs.shape[1]),
            n_mech=int(self.pauli.shape[1]),
            n_meas=int(self.lost.shape[1]),
            n_loc=int(self.locations.shape[1]),
            n_loss=int(self.coins.shape[1]),
        )
        pauli, locs, coins = (
            sp.csr_matrix(m) for m in (self.pauli, self.locations, self.coins)
        )
        for m in (pauli, locs, coins):
            m.sort_indices()
        atoms = np.diff(locs.indptr).astype(np.int64)
        if not np.array_equal(self.atoms, atoms):
            raise ValueError("atoms lost must be the locations each shot holds")
        return _write(
            path,
            det=_pack(self.det),
            obs=_pack(self.obs),
            lost=_pack(self.lost),
            pauli_indptr=pauli.indptr.astype(np.int64),
            pauli_indices=pauli.indices.astype(np.int32),
            loc_indptr=locs.indptr.astype(np.int64),
            loc_indices=locs.indices.astype(np.int32),
            coin_indptr=coins.indptr.astype(np.int64),
            coin_indices=coins.indices.astype(np.int32),
            weight=self.weight.astype(np.int64),
            drawn=self.drawn.astype(np.int64),
            atoms=atoms,
            absorbed=self.absorbed.astype(np.int64),
            in_class=self.in_class.astype(bool),
            meta=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: Path) -> LossShard:
        """Read a shard `save` wrote."""
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            return cls(
                det=_unpack(z["det"], meta["n_det"]),
                obs=_unpack(z["obs"], meta["n_obs"]),
                pauli=_csr(z["pauli_indptr"], z["pauli_indices"], meta["n_mech"]),
                weight=z["weight"],
                drawn=z["drawn"],
                meta=meta,
                lost=_unpack(z["lost"], meta["n_meas"]),
                locations=_csr(z["loc_indptr"], z["loc_indices"], meta["n_loc"]),
                coins=_csr(z["coin_indptr"], z["coin_indices"], meta["n_loss"]),
                atoms=np.diff(z["loc_indptr"]).astype(np.int64),
                absorbed=z["absorbed"],
                in_class=z["in_class"],
            )


@dataclasses.dataclass
class Record:
    """
    One decoder's outcome on a shard, row-aligned with it.

    Attributes:
        decoder: its name (the cascade's, or "ml").
        pred: bool `[n, n_obs]` the predicted observables.
        wrong: bool `[n]` pred differs from the truth.
        tier: str `[n]` the accepting stage, `NONE` where no stage accepted
            (the ML: "ml").
        iters: int32 `[n]` the accepting stage's iterations where the decoder
            reports them, -1 otherwise.
        sure: bool `[n]` the ML only: the smallest observable logit clears the
            margin of the record's meta (all True for a cascade).
        meta: the decoder's identity and sources.

    """

    decoder: str
    pred: Bits
    wrong: Bits
    tier: npt.NDArray[np.str_]
    iters: npt.NDArray[np.int32]
    sure: Bits
    meta: dict[str, Any]

    def save(self, path: Path) -> Path:
        """Write the record."""
        meta = dict(self.meta, decoder=self.decoder, n_obs=int(self.pred.shape[1]))
        return _write(
            path,
            pred=_pack(self.pred),
            wrong=self.wrong,
            tier=self.tier.astype("U32"),
            iters=self.iters,
            sure=self.sure,
            meta=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: Path) -> Record:
        """Read a record `save` wrote."""
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            return cls(
                decoder=meta["decoder"],
                pred=_unpack(z["pred"], meta["n_obs"]),
                wrong=z["wrong"],
                tier=z["tier"],
                iters=z["iters"],
                sure=z["sure"],
                meta=meta,
            )
