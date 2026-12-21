"""
The shots of the sub-layer order test, and the records its decodes write.

Whole 12-round shots of the gross code's memory with atom loss (one-bit
teleportation every 4 rounds), X and Z memory, in blocks of 250, read (never
written) from the prior-mismatch study's run directory (`--shots`):

    <shots>/dems/<point>/noisy_circuit.stim       the point's noisy circuit
    <shots>/oracle/<tag>/<point>/block_*.npz      det, lost (packed bits), obs

A point's name carries its stored rate `per`: every Pauli channel at `per`,
every gate's loss at `per`, idling at a tenth of both. The paper's p counts
both, `2 per` (`paper_p`).

A decode writes one record per block in a directory of its own (`--records`):
`<records>/<arm>/<point>/block_*.npz` (`pred`, `tier`, `meta`). A record's
`meta` names the decoder and the code that wrote it (`IDENTITY`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

#: The stored rates and each one's blocks a memory.
RATES = {0.002: 400, 0.0025: 160, 0.003: 32}
BASES = ("X", "Z")
#: The label of a shot no stage accepted (`alg_decoder.protocol`).
NONE = "none"
#: The keys of a record's meta that name what wrote it (`order_decode`): the
#: commit of the tree the decoder was imported from, whether that tree's
#: `src/` had uncommitted changes, and the decoder config's digest.
IDENTITY = ("commit", "dirty", "decoder_digest")

Array = npt.NDArray[Any]


def paper_p(per: float) -> float:
    """Give the paper's p of a stored rate: its Pauli and its loss rate summed."""
    return 2.0 * per


def point_name(basis: str, per: float) -> str:
    """Name a point's directory (the prior-mismatch study's `points.tag`)."""
    return (
        f"gross144_{basis.lower()}_r12_onebit4_dep{per:g}_ls{per:g}"
        f"_l2{per:g}_c0.5_li{per / 10:g}"
    )


def point_dir(shots: Path, basis: str, per: float, tag: str = "fig2") -> Path:
    """Give the directory that holds a point's blocks."""
    return Path(shots) / "oracle" / tag / point_name(basis, per)


def circuit_path(shots: Path, basis: str, per: float) -> Path:
    """Give a point's noisy circuit."""
    return Path(shots) / "dems" / point_name(basis, per) / "noisy_circuit.stim"


def load_context(shots: Path, basis: str, per: float) -> Any:
    """
    Build the decoder's DEM context of a point's circuit, as a full-shot
    decode does (`alg_decoder.problem.circuit_dem`).

    Args:
        shots: the prior-mismatch study's run directory.
        basis: the memory, "X" or "Z".
        per: the stored rate.

    Returns:
        The `DemContext`.

    """
    import stim

    from alg_decoder import problem

    circuit = stim.Circuit.from_file(str(circuit_path(shots, basis, per)))
    return problem.circuit_dem(circuit)


def blocks(point: Path) -> list[Path]:
    """List a point's blocks, in order."""
    return sorted(Path(point).glob("block_*.npz"))


def inputs(ctx: Any, block: Path) -> tuple[Array, Array, Array]:
    """
    Read a block as a decoder takes it.

    Args:
        ctx: the point's `DemContext`.
        block: the block's file.

    Returns:
        `(det, lost, obs)`: uint8 `[n, n_det]`, bool `[n, n_meas]`, bool
        `[n, n_obs]` the truth.

    """
    with np.load(block) as z:
        det = np.unpackbits(z["det"], axis=1, count=int(ctx.num_detectors))
        lost = np.unpackbits(z["lost"], axis=1, count=int(ctx.num_measurements))
        return det.astype(np.uint8), lost.astype(bool), z["obs"].astype(bool)


def truth(block: Path) -> Array:
    """Read a block's true observables, bool `[n, n_obs]`."""
    with np.load(block) as z:
        return np.asarray(z["obs"], dtype=bool)


def record_dir(records: Path, arm: str, point: Path) -> Path:
    """Give the directory of an arm's records at a point."""
    return Path(records) / arm / Path(point).name


def load_record(path: Path) -> tuple[Array, Array]:
    """Read a decode record: `(pred, tier)`."""
    with np.load(path) as z:
        return z["pred"].astype(bool), z["tier"].astype("U32")


def read_index(tier: Array, labels: list[str]) -> Array:
    """
    Give each shot's read: the position of its label among `labels`, and
    `len(labels)` for a shot no read accepted (`NONE`).

    Raises:
        ValueError: If a label is neither one of `labels` nor `NONE`.

    """
    index = {label: i for i, label in enumerate(labels)}
    index[NONE] = len(labels)
    unknown = sorted(set(np.asarray(tier).tolist()) - set(index))
    if unknown:
        raise ValueError(f"accept labels {unknown} are not the reads {labels}")
    return np.array([index[t] for t in np.asarray(tier).tolist()], dtype=np.int64)


def identity(meta: dict[str, Any]) -> tuple[Any, ...]:
    """Give the `IDENTITY` a record's meta names, None for each key it lacks."""
    return tuple(meta.get(key) for key in IDENTITY)


def record_identity(path: Path) -> tuple[Any, ...]:
    """Read the `IDENTITY` a decode record names (all None without a meta)."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z else {}
    return identity(meta)


def name_blocks(names: list[str]) -> str:
    """
    Name blocks in short: runs of consecutive blocks as their first and last
    ("block_00003 to block_00039"), every other name as it is.
    """
    nums, other = [], []
    for name in names:
        m = re.fullmatch(r"block_(\d+)\.npz", name)
        if m:
            nums.append((int(m.group(1)), len(m.group(1))))
        else:
            other.append(name)
    runs: list[list[tuple[int, int]]] = []
    for num in sorted(nums):
        if runs and num[0] == runs[-1][-1][0] + 1:
            runs[-1].append(num)
        else:
            runs.append([num])

    def one(num: tuple[int, int]) -> str:
        return f"block_{num[0]:0{num[1]}d}"

    parts = [one(r[0]) if len(r) == 1 else f"{one(r[0])} to {one(r[-1])}" for r in runs]
    return ", ".join(parts + other)
