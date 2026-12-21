"""
The study's shots and decode records.

Whole 12-round shots of the gross code's memory with atom loss (one-bit
teleportation every 4 rounds, every Pauli channel and every gate's loss at the
stored rate), X and Z memory, in blocks of 250. They are read from the
prior-mismatch study's run directory (`--shots`):

    <shots>/dems/<point>/noisy_circuit.stim       the point's noisy circuit
    <shots>/oracle/<tag>/<point>/block_*.npz      det, lost (packed bits), obs
    <shots>/oracle/<tag>/<point>/ml/block_*.npz   the ML decoder's pred, sure

A decode writes one record per block beside them,
`<point>/knob_<label>/arm_A/block_*.npz` (`pred`, `tier`, `iters`, `meta`).
A record's `meta` names the decoder and the code that wrote it (`IDENTITY`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

#: The study's rates and each one's blocks a memory.
RATES = {0.002: 400, 0.0025: 160, 0.003: 32}
BASES = ("X", "Z")
#: The label of a shot no stage accepted (`alg_decoder.protocol`).
NONE = "none"
#: The keys of a record's meta that name what wrote it (`decode`): the commit
#: of the tree the decoder was imported from, whether that tree's `src/` had
#: uncommitted changes, and the decoder config's digest. A record may lack some
#: or all of them.
IDENTITY = ("commit", "dirty", "decoder_digest")

Array = npt.NDArray[Any]


def point_name(basis: str, per: float) -> str:
    """Name a point's directory (the prior-mismatch study's `points.tag`)."""
    return (
        f"gross144_{basis.lower()}_r12_onebit4_dep{per:g}_ls{per:g}"
        f"_l2{per:g}_c0.5_li{per / 10:g}"
    )


def point_dir(shots: Path, basis: str, per: float, tag: str = "fig2") -> Path:
    """Give the directory that holds a point's blocks and records."""
    return Path(shots) / "oracle" / tag / point_name(basis, per)


def load_context(shots: Path, basis: str, per: float) -> Any:
    """
    Build the decoder's DEM context of a point's circuit, as a full-shot
    decode does (`alg_decoder.problem.circuit_dem`).

    Args:
        shots: the prior-mismatch study's run directory.
        basis: the memory, "X" or "Z".
        per: the physical error rate.

    Returns:
        The `DemContext`.

    """
    import stim

    from alg_decoder import problem

    path = Path(shots) / "dems" / point_name(basis, per) / "noisy_circuit.stim"
    return problem.circuit_dem(stim.Circuit.from_file(str(path)))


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


def record_dir(point: Path, label: str) -> Path:
    """Give the directory of a decoder's records at a point."""
    return Path(point) / f"knob_{label}" / "arm_A"


def load_record(path: Path) -> tuple[Array, Array]:
    """Read a decode record: `(pred, tier)`."""
    with np.load(path) as z:
        return z["pred"].astype(bool), z["tier"].astype("U32")


def record_format(path: Path) -> str | None:
    """
    Read the message format a decode record names (`variant.describe`).

    None for a record without one.
    """
    with np.load(path) as z:
        if "meta" not in z:
            return None
        quant = json.loads(str(z["meta"])).get("quant")
    return None if quant is None else str(quant)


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
