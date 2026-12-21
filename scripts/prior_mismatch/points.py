"""
The study's points: the gross code's 12-round memory with one-bit
teleportation every 4 rounds, at the target noise (every Pauli channel and
every gate's loss at the physical error rate p, a two-qubit gate's loss half
as a pair, idle a tenth), X and Z memory.

`python -m scripts.prior_mismatch.points tag Z 0.002` prints a point's
directory name; `... circuit Z 0.002` also writes its circuit and builds its
DEM context once, which fills the decoder's DEM-map cache.
"""

from __future__ import annotations

import functools
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

CODE = "gross_144_12_12"
ROUNDS = 12
TELE_PERIOD = 4
#: The census's rates: from 0.05% on to 0.5%, where the two models are far
#: apart.
CENSUS_PERS = (
    0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005,
)  # fmt: skip
BASES = ("Z", "X")
#: The study's run data, from the working directory (the repository root,
#: where `runs/` is ignored by git).
ROOT = Path("runs/prior_mismatch")
#: How the shots of a point's prepared blocks are seeded (`shot_key`):
#:
#:   shared  by the run's seed, the block's number and the shot's only, so X
#:           and Z memory at one rate draw the same losses, and a rate's
#:           losses hold those of every lower rate.
#:   point   the memory and the rate join the key, so no two points share a
#:           draw.
#:
#: A block records its seeding (`seeding_of`); one without the field is
#: "shared".
SEEDINGS = ("shared", "point")
_TAG = re.compile(rf"gross144_([zx])_r{ROUNDS}_onebit4_dep([^_]+)_")


def tag(basis: str, per: float) -> str:
    """The directory name of a point."""
    return (
        f"gross144_{basis.lower()}_r{ROUNDS}_onebit4_dep{per:g}_ls{per:g}"
        f"_l2{per:g}_c0.5_li{per / 10:g}"
    )


def of_tag(name: str) -> tuple[str, float]:
    """
    Read a point's memory and rate off its directory name (`tag`'s inverse).

    Args:
        name: the name, without a suffix.

    Returns:
        `(basis, per)`.

    Raises:
        ValueError: If `name` is not the name of a point of the study.

    """
    hit = _TAG.match(name)
    if hit:
        basis, per = hit[1].upper(), float(hit[2])
        if tag(basis, per) == name:
            return basis, per
    raise ValueError(f"{name!r} is not the name of a point of the study")


def found(root: Path, suffix: str = "") -> list[tuple[str, float]]:
    """
    Give the points a run holds, memory by memory (`BASES`), rate ascending.

    Args:
        root: the run's directory.
        suffix: "" for a point a directory (the oracle runs), or the suffix
            of a point's file (".npz", the census).

    Returns:
        The `(basis, per)` of every entry.

    Raises:
        ValueError: If an entry (a directory, or a file with the suffix) is
            not a point's: a rate is never left out unseen.

    """
    entries = [
        p
        for p in Path(root).iterdir()
        if (p.is_dir() if not suffix else p.is_file() and p.name.endswith(suffix))
    ]
    pts = {of_tag(p.name[: len(p.name) - len(suffix)]) for p in entries}
    return sorted(pts, key=lambda bp: (BASES.index(bp[0]), bp[1]))


def shot_key(
    seeding: str, seed: int, basis: str, per: float, block: int, shot: int
) -> tuple[int, ...]:
    """
    Give the key one shot of a point's prepared blocks is drawn from (the
    `census.shot_rng` of the key).

    Args:
        seeding: one of `SEEDINGS`.
        seed: the run's seed.
        basis: the memory.
        per: the physical error rate.
        block: the block's number.
        shot: the shot's row in the block.

    Returns:
        `(seed, block, shot)` under "shared"; `(seed, memory, rate in units
        of 1e-6, block, shot)` under "point", the memory its index in `BASES`.

    Raises:
        ValueError: If the seeding is unknown, or the rate not in units of 1e-6.

    """
    if seeding == "shared":
        return (seed, block, shot)
    if seeding != "point":
        raise ValueError(f"seeding {seeding!r}: one of {SEEDINGS}")
    units = round(per * 1e6)
    if abs(per * 1e6 - units) > 1e-6:
        raise ValueError(f"rate {per!r} is not a whole number of units of 1e-6")
    return (seed, BASES.index(basis), units, block, shot)


def seeding_of(block: Mapping[str, Any]) -> str:
    """The seeding of a prepared block (its `seeding`; none: "shared")."""
    return str(block["seeding"]) if "seeding" in block else "shared"


def dem_dir(basis: str, per: float, root: Path = ROOT) -> Path:
    """A point's directory (`noisy_circuit.stim`)."""
    return root / "dems" / tag(basis, per)


def noise(per: float) -> dict[str, float]:
    """
    The target noise at physical error rate `per`
    (`qec_atom.experiment.AtomicNoiseParams`' fields).
    """
    return {
        "p_reset": per, "p_meas": per, "p_data_meas": per,
        "p_dep_single": per, "p_dep_two": per, "p_dep_idle": per / 10,
        "p_loss_idle": per / 10, "p_loss_single": per, "p_loss_two": per,
        "loss_two_corr": 0.5,
    }  # fmt: skip


@functools.cache
def experiment(basis: str, per: float) -> Any:
    """
    Build QEC-Atom's full-shot context of a point.

    Args:
        basis: the memory, "Z" or "X".
        per: the physical error rate.

    Returns:
        The `qec_atom.experiment.FullShotContext` (memoized).

    """
    import qec_atom
    from qec_atom.codes import CSSCode
    from qec_atom.experiment import (
        AtomicNoiseParams,
        MemoryCircuitParams,
        build_full_shot_context,
    )

    codes = Path(qec_atom.__file__).resolve().parents[2] / "data" / "codes"
    return build_full_shot_context(
        CSSCode.load(codes / f"{CODE}.npz"),
        MemoryCircuitParams(
            memory_basis=cast(Literal["X", "Z"], basis),
            num_rounds=ROUNDS,
            circuit_type="onebit",
            tele_period=TELE_PERIOD,
        ),
        AtomicNoiseParams(**noise(per)),
    )


def write_circuit(basis: str, per: float, root: Path = ROOT) -> Path:
    """
    Put a point's noisy circuit in its directory, unless it is there.

    Args:
        basis: the memory.
        per: the physical error rate.
        root: the study's data root.

    Returns:
        The circuit's file.

    """
    path = dem_dir(basis, per, root) / "noisy_circuit.stim"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        experiment(basis, per).circuit.to_file(str(path))
    return path


def load_context(dem_dir: Path | str) -> Any:
    """
    Build the decoder's DEM context of a point's circuit as its full-shot
    decoder does (`alg_decoder.problem.circuit_dem`).

    Args:
        dem_dir: the point's directory (`noisy_circuit.stim`).

    Returns:
        The `DemContext`.

    """
    import stim

    from alg_decoder import problem

    circuit = stim.Circuit.from_file(str(Path(dem_dir) / "noisy_circuit.stim"))
    return problem.circuit_dem(circuit)


if __name__ == "__main__":
    what, basis, per = sys.argv[1], sys.argv[2], float(sys.argv[3])
    if what == "circuit":
        load_context(write_circuit(basis, per).parent)
    print(tag(basis, per))
