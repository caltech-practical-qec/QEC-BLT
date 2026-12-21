"""
What the identity order's sub-layers are on the test's shots (arm D of
`order_variant`).

A full shot's checks are its circuit's detectors, in circuit order, and the
identity order's 24 sub-layers are consecutive slices of that order
(`alg_decoder.gpu.kernels.common.layer_ranges`; the first `m % 24` hold one
check more). Each detector's round and check type are its third and fourth
coordinates (type 0: the X checks, the only detectors of an X memory's first
round).

    python -m scripts.fpga_estimates.order_slices --shots <runs/prior_mismatch>

writes `out/order_slices.txt`; no GPU needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from scripts.fpga_estimates import order_shots as shots

#: The layer count of every stage of the tuned decoder (its `k`).
K = 24
OUT = Path(__file__).resolve().parent / "out" / "order_slices.txt"


def coordinates(circuit: Any) -> shots.Array:
    """
    Read a circuit's detector coordinates.

    Args:
        circuit: a `stim.Circuit` whose detectors each have four coordinates.

    Returns:
        float `[n_det, 4]`, in detector order.

    Raises:
        ValueError: If a detector has not four coordinates.

    """
    n = int(circuit.num_detectors)
    coords = circuit.get_detector_coordinates()
    if any(len(coords.get(i, ())) != 4 for i in range(n)):
        raise ValueError("a detector without four coordinates (x, y, round, type)")
    return np.array([coords[i] for i in range(n)], dtype=np.float64)


def slices(coords: shots.Array, k: int = K) -> list[dict[str, Any]]:
    """
    Say what each sub-layer of the identity order holds.

    Args:
        coords: the detector coordinates (`coordinates`).
        k: the sub-layers.

    Returns:
        One dict a sub-layer: its positions `start` to `stop` (exclusive), and
        the rounds and check types of its detectors, sorted.

    """
    from alg_decoder.gpu.kernels.common import layer_ranges

    out = []
    for i, (lo, hi) in enumerate(layer_ranges(len(coords), k)):
        out.append(
            {
                "layer": i,
                "start": lo,
                "stop": hi,
                "rounds": sorted({int(x) for x in coords[lo:hi, 2]}),
                "types": sorted({int(x) for x in coords[lo:hi, 3]}),
            }
        )
    return out


def round_sizes(coords: shots.Array) -> dict[int, tuple[int, int]]:
    """Count each round's detectors of check type 0 and of type 1."""
    t, ty = coords[:, 2].astype(int), coords[:, 3].astype(int)
    return {
        int(r): (int(((t == r) & (ty == 0)).sum()), int(((t == r) & (ty == 1)).sum()))
        for r in np.unique(t)
    }


def report(shots_dir: Path) -> list[str]:
    """
    Describe the identity order's sub-layers on each memory's circuit.

    Args:
        shots_dir: the prior-mismatch study's run directory.

    Returns:
        The lines of `out/order_slices.txt`.

    Raises:
        ValueError: If a memory's circuits differ in their detectors between
            the stored rates, or a memory's first round has detectors of
            another type than its own (type 0 the X memory's, 1 the Z's).

    """
    import stim

    lines = [
        "The identity order's sub-layers (arm D) on the test's 12-round shots:",
        f"{K} consecutive slices of the detectors. Round 13 is the final data",
        "readout; type 0 is the X checks, type 1 the Z checks.",
    ]
    rates = ", ".join(f"{per:g}" for per in shots.RATES)
    for basis in shots.BASES:
        found = [
            coordinates(
                stim.Circuit.from_file(str(shots.circuit_path(shots_dir, basis, per)))
            )
            for per in shots.RATES
        ]
        if any(not np.array_equal(found[0], c) for c in found[1:]):
            raise ValueError(f"the {basis} memory's detectors differ between rates")
        coords = found[0]
        first = round_sizes(coords)[int(coords[:, 2].min())]
        if first[shots.BASES.index(basis)] == 0 or first[1 - shots.BASES.index(basis)]:
            raise ValueError(
                f"the {basis} memory's first round has detectors {first} of types "
                f"0 and 1: not only type {shots.BASES.index(basis)}, its own checks"
            )
        parts = slices(coords)
        sizes = {p["stop"] - p["start"] for p in parts}
        lines += [
            "",
            f"{basis} memory (the same detectors at stored p {rates}): "
            f"{len(coords):,} detectors, {K} sub-layers of "
            f"{' or '.join(str(s) for s in sorted(sizes))}",
            "round  type 0  type 1",
        ]
        lines += [
            f"{r:>5}  {a:>6}  {b:>6}" for r, (a, b) in round_sizes(coords).items()
        ]
        lines.append("sub-layer  detectors     round  type")
        for p in parts:
            span = f"{p['start']}-{p['stop'] - 1}"
            rounds = ",".join(map(str, p["rounds"]))
            types = ",".join(map(str, p["types"]))
            lines.append(f"{p['layer']:>9}  {span:<12}  {rounds:>5}  {types}")
        whole = all(len(p["rounds"]) == 1 and len(p["types"]) == 1 for p in parts)
        lines.append(
            "every sub-layer holds the detectors of one round and one check type: "
            + ("yes" if whole else "no")
        )
    return lines


def main() -> None:
    """Write `out/order_slices.txt`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=Path, required=True, help="runs/prior_mismatch")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    text = "\n".join(report(a.shots)) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
