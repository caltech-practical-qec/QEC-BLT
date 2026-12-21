"""
Where our gauge is larger than the exact one, and whether that costs anything.

Our gauge always holds the exact one (`census`, coverage). An extra direction (the
paper's extra gauge vector) costs nothing when, on the detectors, it lies outside the
span of the exact model's faults and gauge (unreachable). What can cost:

    costly = dim( extra directions  intersected with  span(truth faults, truth gauge) )

`pure_logical` counts the gauge directions that flip an observable and no detector.
Writes `data/gauge_excess.json`: per point, for drawn shots and single-loss shots, the
extra, the costly and the pure logical directions of each gauge.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from scripts.prior_mismatch import census, gauge, losses, points

if TYPE_CHECKING:
    from scripts.prior_mismatch.census import Point, Shot

HERE = Path(__file__).resolve().parent


@dataclasses.dataclass(frozen=True)
class Excess:
    """
    One shot's gauge excess.

    Attributes:
        extra: the dimension of our gauge beyond the exact one.
        costly: the dimension of the extra directions the truth's faults and
            gauge can produce on the detectors (0: the excess hides nothing).
        logical_ours: our gauge's directions that flip an observable and no
            detector.
        logical_exact: the exact gauge's.

    """

    extra: int
    costly: int
    logical_ours: int
    logical_exact: int


def extra_directions(ours: gauge.GaugeSpan, exact: gauge.GaugeSpan) -> list[int]:
    """A basis of `ours` modulo `exact` (which `ours` holds)."""
    span, extra = gauge.GaugeSpan(exact.basis.values()), []
    for v in ours.basis.values():
        if span.add(v):
            extra.append(v)
    return extra


def pure_logical(vectors: list[int], num_detectors: int) -> int:
    """The independent directions of the vectors' span on no detector."""
    mask = (1 << num_detectors) - 1
    full = gauge.GaugeSpan(vectors)
    on_dets = gauge.GaugeSpan(v & mask for v in vectors)
    return full.rank - on_dets.rank


def excess(shot: Shot, num_detectors: int) -> Excess:
    """
    Measure one shot's gauge excess (the module's note).

    Args:
        shot: the shot's two models (`census.Point.models`).
        num_detectors: the circuit's detectors (a signature's observables
            come after them).

    Returns:
        The excess.

    Raises:
        AssertionError: If our gauge does not hold the exact one.

    """
    exact = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
    if not all(v in shot.span for v in exact.basis.values()):
        raise AssertionError("our gauge does not hold the exact one")
    extra = extra_directions(shot.span, exact)
    mask = (1 << num_detectors) - 1
    truth = gauge.GaugeSpan(v & mask for v in exact.basis.values())
    for sig, p in shot.exact:
        if p < gauge.GAUGE_P and sig & mask:
            truth.add(sig & mask)
    new = sum(1 for v in extra if truth.add(v & mask))
    return Excess(
        extra=len(extra),
        costly=len(extra) - new,
        logical_ours=pure_logical(list(shot.span.basis.values()), num_detectors),
        logical_exact=pure_logical(list(exact.basis.values()), num_detectors),
    )


def survey(
    point: Point, num_detectors: int, shots: int, singles: int, seed: int
) -> dict[str, dict[str, int]]:
    """
    Measure drawn shots and single-loss shots of one point.

    Args:
        point: the circuit.
        num_detectors: its detectors.
        shots: whole shots drawn at the point's own loss rates.
        singles: shots of one loss each, at a slot drawn uniformly.
        seed: the generator's seed.

    Returns:
        Per kind ("shots", "singles"): the shots, the lost atoms, and the sums
        of `Excess`'s fields.

    """
    rng = np.random.default_rng(seed)
    slots = np.flatnonzero(point.model.target_loc >= 0)
    out: dict[str, dict[str, int]] = {}
    for kind, n in (("shots", shots), ("singles", singles)):
        tot = {"shots": 0, "lost": 0, **dict.fromkeys(Excess.__dataclass_fields__, 0)}
        for _ in range(n):
            if kind == "shots":
                events = point.sites.draw(rng, 1.0)
            else:
                events = losses.LossEvents(
                    np.array([rng.choice(slots)]), np.zeros(0, np.int64)
                )
            shot = point.models(events)
            e = excess(shot, num_detectors)
            tot["shots"] += 1
            tot["lost"] += len(shot.locs)
            for k, v in dataclasses.asdict(e).items():
                tot[k] += v
        out[kind] = tot
    return out


def main() -> None:
    """Survey the points asked for and write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--basis", nargs="+", default=list(points.BASES))
    ap.add_argument("--per", type=float, nargs="+", default=[0.002, 0.004])
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--singles", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "gauge_excess.json")
    a = ap.parse_args()
    rows = []
    for basis in a.basis:
        for per in a.per:
            t0 = time.time()
            d = points.dem_dir(basis, per)
            point = census.Point.load(d)
            n_det = int(points.load_context(d).num_detectors)
            row = {
                "basis": basis,
                "per": per,
                **survey(point, n_det, a.shots, a.singles, a.seed),
            }
            rows.append(row)
            print(json.dumps(row), f"({time.time() - t0:.0f} s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seed": a.seed, "rows": rows}, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
