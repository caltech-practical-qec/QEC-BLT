"""
Shots with a reachable direction against the atoms they lost, from the gauge census.

From `gauge_scan`'s records, per memory and rate: the shots, and the shots with a
reachable direction, at each number of lost atoms (`nlocs`); the total lost atoms and
extra directions; and the shots whose checks failed. The chance of a reachable
direction is fitted as a power of the lost atoms (a direction that needs k losses at
once has a chance about proportional to the k-th power). Writes
`data/reach_vs_lost.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import optimize, stats

from scripts.prior_mismatch import points

OUT = Path(__file__).resolve().parent / "data" / "reach_vs_lost.json"
POINT = re.compile(r"gross144_(?P<basis>[xz])_.*_dep(?P<per>[0-9.e-]+)_ls")
REFERENCE_LOST = 60.0  # the fit's chance is stated at this many lost atoms
LEVEL = 0.95


def counts(tag: str) -> list[dict[str, Any]]:
    """Per memory and rate: shots and reachable shots at each number of lost atoms."""
    rows = []
    for d in sorted((points.ROOT / "gauge_scan" / tag).iterdir()):
        m = POINT.match(d.name)
        if m is None:
            continue
        lost, reach, extra, failed = [], [], [], 0
        for f in sorted(d.glob("block_*.npz")):
            r = np.load(f)
            ok = r["status"] == 0
            failed += int((~ok).sum())
            lost.append(r["nlocs"][ok])
            reach.append(r["costly"][ok] > 0)
            extra.append(r["extra"][ok])
        n, c = np.concatenate(lost), np.concatenate(reach)
        values = np.unique(n)
        rows.append(
            {
                "basis": m["basis"].upper(),
                "per": float(m["per"]),
                "lost": values.tolist(),
                "shots": [int((n == v).sum()) for v in values],
                "reachable": [int(c[n == v].sum()) for v in values],
                "failed_checks": failed,
                "lost_atoms": int(n.sum()),
                "extra_directions": int(np.concatenate(extra).sum()),
            }
        )
    return rows


def fit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The chance of a reachable direction, a * (lost / 60)^k, fitted."""
    lost = np.concatenate([np.asarray(r["lost"], float) for r in rows])
    shots = np.concatenate([np.asarray(r["shots"], float) for r in rows])
    reach = np.concatenate([np.asarray(r["reachable"], float) for r in rows])
    x = np.log(lost / REFERENCE_LOST)

    def nll(theta: npt.NDArray[Any]) -> float:
        q = np.clip(np.exp(theta[0] + theta[1] * x), 1e-15, 1 - 1e-12)
        return float(-(reach * np.log(q) + (shots - reach) * np.log1p(-q)).sum())

    best = optimize.minimize(nll, [np.log(2e-4), 3.0], method="Nelder-Mead")
    a, k = best.x
    cut = stats.chi2.ppf(LEVEL, 1) / 2
    grid = np.linspace(k - 3, k + 3, 601)
    prof = np.array(
        [
            optimize.minimize_scalar(
                lambda aa, kk=kk: nll(np.array([aa, kk])),
                bounds=(a - 8, a + 8),
                method="bounded",
            ).fun
            for kk in grid
        ]
    )
    inside = grid[prof - best.fun < cut]
    return {
        "chance_at_reference": float(np.exp(a)),
        "reference_lost": REFERENCE_LOST,
        "exponent": float(k),
        "exponent_interval": [float(inside.min()), float(inside.max())],
        "level": LEVEL,
        "neg_log_likelihood": float(best.fun),
    }


def main() -> None:
    """Count, fit (both memories together and each alone) and write."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="fig3")
    args = ap.parse_args()
    rows = counts(args.tag)
    fits = {"XZ": fit(rows)}
    for basis in ("X", "Z"):
        fits[basis] = fit([r for r in rows if r["basis"] == basis])
    # likelihood-ratio test: one fit per rate against one fit for all
    per_rate = sum(
        fit([r for r in rows if r["per"] == p])["neg_log_likelihood"]
        for p in sorted({r["per"] for r in rows})
    )
    n_rates = len({r["per"] for r in rows})
    tests = {
        "memories_differ_p": float(
            stats.chi2.sf(
                2
                * (
                    fits["XZ"]["neg_log_likelihood"]
                    - fits["X"]["neg_log_likelihood"]
                    - fits["Z"]["neg_log_likelihood"]
                ),
                2,
            )
        ),
        "rates_differ_p": float(
            stats.chi2.sf(
                2 * (fits["XZ"]["neg_log_likelihood"] - per_rate), 2 * (n_rates - 1)
            )
        ),
    }
    out = {"tag": args.tag, "rows": rows, "fits": fits, "tests": tests}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    shots = sum(sum(r["shots"]) for r in rows)
    reach = sum(sum(r["reachable"]) for r in rows)
    print(f"{shots:,} shots, {reach} with a reachable direction")
    print(json.dumps({"fits": fits, "tests": tests}, indent=1))


if __name__ == "__main__":
    main()
