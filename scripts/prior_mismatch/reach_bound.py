"""
The reachable directions' effect on each point's logical error rate, relative to it.

`gauge_arms summary --costly --target costly` gives per point the change in the logical
error rate that removing the reachable directions makes (arm T against U), over every
shot of the point, with its 95% interval. This module divides it by the point's rate
under the exact arm E of a `figures ler` table, and reports the largest relative bound
over the points. Writes `data/reach_bound.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.prior_mismatch import decode, gauge_arms

OUT = Path(__file__).resolve().parent / "data" / "reach_bound.json"


def main() -> None:
    """Divide each point's interval by its exact rate, and write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="fig3")
    ap.add_argument("--config", default=decode.CONFIG)
    ap.add_argument("--table", type=Path, required=True, help="a ler_vs_per.json")
    args = ap.parse_args()
    table = json.loads(args.table.read_text())
    rate = {
        (c["basis"], c["per"]): c["rate"] for c in table["cells"] if c["arm"] == "E"
    }
    rows = []
    for (basis, per), exact_rate in sorted(rate.items()):
        base = gauge_arms.out_root(args.tag, basis, per, costly=True, target="costly")
        path = base / args.config / "summary.json"
        if not path.exists():
            raise SystemExit(f"{path}: no summary of the reachable directions")
        s = json.loads(path.read_text())
        change, lo, hi = s["ler_change_target_minus_U"]
        rows.append(
            {
                "basis": basis,
                "per": per,
                "paper_p": 2 * per,
                "shots_decoded": s["shots"],
                "shots_undecoded": s.get("undecoded_shots", 0),
                "point_shots": s["point_shots"],
                "changed": s["only_U"] + s["only_T"],
                "fail_only_without": s["only_T"],
                "fail_only_with": s["only_U"],
                "exact_rate": exact_rate,
                "change": change,
                "change_95": [lo, hi],
                "relative_95": [lo / exact_rate, hi / exact_rate],
            }
        )
        print(
            f"{basis} {200 * per:g}%: {s['shots']} shots with a reachable direction, "
            f"{s['only_U'] + s['only_T']} changed; the effect within "
            f"{100 * lo / exact_rate:+.1f}% to {100 * hi / exact_rate:+.1f}%"
        )
    widest = max(rows, key=lambda r: max(abs(x) for x in r["relative_95"]))
    bound = max(abs(x) for x in widest["relative_95"])
    where = f"{widest['basis']} at p = {200 * widest['per']:g}%"
    print(f"largest: {100 * bound:.1f}% ({where})")
    run = {
        "tag": args.tag,
        "table": str(args.table),
        "exact_arm": table["run"].get("exact_arm"),
    }
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "shots_decoded",
            "shots_undecoded",
            "fail_only_without",
            "fail_only_with",
        )
    }
    print(
        f"in all: {totals['shots_decoded']} shots decoded, "
        f"{totals['fail_only_without']} fail only without the directions, "
        f"{totals['fail_only_with']} only with them"
    )
    out = {"run": run, "rows": rows, "totals": totals, "largest_relative": bound}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
