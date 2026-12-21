"""
The prior-mismatch study's figures and the tables behind them.

`tv`: the total variation of our loss model from the exact one against the number of
lost atoms (`run_census`). `ler`: the logical error rate per arm of the oracle runs
(`oracle_arms`) against the physical error rate, each arm's failures paired with the
exact arm's, and each arm pooled over the points (`plots.pooled_cells`). `--scoring bp`
scores the cascade alone, the default `fallback` with the ML decoder behind it.
`rates`: from a `ler` table, per rate each arm's rate over the exact arm's, a rate being
the mean of the two memories' (`score.ratio_of_mean_rates`, Fig. prior-mismatch (b)),
and each arm's ratio pooled over the rates (`score.mean_of_ratios`).

Each writes its image to plots/ and its table to data/ (the study's, or `--out`'s).
Needs matplotlib.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from scripts.prior_mismatch import decode, plots, points, score

HERE = Path(__file__).resolve().parent
DATA, PLOTS = HERE / "data", HERE / "plots"


def whole_points(
    cells: list[dict[str, Any]],
    run_root: Path,
    arms: list[str],
    select: score.Selection,
) -> list[dict[str, Any]]:
    """The cells of the points where each of `arms` scored every block taken."""
    taken: dict[tuple[str, float], str] = {}

    def whole(c: dict[str, Any]) -> bool:
        key = (c["basis"], c["per"])
        if key not in taken:
            blocks = score.chosen_blocks(run_root / points.tag(*key), select)
            taken[key] = score.ranges_text(score.block_number(p) for p, _ in blocks)
        return bool(c["blocks"] == taken[key])

    found = {(c["basis"], c["per"]) for c in cells}
    kept = set(found)
    for arm in arms:
        kept &= {(c["basis"], c["per"]) for c in cells if c["arm"] == arm and whole(c)}
    for basis, per in sorted(found - kept):
        print(f"  {basis} {100 * per:g}% left out: not whole in arms {' '.join(arms)}")
    return [c for c in cells if (c["basis"], c["per"]) in kept and whole(c)]


def run_tv(args: argparse.Namespace) -> None:
    """Draw the total variation against the number of lost atoms."""
    census_dir = points.ROOT / "census" / args.tag
    cells = plots.census_cells(census_dir)
    run = json.loads((census_dir / "run.json").read_text())
    table = DATA / "tv_vs_lost_atoms.json"
    table.write_text(json.dumps({"run": run, "cells": cells}, indent=1) + "\n")
    image = PLOTS / "tv_vs_lost_atoms.png"
    plots.tv_figure(census_dir, image)
    print(f"wrote {image} and {table} ({len(cells)} cells)")
    # mean over both memories' shots at the circuit's own loss rates (scale 1)
    for per in sorted({c["per"] for c in cells}):
        both = [c for c in cells if c["per"] == per and c["scale"] == 1.0]
        if {c["basis"] for c in both} == {"X", "Z"}:
            tv = sum(c["tv"] * c["shots"] for c in both) / sum(c["shots"] for c in both)
            print(f"p = {200 * per:g}%: total variation {tv:.3f} (X and Z pooled)")


def run_ler(args: argparse.Namespace) -> None:
    """Draw the logical error rate under each arm against the error rate."""
    stages = None if args.stages == ["all"] else tuple(args.stages)
    cascade = decode.cascade_name(args.config, stages)
    read = decode.accept_labels(args.config, args.read) if args.read else None
    select = score.Selection.of(args.score_blocks, args.seeding, args.mix_seeding)
    exact = dict(kv.split("=", 1) for kv in args.exact or [])
    run_root = points.ROOT / "oracle" / args.tag
    try:
        cells = plots.ler_cells(
            run_root, cascade, args.scoring,
            accepted=read, select=select, arms=args.arms, exact=exact,
        )  # fmt: skip
    except ValueError as e:  # blocks of two seedings at a point; --exact alone
        raise SystemExit(str(e)) from e
    if args.whole_arms:
        cells = whole_points(cells, run_root, args.whole_arms, select)
    if not cells:
        raise SystemExit(
            f"no point of {args.tag} has a block every arm of {cascade} has decoded"
            " among the blocks scored"
        )
    shown: set[tuple[str, float]] = set()
    for c in cells:  # every arm of a point scores the same blocks
        if (c["basis"], c["per"]) not in shown:
            shown.add((c["basis"], c["per"]))
            print(
                f"  {c['basis']} {100 * c['per']:g}%: {c['shots']} shots, blocks "
                f"{c['blocks']} (seeding {c['seeding']})"
            )
    tv = None
    if args.census:
        census = plots.census_cells(points.ROOT / "census" / args.census)
        tv = {(c["basis"], c["per"]): c["tv"] for c in census if c["scale"] == 1.0}
    suffix = "" if args.scoring == "fallback" else f"_{args.scoring}"
    suffix += f"_{args.name}" if args.name else ""
    table = DATA / f"ler_vs_per{suffix}.json"
    run = {
        "tag": args.tag,
        "cascade": cascade,
        "read_stages": args.read or "all decoded",
        "arms": args.arms or "all decoded",
        "scoring": args.scoring,
        **select.record(),
    }
    if exact:
        run["exact_arm"] = {b: exact.get(b, plots.REFERENCE) for b in points.BASES}
    if args.whole_arms:
        run["whole_arms"] = args.whole_arms
    pooled = plots.pooled_cells(cells, arms=args.arms)
    table.write_text(
        json.dumps({"run": run, "cells": cells, "pooled": pooled}, indent=1) + "\n"
    )
    image = PLOTS / f"ler_vs_per{suffix}.png"
    plots.ler_figure(cells, image, tv)
    print(f"wrote {image} and {table} ({len(cells)} cells)")
    for row in pooled:
        if row["basis"] == "both":
            print(
                f"  {row['arm']:7s} {row['failures']} against {row['exact_failures']}"
                f" in {row['shots']} shots: {row['ratio']:.3f}"
                f" ({row['ratio_lo']:.3f} to {row['ratio_hi']:.3f})"
            )


def _paired_counts(cell: dict[str, Any]) -> dict[str, int]:
    """A cell's shots and its failures paired with the exact arm's."""
    both = cell["failures"] - cell["only_arm"]
    return {
        "shots": cell["shots"],
        "failures": cell["failures"],
        "exact_failures": both + cell["only_exact"],
        "only_arm": cell["only_arm"],
        "only_exact": cell["only_exact"],
    }


def _mean_rate(memories: dict[str, dict[str, int]], count: str) -> float:
    """The mean over the memories of `count` a shot."""
    return sum(m[count] / m["shots"] for m in memories.values()) / len(memories)


def _over_rates(pooled: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per arm, the mean of the two memories' ratios pooled over the rates."""
    by_memory: dict[str, dict[str, dict[str, Any]]] = {}
    for row in pooled:
        if row["basis"] in points.BASES:
            by_memory.setdefault(row["arm"], {})[row["basis"]] = row
    rows: list[dict[str, Any]] = []
    for arm, found in sorted(by_memory.items()):
        if set(found) != set(points.BASES):
            raise SystemExit(f"{arm}: a memory is missing among the pooled rows")
        memories = [found[b] for b in points.BASES]
        if any(m["pers"] != memories[0]["pers"] for m in memories):
            raise SystemExit(f"{arm}: the memories pool different rates")
        counts = [
            (m["failures"] - m["only_arm"], m["only_arm"], m["only_exact"], m["shots"])
            for m in memories
        ]
        mean = score.mean_of_ratios(counts)
        if mean is None:
            raise SystemExit(f"{arm}: the exact arm has no failure in a memory")
        rows.append(
            {
                "arm": arm,
                "pers": memories[0]["pers"],
                "memories": {b: _paired_counts(found[b]) for b in points.BASES},
                "ratio": mean[0],
                "ratio_lo": mean[1],
                "ratio_hi": mean[2],
            }
        )
        print(f"  {arm} over the rates: {mean[0]:.3f} ({mean[1]:.3f} to {mean[2]:.3f})")
    return rows


def run_rates(args: argparse.Namespace) -> None:
    """Average a `ler` table's memories per rate and arm, with the paired ratios."""
    table = json.loads((DATA / "ler_vs_per.json").read_text())
    cells: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for c in table["cells"]:
        if c["arm"] == plots.REFERENCE:  # the exact arm (Eall's rows are written as it)
            continue
        by_memory = cells.setdefault((c["arm"], c["per"]), {})
        if c["basis"] in by_memory:
            raise SystemExit(f"{c['arm']} at {c['per']}: two cells of one memory")
        by_memory[c["basis"]] = c
    rows: list[dict[str, Any]] = []
    for (arm, per), by_memory in sorted(cells.items()):
        if set(by_memory) != set(points.BASES):
            raise SystemExit(f"{arm} at {per}: a memory is missing")
        memories = {b: _paired_counts(by_memory[b]) for b in points.BASES}
        counts = [
            (c["failures"] - c["only_arm"], c["only_arm"], c["only_exact"], c["shots"])
            for c in (by_memory[b] for b in points.BASES)
        ]
        found = score.ratio_of_mean_rates(counts)
        if found is None:
            raise SystemExit(f"{arm} at {per}: the exact arm has no failure")
        ratio, lo, hi = found
        rows.append(
            {
                "arm": arm,
                "per": per,
                "paper_p": 2 * per,
                "memories": memories,
                "rate": _mean_rate(memories, "failures"),
                "exact_rate": _mean_rate(memories, "exact_failures"),
                "ratio": ratio,
                "ratio_lo": lo,
                "ratio_hi": hi,
            }
        )
        shots = ", ".join(f"{m['shots']} {b}" for b, m in memories.items())
        print(
            f"  {arm} p = {200 * per:g}%: {ratio:.3f} ({lo:.3f} to {hi:.3f}) "
            f"on {shots} shots"
        )
    highest = max(rows, key=lambda r: r["ratio_hi"])
    out = DATA / "ler_by_rate.json"
    out.write_text(
        json.dumps(
            {
                "table": "ler_vs_per.json",
                "rows": rows,
                "highest_interval_top": highest["ratio_hi"],
                "over_rates": _over_rates(table.get("pooled", [])),
            },
            indent=1,
        )  # fmt: skip
        + "\n"
    )
    print(
        f"highest interval top {highest['ratio_hi']:.3f} ({highest['arm']}, "
        f"p = {200 * highest['per']:g}%); wrote {out}"
    )


def main() -> None:
    """Draw one figure."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("figure", choices=("tv", "ler", "rates"))
    ap.add_argument("--tag", help="the census run, or the oracle run")
    ap.add_argument("--census", help="ler: the census run whose TV labels the top")
    ap.add_argument("--scoring", default="fallback", choices=("bp", "fallback"))
    ap.add_argument("--config", default=decode.CONFIG)
    ap.add_argument("--stages", nargs="+", default=decode.STAGES_ARG)
    ap.add_argument(
        "--read", nargs="+",
        help="ler: read the records as the decode of these stages only",
    )  # fmt: skip
    ap.add_argument("--name", help="ler: a suffix of the files written")
    ap.add_argument(
        "--arms", nargs="+",
        help="ler: score only these arms (default: every arm decoded); only they "
        "decide which blocks count",
    )  # fmt: skip
    ap.add_argument(
        "--score-blocks", nargs="+",
        help="ler: score only these of each point's blocks (ranges of block "
        "numbers: 0-399, 400-, 12)",
    )  # fmt: skip
    ap.add_argument(
        "--seeding", choices=points.SEEDINGS,
        help="ler: score only the blocks of this seeding",
    )  # fmt: skip
    ap.add_argument(
        "--mix-seeding", action="store_true",
        help="ler: let a point's blocks scored mix two seedings",
    )  # fmt: skip
    ap.add_argument(
        "--exact", nargs="+", metavar="MEMORY=ARM",
        help="ler: score that memory against ARM as its exact reference (X=Eall)",
    )  # fmt: skip
    ap.add_argument(
        "--whole-arms", nargs="+",
        help="ler: keep only the points where each of these arms decoded every "
        "block the selection takes",
    )  # fmt: skip
    ap.add_argument(
        "--out",
        help="write data/ and plots/ in this folder of the study (vote_fig3: the "
        "paper's), with the census table copied beside the logical error rates",
    )  # fmt: skip
    args = ap.parse_args()
    if args.figure != "rates" and not args.tag:
        ap.error(f"{args.figure} needs --tag")
    global DATA, PLOTS
    if args.out:
        DATA, PLOTS = HERE / args.out / "data", HERE / args.out / "plots"
    DATA.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    {"tv": run_tv, "ler": run_ler, "rates": run_rates}[args.figure](args)
    if args.out and args.figure == "ler":
        shutil.copyfile(
            HERE / "data" / "tv_vs_lost_atoms.json", DATA / "tv_vs_lost_atoms.json"
        )


if __name__ == "__main__":
    main()
