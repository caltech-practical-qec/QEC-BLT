"""
Write the study's tables, the data behind the shot-weight figures.

    python -m scripts.shot_weight.figures --loss --basis Z X
    python -m scripts.shot_weight.figures --loss --atom-share 0.5 --basis Z X

Reduces every bin both decoders recorded (`report`) to `<out>/data/`: per
memory and bin, `bins.json` (the decoders against each other), `stages.json`
(the cascade cut after each stage) and, with `--loss`, `atoms.json` (the bin
split at its median of atoms lost) and `atom_cost.json` (`report.atom_cost`).
With both memories, "X+Z" rows pool them. `--atom-share` regroups the shots by
the combined weight into `loss_combined/` and adds `bin_rates.json` (each
combined bin's shots by the rate drawn); `atom_cost.json` is not written there.
CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.shot_weight import decode, loss_design, report, weight

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Write the tables."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--basis", choices=weight.BASES, nargs="+", default=["Z"])
    ap.add_argument("--root", type=Path, help="default: the design's")
    ap.add_argument("--loss", action="store_true", help="the part with atom loss")
    ap.add_argument("--config", default=decode.CONFIG, help="the cascade's config")
    ap.add_argument("--records", default=report.BP, help="the cascade's records")
    ap.add_argument("--out", type=Path, help="where data/ and plots/ are written")
    ap.add_argument(
        "--atom-share", type=float,
        help="with --loss: bin by the weight plus this share of the atoms lost",
    )  # fmt: skip
    ap.add_argument(
        "--partial",
        action="store_true",
        help="count what is recorded where a bin falls short of its design's rounds",
    )
    a = ap.parse_args()
    if a.atom_share is not None and not a.loss:
        ap.error("--atom-share needs --loss")
    design = loss_design if a.loss else weight
    root = a.root or design.ROOT
    folder = "loss" if a.atom_share is None else "loss_combined"
    out = a.out or (HERE / folder if a.loss else HERE)
    data, plots = out / "data", out / "plots"
    names, labels = decode.stage_names(a.config), decode.stage_labels(a.config)
    tables = {
        b: report.table(root, b, labels, design, a.records, a.partial) for b in a.basis
    }
    cost = []
    if a.loss and a.atom_share is None:
        pool = report.pooled(list(tables.values())) if len(tables) > 1 else None
        both = {**tables, **({"X+Z": pool} if pool is not None else {})}
        cost = [r for m, t in both.items() for r in report.atom_cost(m, t, design)]
    sources: dict[str, dict[int, dict[int, int]]] = {}
    if a.atom_share is not None:
        sources = {
            b: report.combined_sources(t, a.atom_share, design)
            for b, t in tables.items()
        }
        tables = {
            b: report.combined(t, a.atom_share, design) for b, t in tables.items()
        }
    if len(tables) > 1:
        tables["X+Z"] = report.pooled(list(tables.values()))
        if sources:
            sources["X+Z"] = report.pooled_sources(list(sources.values()))
    bins = [r for m, t in tables.items() for r in report.bin_rows(m, t)]
    stages = [r for m, t in tables.items() for r in report.stage_rows(m, t, names)]
    ml = decode.LOSS_ML_CONFIG if a.loss else decode.ML_CONFIG
    meta = [
        {"label": "BP cascade", "value": decode.Cascade.config_name(a.config)},
        {"label": "Its stages, in order", "value": ", ".join(names)},
        {"label": "ML decoder", "value": ml},
        {"label": "ML margin", "value": str(decode.MARGIN)},
        {"label": "Atom loss", "value": "yes" if a.loss else "no"},
        {"label": "Made by", "value": "python -m scripts.shot_weight.figures"},
    ]
    if a.atom_share is not None:
        meta.insert(-1, {"label": "Atom share", "value": f"{a.atom_share:g}"})
    data.mkdir(parents=True, exist_ok=True)
    named = [("bins", bins), ("stages", stages)]
    if a.loss:
        atoms = [r for m, t in tables.items() for r in report.atom_rows(m, t)]
        named.append(("atoms", atoms))
    if cost:
        named.append(("atom_cost", cost))
    if sources:
        rates = [
            r
            for m, t in tables.items()
            for r in report.rate_rows(m, t, sources[m], design)
        ]
        named.append(("bin_rates", rates))
    for name, rows in named:
        text = json.dumps({"rows": rows, "meta": meta}, indent=1) + "\n"
        (data / f"{name}.json").write_text(text)
    shots = sum(r["shots"] for r in bins if r["memory"] in weight.BASES)
    print(f"wrote {data} and {plots}: {len(bins)} bin rows, {shots} shots")


if __name__ == "__main__":
    main()
