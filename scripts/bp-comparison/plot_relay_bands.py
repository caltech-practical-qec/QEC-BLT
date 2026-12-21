"""
The relay comparison as bands, from `relay_tune.py --csv`'s CSV: one plot per
circuit, the same picks as `latex_relay_table.py`'s table.

Per decoder, each cell of the table is a point: its convergence (x) and its LER
(y, log scale). The band spans each LER's 95% Wilson interval; a line joins the
LERs. The convergence's interval is too narrow to draw.

    python scripts/bp-comparison/plot_relay_bands.py \
        --csv runs/bp_relay_grid3/comparison_100k.csv \
        --out-dir runs/bp_relay_grid3/plots

writes `relay_bands_{circuit}.png` and `.pdf` per circuit.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latex_relay_table as lt  # noqa: E402

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: per decoder, its band's color and label
STYLE = {
    "ladder": ("#eb6834", "Ladder BP"),
    "loss": ("#2a78d6", "Linear-approximation DEM (loss BP)"),
    "lossless": ("#1baf7a", "Lossless BP"),
}
TITLES = {
    "memory": "Standard syndrome extraction (memory)",
    "onebit4": "One-bit teleportation every 4 rounds (onebit4)",
}
INK, GRID = "#52514e", "#e4e3df"


def points(
    rows: list[dict[str, str]], decoder_groups: list[tuple[str, int]]
) -> list[tuple[float, float, float, float]]:
    """
    A decoder's table cells as (convergence %, LER, its lower end, its upper
    end), each pick once (it repeats over the ceilings it spans), by convergence.
    """
    out = {}
    for row in rows:
        pick = lt.best(row, decoder_groups)
        if pick is None:
            continue
        group = pick[0]
        ler = float(row[f"{group}_ler"])
        out[(row[f"{group}_config"], group)] = (
            100 * float(row[f"{group}_convergence"]),
            ler,
            ler - float(row[f"{group}_ler_minus"]),
            ler + float(row[f"{group}_ler_plus"]),
        )
    return sorted(out.values())


def plot(
    rows: list[dict[str, str]], circuit: str, groups: list[tuple[str, int, str]]
) -> Figure:
    """One circuit's plot: a band per decoder."""
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    edges = []
    for decoder, dgroups in lt.decoder_groups(groups, circuit).items():
        pts = points(rows, dgroups)
        if not pts:
            continue
        color, label = STYLE.get(decoder, ("#52514e", decoder))
        x = [p[0] for p in pts]
        ler, lo, hi = ([p[k] for p in pts] for k in (1, 2, 3))
        ax.fill_between(x, lo, hi, color=color, alpha=0.3, lw=0, label=label)
        ax.plot(x, ler, "-o", color=color, lw=1.2, ms=3)
        edges += [x for x in lo + hi if x > 0]
    # a pick with no wrong output has no lower end: its band runs off the bottom
    ax.set_yscale("log")
    ax.set_ylim(min(edges) / 1.3, max(edges) * 1.3)
    ax.set_xlabel("converged shots (%)", fontsize=9, color=INK)
    ax.set_ylabel("LER: wrong / converged shots", fontsize=9, color=INK)
    ax.set_title(TITLES.get(circuit, circuit), fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6, which="both")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    with args.csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        groups = lt.columns(list(reader.fieldnames or []))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for circuit in dict.fromkeys(c for c, _, _ in groups):
        fig = plot(rows, circuit, groups)
        for ext in ("png", "pdf"):
            path = args.out_dir / f"relay_bands_{circuit}.{ext}"
            fig.savefig(path, dpi=200, facecolor="white")
            print("wrote", path)
        plt.close(fig)


if __name__ == "__main__":
    main()
