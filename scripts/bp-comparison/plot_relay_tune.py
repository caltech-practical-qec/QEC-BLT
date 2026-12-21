"""
The relay tuning plot: per circuit, convergence against LER at each budget, for
loss and ladder BP (or the variants asked).

Every configuration is a faint point. Per variant and budget, a line joins the
picks of `relay_tune.select`, with 95% Wilson intervals on both axes. A pick
with no wrong output is an open triangle at its LER's upper bound.

    python scripts/bp-comparison/plot_relay_tune.py --data runs/bp_relay_grid3 \
        [--budgets 100,200,300] [--variants loss,ladder] [--out tradeoff.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_tune as rt  # noqa: E402

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: per variant, a light, middle and dark shade: the budgets in order
SHADES = {
    "loss": ("#9cc3ee", "#2a78d6", "#123f7a"),
    "ladder": ("#f5b48f", "#eb6834", "#8f330f"),
    "lossless": ("#93dcbf", "#1baf7a", "#0b5e40"),
}
LABELS = {"loss": "loss BP", "ladder": "ladder BP", "lossless": "lossless BP"}
CIRCUITS = {
    "memory": "standard SE (memory)",
    "onebit4": "one-bit teleportation (onebit4)",
}
INK, GRID = "#52514e", "#e4e3df"


def x_of(r: rt.Row) -> float:
    """Its place on the LER axis: its LER (its bound if none wrong)."""
    return r.ler if r.wrong else r.bound


def draw(ax: Axes, g: rt.Graph, budget: int, color: str, label: str) -> None:
    """One variant at one budget: every configuration, and its picks joined."""
    rows = [rt.row(name, blocks, budget) for name, blocks in g.items()]
    ax.plot([x_of(r) for r in rows], [100 * r.convergence for r in rows],
            "o", ms=3, color=color, alpha=0.25, mec="none")  # fmt: skip
    picks = sorted(
        {t.pick.name: t.pick for t in rt.select(g, budget)}.values(), key=x_of
    )
    ax.plot([x_of(r) for r in picks], [100 * r.convergence for r in picks],
            "-", color=color, lw=1.4, label=label)  # fmt: skip
    for r in picks:
        x, y = x_of(r), 100 * r.convergence
        c_lo, c_hi = rt.wilson(r.converged, r.shots)
        yerr = [[y - 100 * c_lo], [100 * c_hi - y]]
        if r.wrong:
            l_lo, l_hi = rt.wilson(r.wrong, r.converged)
            ax.errorbar(x, y, xerr=[[x - l_lo], [l_hi - x]], yerr=yerr, fmt="o",
                        ms=4, color=color, elinewidth=0.9, capsize=2)  # fmt: skip
        else:
            ax.errorbar(x, y, yerr=yerr, fmt="<", ms=6, mfc="white", color=color,
                        elinewidth=0.9, capsize=2)  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--budgets", default="100,200,300")
    ap.add_argument("--variants", default="loss,ladder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", type=Path, help="only these (a JSON list)")
    args = ap.parse_args(argv)

    graphs, _, cap = rt.load(args.data, rt.names(args.configs))
    budgets = [int(b) for b in args.budgets.split(",")]
    if max(budgets) > cap:
        raise SystemExit(f"a budget above {cap}, the smallest cap of the runs")
    circuits = sorted({c for c, _ in graphs})
    fig, axes = plt.subplots(1, len(circuits), figsize=(6.2 * len(circuits), 5.4),
                             squeeze=False)  # fmt: skip
    for ax, circuit in zip(axes[0], circuits, strict=True):
        for variant in args.variants.split(","):
            for budget, color in zip(budgets, SHADES[variant], strict=False):
                g = graphs[(circuit, variant)]
                draw(ax, g, budget, color, f"{LABELS[variant]}, {budget} iterations")
        ax.set_xscale("log")
        ax.set_xlabel("LER: wrong / converged shots", fontsize=9, color=INK)
        ax.set_ylabel("converged shots (%)", fontsize=9, color=INK)
        ax.set_title(CIRCUITS.get(circuit, circuit), fontsize=10, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6, which="both")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(budgets), frameon=False,
               fontsize=8)  # fmt: skip
    fig.suptitle(
        "Vanilla relay BP: every configuration (faint); lines: the pick at each LER "
        "tier (relay_tune.py)\n95% Wilson intervals; open triangle: no wrong output, "
        "at the LER's upper bound",
        x=0.01, ha="left", fontsize=10,
    )  # fmt: skip
    rows = -(-len(labels) // len(budgets))
    fig.tight_layout(rect=(0, 0.035 * rows + 0.02, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
