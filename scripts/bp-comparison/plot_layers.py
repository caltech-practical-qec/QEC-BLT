"""
Plot plain BP under the schedules of `layer_analysis.py`.

From every run in `data_layers/`, beside the 24 colored layers of `data/`, one
panel per schedule and circuit:

    plots/layers_convergence.png   converged shots against iterations
    plots/layers_ler.png           wrong / converged shots (log)

Latched counts, both bases pooled, with 95% Wilson intervals at each curve's
shots (given in each panel title). A point of 0 wrong is an open triangle at
the interval's upper end.

    python scripts/bp-comparison/plot_layers.py      # needs matplotlib
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer_analysis as la  # noqa: E402

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PLOTS_DIR = HERE / "plots"
COLORS = {"loss": "#2a78d6", "ladder": "#eb6834", "lossless": "#1baf7a"}
LABELS = {"loss": "loss BP", "ladder": "ladder BP (patches)", "lossless": "lossless BP"}
NUDGE = {"loss": -1.5, "ladder": 0.0, "lossless": 1.5}
CIRCUIT_NAMES = {"onebit4": "one-bit teleportation", "memory": "standard SE"}
INK, GRID = "#52514e", "#e4e3df"
Z = 1.96
#: the reference panel: the 24 colored layers, from `data/`
REFERENCE = la.Point("24 colored (main)", "colored", 0.002)


def reference(circuit: str) -> dict[str, la.Curve]:
    """The 24 colored layers' curves of `circuit` at 0.2% from `data/`."""
    out: dict[str, la.Curve] = {}
    pattern = f"{circuit}_dep0.002_loss0.002_150iters_bp_colored_*shots.json"
    for path in sorted(DATA_DIR.glob(pattern)):
        run = json.loads(path.read_text())
        patched = run["decoders"].get("loss_model", {}).get("correlation_patches")
        for v in la.VARIANTS:
            if v not in run["bp"] or (v == "ladder" and not patched):
                continue
            c = out.setdefault(v, la.Curve(list(run["bp"]["iterations"])))
            for b in la.BASES:
                latched = run["bp"][v][b]["latched"]
                c.shots += int(run["shots"][b])
                c.accepted = la._add(
                    c.accepted,
                    [x + y for x, y in zip(latched["correct"], latched["wrong"])],
                )
                c.wrong = la._add(c.wrong, latched["wrong"])
    return out


def wilson(
    k: npt.NDArray[Any], n: npt.NDArray[Any] | int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """95% Wilson score interval of k successes in n trials."""
    p = k / n
    c = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    h = Z / (1 + Z**2 / n) * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return np.maximum(c - h, 0.0), c + h


def _style(ax: Axes) -> None:
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8)
    ax.set_xticks(range(0, la.ITERS + 1, 30))


def plot(kind: str, curves: dict[tuple[str, str, str], la.Curve]) -> Path:
    """One figure: `kind` "convergence" or "ler"."""
    points = [la.POINTS[0], REFERENCE, *la.POINTS[1:]]
    fig, axes = plt.subplots(
        len(la.CIRCUITS), len(points), figsize=(3.4 * len(points), 6.8),
        sharex=True, sharey="row" if kind == "convergence" else True,
    )  # fmt: skip
    # the smallest and largest value drawn, so the shared log axis of the "ler"
    # figure holds every one of them
    low, high = np.inf, 0.0
    for i, circuit in enumerate(la.CIRCUITS):
        ref = reference(circuit)
        for j, p in enumerate(points):
            ax = axes[i, j]
            _style(ax)
            shots = set()
            for v, color in COLORS.items():
                c = ref.get(v) if p is REFERENCE else curves.get((p.name, circuit, v))
                if c is None or not c.shots:
                    continue
                shots.add(c.shots)
                it = np.array(c.iterations)
                acc, wr = np.array(c.accepted), np.array(c.wrong)
                if kind == "convergence":
                    lo, hi = wilson(acc, c.shots)
                    pct = 100 * acc / c.shots
                    ax.plot(it, pct, color=color, lw=0.8, alpha=0.6)
                    ax.errorbar(
                        it, pct, yerr=(pct - 100 * lo, 100 * hi - pct), fmt="o",
                        ms=2.5, color=color, elinewidth=1.0, capsize=2,
                        label=LABELS[v],
                    )  # fmt: skip
                else:
                    ok = acc > 0
                    lo, hi = wilson(wr[ok], acc[ok])
                    x = it[ok] + NUDGE[v]
                    seen = wr[ok] > 0
                    rate = wr[ok][seen] / acc[ok][seen]
                    ax.errorbar(
                        x[seen], rate, yerr=(rate - lo[seen], hi[seen] - rate),
                        fmt="o", ms=3, color=color, elinewidth=0.9, capsize=1.5,
                        label=LABELS[v],
                    )  # fmt: skip
                    ax.plot(x[~seen], hi[~seen], "v", ms=4, mfc="white", color=color)
                    drawn = np.concatenate([lo[seen], hi])
                    drawn = drawn[drawn > 0]
                    if drawn.size:
                        low, high = min(low, drawn.min()), max(high, drawn.max())
            n = (
                " / ".join(f"{s:,}" for s in sorted(shots)) + " shots"
                if shots
                else "no data yet"
            )
            ax.set_title(
                f"{p.name}, {p.noise * 100:g}%\n{n}", fontsize=9, color=INK,
                loc="left",
            )  # fmt: skip
            if j == 0:
                what = (
                    "converged shots (%)"
                    if kind == "convergence"
                    else ("wrong / converged")
                )
                ax.set_ylabel(
                    f"{CIRCUIT_NAMES[circuit]}\n{what}", fontsize=9, color=INK
                )
            if kind == "ler":
                ax.set_yscale("log")
            if i == len(la.CIRCUITS) - 1:
                ax.set_xlabel("BP iterations", fontsize=9, color=INK)
    if kind == "ler" and high > 0:
        # padded so no marker sits on an edge (the axes share y)
        axes[0, 0].set_ylim(low / 2, high * 2)
    handles, labels = max(
        (ax.get_legend_handles_labels() for ax in axes.flat), key=lambda hl: len(hl[1])
    )
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    title = (
        "converged shots" if kind == "convergence"
        else "wrong / converged shots (open triangle: 0 wrong, the upper bound)"
    )  # fmt: skip
    fig.suptitle(
        f"Plain BP by schedule, gross [[144,12,12]], 12 rounds, Pauli rate = total "
        f"loss rate: {title}; 95% Wilson intervals",
        x=0.01, ha="left", fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    PLOTS_DIR.mkdir(exist_ok=True)
    out = PLOTS_DIR / f"layers_{kind}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    curves = la.load()
    for kind in ("convergence", "ler"):
        print("wrote", plot(kind, curves))


if __name__ == "__main__":
    main()
