"""
Plot plain BP's loss, ladder and lossless runs against the number of iterations.

Reads the JSON files `job=bp_comparison` wrote to `data/`. Per circuit and noise
point, three PNGs in `plots/`, both bases pooled:

- `{circuit}_bp_{iters}iters_convergence_dep{noise}.png`: the share of shots BP
  converged on (latched, checked every 5 iterations);
- `..._wrong_dep{noise}.png`: the number of those shots whose observables are
  wrong;
- `..._ler_dep{noise}.png`: wrong / converged, on a log scale with 95% Wilson
  intervals.

Color is the variant; marker and line style are the noise point. Only the runs
of one BP schedule (`--layers`, `job.layers`) are summed; a schedule other than
224 layers is named in the PNGs. Ladder BP is taken from the runs without the
correlation patches, or with them under `--patches` (PNGs named `_patches`);
loss and lossless BP run no ladder, so they are summed from every run.

    python scripts/bp-comparison/plot_bp.py [--layers flooding|serial|colored|<n>]
        [--patches]

Needs matplotlib.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

#: one series: its counts and how it is drawn (`series`)
Series = dict[str, Any]

HERE = Path(__file__).resolve().parent
#: where `job=bp_comparison` writes its JSON files, and where the PNGs go
DATA_DIR = HERE / "data"
PLOTS_DIR = HERE / "plots"

#: The runs plotted: plain BP to 150 iterations (`load_runs`). A run of fewer shots
#: than MIN_SHOTS is a smoke test, left out.
ITERS = 150
MIN_SHOTS = 100_000
#: the default schedule, which the PNGs do not name; and the named schedules
#: (`deploy.bp_comparison.schedule`)
DEFAULT_LAYERS = "224"
FLOODING, SERIAL, COLORED = "flooding", "serial", "colored"
SCHEDULE_TITLES = {
    FLOODING: "flooding",
    SERIAL: "serial (one check per layer)",
    COLORED: "24 colored layers",
}
NAMED = (FLOODING, SERIAL, COLORED)
CIRCUITS = {
    "knill4": "Knill teleportation every 4 rounds",
    "onebit4": "one-bit teleportation every 4 rounds",
    "memory": "memory",
}
#: noise point (dep = loss rate) -> (line style, marker)
NOISE = {
    0.00125: ("-", "o"),
    0.002: ("--", "s"),
    0.0025: (":", "^"),
}
#: decoder variant (`deploy.bp_comparison.VARIANTS`) -> (label, color)
VARIANTS = {
    "loss": ("loss BP", "#2a78d6"),
    "ladder": ("ladder BP", "#eb6834"),
    "lossless": ("lossless BP", "#1baf7a"),
}
BASES = ("X", "Z")
#: the LER plot's largest sideways nudge of a series, in iterations, so that
#: neighboring error bars do not overlap
LER_SPREAD = 1.8
#: the data points' size, and the guide lines' width
MARKER_SIZE = 4
GUIDE_WIDTH = 1.0
#: the z of a two-sided 95% interval
Z95 = 1.96
#: recessive ink for the axes, grid and text
INK = "#52514e"
GRID = "#e4e3df"


def schedule(layers: str) -> str:
    """
    A `--layers` value as the JSON records it (`decoders.bp.layers`): "flooding",
    "serial", "colored" or a number of layers; one layer is flooding.
    """
    if layers in NAMED:
        return layers
    if layers.startswith(COLORED):  # colored{K}: K classes of the coloring
        k = layers[len(COLORED) :]
        if not k.isdigit() or int(k) < 2:
            raise ValueError(f"--layers {layers!r}: colored{{K}} with K >= 2")
        return COLORED if int(k) == 24 else f"{COLORED}{int(k)}"
    if not layers.isdigit() or int(layers) < 1:
        raise ValueError(
            f"--layers {layers!r}: a number of layers, {FLOODING!r}, {SERIAL!r} "
            f"or {COLORED!r}"
        )
    return FLOODING if int(layers) == 1 else str(int(layers))


def schedule_tag(layers: str) -> str:
    """The schedule as the PNGs name it: nothing for `DEFAULT_LAYERS`."""
    if layers == DEFAULT_LAYERS:
        return ""
    named = layers in NAMED or layers.startswith(COLORED)
    return f"_{layers}" if named else f"_layers{layers}"


def schedule_title(layers: str) -> str:
    """The schedule as the plots' titles name it."""
    if layers.startswith(COLORED) and layers != COLORED:
        return f"{layers[len(COLORED) :]} colored layers"
    return SCHEDULE_TITLES.get(layers, f"{layers} layers")


def patched(run: dict[str, Any]) -> bool:
    """Whether a run's ladder had the correlation patches (False if unrecorded)."""
    model = run["decoders"].get("loss_model", {})
    return bool(model.get("correlation_patches", False))


def load_runs(
    circuit: str, noise: float, layers: str = DEFAULT_LAYERS, patches: bool = False
) -> dict[str, dict[str, Any]]:
    """
    Plain BP's counts of one circuit, noise point and schedule, summed over runs.

    Runs on the same seeds decoded the same shots and add variants; runs on
    other seeds add shots. So each variant is summed over every run that has it,
    and no (basis, seed) may count twice for a variant. Ladder BP is taken only
    from the runs whose correlation patches match `patches`. Smoke runs (under
    `MIN_SHOTS`) are left out: their shots are also in a full run on that seed.

    Returns:
        Per variant: `{"iterations", "accepted", "wrong", "shots"}`, latched,
        both bases pooled: accepted and wrong-accepted shots at each checkpoint,
        and the shots decoded. Empty when no run is in `data/`.

    Raises:
        ValueError: If two runs decoded the same shots with the same variant.

    """
    pattern = f"{circuit}_dep{noise}_loss{noise}_{ITERS}iters_bp*shots.json"
    totals: dict[str, dict[str, Any]] = {}
    counted: dict[
        str, set[tuple[str, int]]
    ] = {}  # variant -> its (basis, seed) already summed
    for path in sorted(DATA_DIR.glob(pattern)):
        run = json.loads(path.read_text())
        if str(run["decoders"]["bp"]["layers"]) != layers:
            continue  # another schedule's run
        if sum(run["shots"].values()) < MIN_SHOTS:
            continue
        for variant in VARIANTS:
            if variant not in run["bp"]:
                continue
            if variant == "ladder" and patched(run) != patches:
                continue  # the other model's ladder
            total = totals.setdefault(
                variant,
                {
                    "iterations": np.array(run["bp"]["iterations"]),
                    "accepted": 0,
                    "wrong": 0,
                    "shots": 0,
                },
            )
            for basis in BASES:
                key = (basis, run["seeds"][basis])
                if key in counted.setdefault(variant, set()):
                    raise ValueError(
                        f"{path.name}: {variant} on basis {basis}, seed {key[1]} "
                        "is already counted from another run"
                    )
                counted[variant].add(key)
                counts = run["bp"][variant][basis]["latched"]
                total["accepted"] = (
                    total["accepted"]
                    + np.array(counts["correct"])
                    + np.array(counts["wrong"])
                )
                total["wrong"] = total["wrong"] + np.array(counts["wrong"])
                total["shots"] += run["shots"][basis]
    return totals


def wilson(
    k: npt.NDArray[np.float64], n: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    The 95% Wilson score interval of k successes in n trials, elementwise.

    Unlike the normal approximation it stays inside [0, 1] and gives zero
    successes a nonzero upper bound, which matters for the small wrong counts.

    Returns:
        (low, high).

    """
    p = k / n
    centre = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 / (1 + Z95**2 / n) * np.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2))
    return np.maximum(centre - half, 0.0), centre + half


def series(
    circuit: str, layers: str = DEFAULT_LAYERS, patches: bool = False
) -> list[Series]:
    """
    Every series of one circuit and BP schedule: per noise point with data, per
    variant; ladder BP with the correlation patches or without (`load_runs`).

    Returns:
        One dict per series: "noise", "variant", "label", "color",
        "linestyle", "marker", "iterations", "accepted", "wrong", "shots".

    """
    out = []
    for noise, (linestyle, marker) in NOISE.items():
        totals = load_runs(circuit, noise, layers, patches)
        if not totals:
            print(f"  no {noise * 100:g}% run in data/: left out")
            continue
        for variant, (label, color) in VARIANTS.items():
            if variant not in totals:
                print(f"  no {label} at {noise * 100:g}%: left out")
                continue
            total = totals[variant]
            print(f"  {label}, {noise * 100:g}%: {total['shots']:,} shots")
            out.append(
                {
                    "noise": noise,
                    "variant": variant,
                    "label": f"{label}, {noise * 100:g}%",
                    "color": color,
                    "linestyle": linestyle,
                    "marker": marker,
                    "iterations": total["iterations"],
                    "accepted": total["accepted"],
                    "wrong": total["wrong"],
                    "shots": total["shots"],
                }
            )
    return out


def draw_convergence(ax: Axes, lines: list[Series]) -> None:
    """
    Converged shots (%) against iterations, one line per series.
    """
    for s in lines:
        ax.plot(
            s["iterations"],
            100 * s["accepted"] / s["shots"],
            linestyle=s["linestyle"],
            linewidth=GUIDE_WIDTH,
            marker=s["marker"],
            markersize=MARKER_SIZE,
            color=s["color"],
        )
    # from 0 to a little above the highest series, not to 100: at high noise
    # every series stays far below it
    top = max(100 * s["accepted"].max() / s["shots"] for s in lines)
    ax.set_ylim(0, min(100, 1.1 * top))
    ax.set_ylabel("converged shots (%)", color=INK)


def draw_wrong(ax: Axes, lines: list[Series]) -> None:
    """
    Wrong accepts against iterations, one step line per series.
    """
    for s in lines:
        ax.plot(
            s["iterations"],
            s["wrong"],
            linestyle=s["linestyle"],
            linewidth=GUIDE_WIDTH,
            marker=s["marker"],
            markersize=MARKER_SIZE,
            color=s["color"],
        )
    ax.set_ylim(bottom=-0.4)  # a line at zero stays off the axis
    # the default locator's steps, whole numbers only
    ax.yaxis.set_major_locator(
        MaxNLocator(nbins="auto", steps=[1, 2, 2.5, 5, 10], integer=True)
    )
    shots = {s["shots"] for s in lines}
    of = f" (of {shots.pop():,} shots)" if len(shots) == 1 else ""
    ax.set_ylabel(f"wrong accepts{of}", color=INK)


def draw_ler(ax: Axes, lines: list[Series]) -> None:
    """
    The LER among converged shots (log scale) at every checkpoint.

    A checkpoint with wrong accepts is drawn at its LER with a 95% interval; one
    with none as an open marker at the interval's upper end, arrowed downwards.
    """
    nudges = np.linspace(-LER_SPREAD, LER_SPREAD, len(lines))
    for s, nudge in zip(lines, nudges):
        # a checkpoint where no shot has converged yet has no LER: left out
        some = s["accepted"] > 0
        x = s["iterations"][some] + nudge
        k, n = s["wrong"][some], s["accepted"][some]
        low, high = wilson(k, n)

        seen = k > 0
        ler = k[seen] / n[seen]
        bars = ax.errorbar(
            x[seen],
            ler,
            yerr=(ler - low[seen], high[seen] - ler),
            fmt=s["marker"],
            linestyle=s["linestyle"],
            color=s["color"],
            linewidth=GUIDE_WIDTH,
            markersize=MARKER_SIZE,
            elinewidth=0.9,
            capsize=1.5,
        )
        bars[-1][0].set_linestyle("-")  # the bars solid, whatever the line

        # no wrong accepts: only an upper bound, drawn as a downward arrow
        ax.errorbar(
            x[~seen],
            high[~seen],
            yerr=0.5 * high[~seen],
            uplims=True,
            fmt=s["marker"],
            color=s["color"],
            markerfacecolor="white",
            markersize=MARKER_SIZE,
            elinewidth=0.9,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, ITERS + LER_SPREAD + 1)  # room for the nudged last points
    ax.set_ylabel("wrong / converged shots", color=INK)


#: plot name -> (title, how to draw it)
PLOTS = {
    "convergence": ("Convergence", draw_convergence),
    "wrong": ("Wrong accepts", draw_wrong),
    "ler": (
        "LER among converged shots, log scale\n"
        "95% Wilson intervals; open: 0 wrong, upper bound",
        draw_ler,
    ),
}


def style(ax: Axes) -> None:
    """
    Recessive axes: a light horizontal grid, no top or right spine.
    """
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_xlim(0, ITERS)
    ax.set_xticks(range(0, ITERS + 1, 15))
    ax.set_xlabel("BP iterations", color=INK)


def plot(
    circuit: str,
    name: str,
    lines: list[Series],
    noise: float | None,
    layers: str = DEFAULT_LAYERS,
    patches: bool = False,
) -> Path:
    """
    Draw one plot of one circuit and save it as a PNG in `plots/`.

    Args:
        circuit: a key of `CIRCUITS`.
        name: a key of `PLOTS`.
        lines: the series to draw (`series`).
        noise: the one noise point `lines` holds, named in the title and the
            file; None for a plot of every noise point.
        layers: the BP schedule of `lines` (`schedule`), named in the title,
            and in the file unless it is `DEFAULT_LAYERS`.
        patches: whether ladder BP had the correlation patches, named in the
            title and the file when it did.

    Returns:
        The PNG's path.

    """
    title, draw = PLOTS[name]
    if noise is not None:
        title = f"{title}\nPauli rate = loss rate = {noise * 100:g}%"
    noises = {s["noise"] for s in lines}
    fig, ax = plt.subplots(figsize=(7, 5))
    style(ax)
    draw(ax, lines)
    ax.set_title(title, color=INK, loc="left", fontsize=10)

    handles = [
        Line2D(
            [],
            [],
            color=s["color"],
            linestyle=s["linestyle"],
            linewidth=GUIDE_WIDTH,
            marker=s["marker"],
            markersize=MARKER_SIZE + 1,
        )
        for s in lines
    ]
    fig.legend(
        handles,
        [s["label"] for s in lines],
        loc="lower center",
        # filled column by column: one column per noise point, its variants
        # top to bottom
        ncol=len({s["noise"] for s in lines}),
        frameon=False,
        fontsize=9,
        title="decoder, noise (Pauli rate = loss rate)",
        title_fontsize=9,
    )
    fig.suptitle(
        # two lines: one names the schedule and the code, the other the
        # circuit and the patches, so neither runs past the figure's width
        f"Plain BP ({schedule_title(layers)}), gross [[144,12,12]], 12 rounds\n"
        f"{CIRCUITS[circuit]}"
        f"{'; ladder with correlation patches' if patches else ''}",
        color="#0b0b0b",
        fontsize=11,
        x=0.02,
        ha="left",
    )
    rows = max(sum(s["noise"] == n for s in lines) for n in NOISE if n in noises)
    fig.tight_layout(rect=(0, 0.06 + 0.04 * rows, 1, 1))
    PLOTS_DIR.mkdir(exist_ok=True)
    at_noise = "" if noise is None else f"_dep{noise}"
    tag = schedule_tag(layers) + ("_patches" if patches else "")
    out = PLOTS_DIR / f"{circuit}_bp_{ITERS}iters{tag}_{name}{at_noise}.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--layers",
        default=DEFAULT_LAYERS,
        help="the BP schedule plotted: a number of layers (default "
        f"{DEFAULT_LAYERS}), {FLOODING}, {SERIAL}, {COLORED} (24) or colored{{K}}",
    )
    parser.add_argument(
        "--patches",
        action="store_true",
        help="ladder BP from the runs with the correlation patches",
    )
    args = parser.parse_args()
    layers = schedule(args.layers)
    for circuit in CIRCUITS:
        print(circuit)
        lines = series(circuit, layers, args.patches)
        # one plot per noise point: the variants at every checkpoint (and the
        # LER's error bars) are too many series for one plot of every noise
        for noise in NOISE:
            at_noise = [s for s in lines if s["noise"] == noise]
            if not at_noise:
                continue
            for name in PLOTS:
                path = plot(circuit, name, at_noise, noise, layers, args.patches)
                print(f"  wrote {path}")


if __name__ == "__main__":
    main()
