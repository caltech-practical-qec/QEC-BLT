"""
The study's figures and the tables behind them.

`census_cells` reduces a census run to one row per point and loss scale, and
`tv_figure` draws the total variation against the number of lost atoms.
`ler_cells` reduces a run of the oracle arms to one row per point and arm
(`pooled_cells` pools them over points), and `ler_figure` draws per memory the
logical error rate against the physical error rate per arm, and under it each
arm's rate over the exact arm's on the same shots.
"""

from __future__ import annotations

import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from scripts.prior_mismatch import points, score, stats

#: The blue ramp the rates' colors are steps of (light surface), and the
#: rates whose curve ends are labeled.
RAMP = ("#9cc5f2", "#3987e5", "#1c5cab", "#08264d")
LABELED = (0.0005, 0.001, 0.002, 0.005)
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
#: The second figure's arms, in the legend's order: name, label, color,
#: marker. The warm ramp's steps are the multiples of our mismatch.
ARMS = (
    ("E", "exact priors (0)", INK, "o"),
    ("B", "our model (1)", "#3987e5", "o"),
    ("s2p2", "2 x our mismatch", "#f0a868", "s"),
    ("s4p4", "4 x", "#e07b39", "s"),
    ("s8p8", "8 x", "#b9501c", "s"),
    ("s16p16", "16 x", "#7a2e0b", "s"),
    ("A", "as shipped (finds the losses itself)", MUTED, "D"),
)
REFERENCE = "E"
#: The ticks of the ratio panel, written as plain numbers.
RATIO_TICKS = (0.125, 0.25, 0.5, 1, 2, 4, 8)
#: The fewest failures of the exact arm at a point pooled over (`pooled_cells`).
POOL_MIN_FAILURES = 10


def census_cells(census_dir: Path) -> list[dict[str, Any]]:
    """
    Reduce a census run to one row per point and loss scale.

    Args:
        census_dir: the run's directory (`run_census`).

    Returns:
        Rows of: `basis`, `per`, `scale`, `shots`, the means over the shots of
        `n_lost`, `tv`, `tv_phantom`, `tv_shift`, `kl`, `kl_phantom`,
        `kl_shift`, `n_changed`, `n_phantom`; `tv_sem`, the standard error of
        the mean total variation; and the counts of shots failing the support
        check (`shots_new`) and the coverage check (`shots_outside`).

    """
    means = (
        "n_lost", "tv", "tv_phantom", "tv_shift", "kl_phantom", "kl_shift",
        "n_changed", "n_phantom",
    )  # fmt: skip
    rows = []
    for basis, per in points.found(census_dir, ".npz"):  # every point, or stop
        z = np.load(Path(census_dir) / f"{points.tag(basis, per)}.npz")
        for scale in np.unique(z["scale"]):
            m = z["scale"] == scale
            row: dict[str, Any] = {
                "basis": basis, "per": per, "scale": float(scale),
            }  # fmt: skip
            row["shots"] = int(m.sum())
            row.update({k: float(z[k][m].mean()) for k in means})
            row["kl"] = row["kl_phantom"] + row["kl_shift"]
            row["tv_sem"] = float(z["tv"][m].std(ddof=1) / np.sqrt(m.sum()))
            row["shots_new"] = int((z["n_new"][m] > 0).sum())
            row["shots_outside"] = int((~z["gauge_inside"][m]).sum())
            rows.append(row)
    return rows


def tv_figure(census_dir: Path, out: Path) -> None:
    """
    Draw the total variation of our model from the exact one against the
    number of lost atoms.

    One panel per memory; per physical error rate the shots (faint) and the
    mean of each loss scale (line and markers), the circuit's own loss rate
    (scale 1) ringed. Both axes are logarithmic, shared by the panels.

    Args:
        census_dir: the census run's directory.
        out: the image to write (its suffix picks the format).

    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cells = census_cells(census_dir)
    bases = [b for b in points.BASES if any(c["basis"] == b for c in cells)]
    pers = sorted({c["per"] for c in cells})
    ramp = LinearSegmentedColormap.from_list("per", RAMP)
    color = {p: ramp(i / max(len(pers) - 1, 1)) for i, p in enumerate(pers)}
    fig, axes = plt.subplots(
        1, len(bases), figsize=(4.9 * len(bases), 4.3), sharex=True, sharey=True,
        squeeze=False,
    )  # fmt: skip
    for ax, basis in zip(axes[0], bases, strict=True):
        for per in pers:
            path = Path(census_dir) / f"{points.tag(basis, per)}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            seen = z["n_lost"] > 0
            ax.scatter(
                z["n_lost"][seen], z["tv"][seen], s=4, color=color[per], alpha=0.13,
                linewidths=0, rasterized=True, zorder=1,
            )  # fmt: skip
            rows = [c for c in cells if c["basis"] == basis and c["per"] == per]
            x = [c["n_lost"] for c in rows]
            y = [c["tv"] for c in rows]
            ax.plot(
                x, y, color=color[per], lw=1.8, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=0.9, zorder=3,
                label=f"{100 * per:g}%",
            )  # fmt: skip
            own = [c for c in rows if c["scale"] == 1.0]
            ax.scatter(
                [c["n_lost"] for c in own], [c["tv"] for c in own], s=95,
                facecolors="none", edgecolors=INK, linewidths=1.0, zorder=4,
            )  # fmt: skip
            if per in LABELED:
                ax.annotate(
                    f"{100 * per:g}%", (x[-1], y[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=INK_2,
                )  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{basis} memory", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("lost atoms in the shot", fontsize=9.5, color=INK_2)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(x=0.12)
        ax.tick_params(colors=MUTED, labelsize=8.5, which="both")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    axes[0][0].set_ylabel(
        "total variation from the exact model", fontsize=9.5, color=INK_2
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    ring = Line2D(
        [], [], ls="", marker="o", ms=9, markerfacecolor="none",
        markeredgecolor=INK, markeredgewidth=1.0,
    )  # fmt: skip
    fig.legend(
        [*handles, ring], [*labels, "the circuit's own loss rate"],
        title="physical error rate", fontsize=8, title_fontsize=8, frameon=False,
        loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=INK_2,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def ler_cells(
    run_root: Path,
    cascade: str,
    scoring: str,
    pers: tuple[float, ...] | None = None,
    accepted: Collection[str] | None = None,
    select: score.Selection | None = None,
    arms: Collection[str] | None = None,
    exact: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Reduce a run of the oracle arms to one row per point and arm.

    Args:
        run_root: the run's directory (`oracle/<tag>`: one directory a point).
        cascade: the cascade's name (the arms' directory).
        scoring: how an unaccepted shot counts, "bp" or "fallback" (`score`).
        pers: the physical error rates kept (None: every point of the run,
            `points.found`, which stops on a directory that is not a point's).
        accepted, select, arms: the accept labels that count, the blocks
            scored and the arms scored (`score.Run.load`; None: all).
        exact: per memory, the arm scored as its exact reference in place of
            `REFERENCE` (X: `Eall`, each shot's exact model in full); its rows
            are written as `REFERENCE`'s with `exact_arm` naming it. Needs `arms`.

    Returns:
        Rows of: `basis`, `per`, `arm`, `shots`, `blocks` (as ranges of block
        numbers), `seeding` ("+"-joined where they mix), `wrong_accepts`,
        `unaccepted`, `failures`, `rate` with its 95% interval `rate_lo`,
        `rate_hi`, `ml_failures` (the ML fallback alone; None where it has not
        decoded the point), and against the exact arm on the same shots
        `only_arm`, `only_exact` (shots only one of the two fails on) and
        `ratio`, `ratio_lo`, `ratio_hi` (None where the exact arm never fails).
        A point with no block every arm has decoded is left out; under
        "fallback" so is one whose ML fallback lags the arms, said on stderr.

    """
    from qec_atom.evaluation.metrics import wilson_interval

    exact = {b: a for b, a in (exact or {}).items() if a != REFERENCE}
    if exact and arms is None:
        raise ValueError("an exact arm in place of the reference needs the arms named")
    rows = []
    for basis, per in points.found(run_root):
        if pers is not None and per not in pers:
            continue
        ref_arm = exact.get(basis, REFERENCE)
        load = arms
        if ref_arm != REFERENCE:
            assert arms is not None  # refused above
            load = [ref_arm if a == REFERENCE else a for a in arms]
        run = score.Run.load(
            Path(run_root) / points.tag(basis, per), cascade, accepted, select, load
        )
        if not run.shots:
            continue
        if scoring not in run.scorings():
            print(
                f"[ler_cells] {basis} {100 * per:g}% left out: the ML fallback has "
                f"decoded {run.ml_blocks} of the {run.blocks} blocks every arm has",
                file=sys.stderr,
                flush=True,
            )
            continue
        ref = run.failures(ref_arm, scoring) if ref_arm in run.arms else None
        ml = None if run.ml_wrong is None or run.ml_partial else int(run.ml_wrong.sum())
        for arm in run.arms:
            fail = run.failures(arm, scoring)
            lo, hi = wilson_interval(int(fail.sum()), run.shots)
            r = None if ref is None else score.ratio(fail, ref)
            only = (None, None) if ref is None else stats.discordant(fail, ref)
            row = {
                "basis": basis, "per": per,
                "arm": REFERENCE if arm == ref_arm else arm, "shots": run.shots,
                "blocks": score.ranges_text(run.block_numbers),
                "seeding": "+".join(run.seedings),
                "wrong_accepts": int(run.wrong[arm].sum()),
                "unaccepted": int(run.unaccepted[arm].sum()),
                "failures": int(fail.sum()),
                "rate": float(fail.mean()), "rate_lo": lo, "rate_hi": hi,
                "ml_failures": ml,
                "only_arm": only[0], "only_exact": only[1],
                "ratio": r and r[0], "ratio_lo": r and r[1],
                "ratio_hi": r and r[2],
            }  # fmt: skip
            if arm == ref_arm != REFERENCE:
                row["exact_arm"] = ref_arm
            rows.append(row)
    return rows


def pooled_cells(
    cells: list[dict[str, Any]],
    min_failures: int = POOL_MIN_FAILURES,
    arms: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Pool `ler_cells` over the points that can carry a ratio.

    A point is pooled when every arm of the figure (`ARMS`, or `arms`) is decoded
    there and the exact arm fails on at least `min_failures` shots. The paired
    counts add over points; the pooled ratio is the summed failures over the exact
    arm's, so a point weighs by its failures.

    Args:
        cells: `ler_cells`' rows.
        min_failures: the fewest failures of the exact arm at a pooled point.
        arms: the arms pooled, the exact one among them (default: `ARMS`).

    Returns:
        Per memory ("Z", "X") and for both ("both"), one row per arm but the exact
        one: `basis`, `arm`, `pers` (the pooled rates), `shots`, `failures`,
        `exact_failures`, `only_arm`, `only_exact`, `p` (the exact two-sided paired
        test) and `ratio`, `ratio_lo`, `ratio_hi`; empty where no point is pooled.

    """
    names = [a for a, *_ in ARMS if arms is None or a in arms]
    by_point: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for c in cells:
        by_point.setdefault((c["basis"], c["per"]), {})[c["arm"]] = c
    kept = {
        k: v
        for k, v in by_point.items()
        if all(a in v for a in names) and v[REFERENCE]["failures"] >= min_failures
    }
    rows = []
    for basis in (*points.BASES, "both"):
        here = [v for (b, _), v in sorted(kept.items()) if basis in (b, "both")]
        if not here:
            continue
        pers = sorted({v[REFERENCE]["per"] for v in here})
        for arm in names:
            if arm == REFERENCE:
                continue
            shots = sum(v[arm]["shots"] for v in here)
            fails = sum(v[arm]["failures"] for v in here)
            only_arm = sum(v[arm]["only_arm"] for v in here)
            only_exact = sum(v[arm]["only_exact"] for v in here)
            r = score.ratio_of_counts(fails - only_arm, only_arm, only_exact, shots)
            rows.append(
                {
                    "basis": basis, "arm": arm, "pers": pers, "shots": shots,
                    "failures": fails,
                    "exact_failures": sum(v[REFERENCE]["failures"] for v in here),
                    "only_arm": only_arm, "only_exact": only_exact,
                    "p": stats.mcnemar(only_arm, only_exact),
                    "ratio": r and r[0], "ratio_lo": r and r[1],
                    "ratio_hi": r and r[2],
                }
            )  # fmt: skip
    return rows


def _column(rows: list[dict[str, Any]], key: str) -> Any:
    """The rows' `key` as floats, None as NaN (a 0 stays 0)."""
    return np.array([np.nan if c[key] is None else c[key] for c in rows], dtype=float)


def ler_figure(
    cells: list[dict[str, Any]], out: Path, tv: dict[tuple[str, float], float] | None
) -> None:
    """
    Draw the logical error rate against the physical error rate under each
    arm, and under it each arm's logical error rate over the exact arm's.

    One column per memory. Top: the rate of each arm with its 95% interval,
    the exact arm as a ring. Bottom: where the exact arm fails, the paired
    ratio to it with its 95% interval (`score.ratio`). A rate or ratio of 0 is
    drawn as its upper limit, a downward triangle.

    Args:
        cells: `ler_cells`' rows.
        out: the image to write.
        tv: per `(basis, per)` the total variation of our model from the
            exact one at the circuit's own loss rate, written along the top;
            None leaves it out.

    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    bases = [b for b in points.BASES if any(c["basis"] == b for c in cells)]
    arms = [a for a in ARMS if any(c["arm"] == a[0] for c in cells)]
    step = 0.0055
    fig, axes = plt.subplots(
        2, len(bases), figsize=(5.4 * len(bases), 6.2), sharex="col", sharey="row",
        squeeze=False, gridspec_kw={"height_ratios": (3, 2), "hspace": 0.08},
    )  # fmt: skip
    for col, basis in enumerate(bases):
        top, low = axes[0][col], axes[1][col]
        for i, (arm, label, color, marker) in enumerate(arms):
            rows = sorted(
                (c for c in cells if c["basis"] == basis and c["arm"] == arm),
                key=lambda c: c["per"],
            )
            at = np.array([100 * c["per"] for c in rows])
            x = at + step * (i - (len(arms) - 1) / 2)
            seen = np.array([c["failures"] > 0 for c in rows], dtype=bool)
            rate = np.array([c["rate"] for c in rows])
            lo = np.array([c["rate_lo"] for c in rows])
            hi = np.array([c["rate_hi"] for c in rows])
            open_face = arm == REFERENCE
            style = {
                "color": color, "marker": marker, "ms": 4.5 if marker == "s" else 5,
                "markerfacecolor": "white" if open_face else color,
                "markeredgecolor": color, "markeredgewidth": 1.1,
            }  # fmt: skip
            ring = {"ms": 8, "markerfacecolor": "none"} if open_face else {}
            top.errorbar(
                at[seen], rate[seen], yerr=[(rate - lo)[seen], (hi - rate)[seen]],
                lw=1.3 if arm in (REFERENCE, "B") else 0.9, elinewidth=0.9,
                ls=":" if arm == "A" else "-",
                zorder=3 + (arm == "B") + 2 * open_face,
                label=label, **{**style, **ring},
            )  # fmt: skip
            top.plot(
                at[~seen], hi[~seen], ls="", marker="v", ms=5, color=color,
                markerfacecolor="none", markeredgewidth=1.0, zorder=3,
            )  # fmt: skip
            if arm == REFERENCE:
                continue
            r, r_lo, r_hi = (_column(rows, f"ratio{k}") for k in ("", "_lo", "_hi"))
            has = ~np.isnan(r)
            # a ratio of 0 does not fit a log axis: draw its 95% upper limit
            zero, pos = has & (r == 0), has & (r > 0)
            low.errorbar(
                x[pos], r[pos], ls="", elinewidth=0.9, zorder=3,
                yerr=[np.clip(r - r_lo, 0, None)[pos], np.clip(r_hi - r, 0, None)[pos]],
                **style,
            )  # fmt: skip
            low.plot(
                x[zero], r_hi[zero], ls="", marker="v", ms=5, color=color,
                markerfacecolor="none", markeredgewidth=1.0, zorder=3,
            )  # fmt: skip
        low.axhline(1.0, color=INK, lw=0.9, zorder=2)
        top.set_yscale("log")
        low.set_yscale("log")
        low.yaxis.set_major_locator(FixedLocator(RATIO_TICKS))
        low.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        low.yaxis.set_minor_locator(NullLocator())
        top.set_title(
            f"{basis} memory", fontsize=10, color=INK, loc="left", pad=22 if tv else 6
        )
        low.set_xlabel("physical error rate (%)", fontsize=9.5, color=INK_2)
        pers = sorted({c["per"] for c in cells if c["basis"] == basis})
        low.set_xticks([100 * p for p in pers])
        low.set_xticklabels([f"{100 * p:g}" for p in pers])
        if tv:
            sec = top.secondary_xaxis("top")
            have = [p for p in pers if (basis, p) in tv]
            sec.set_xticks([100 * p for p in have])
            sec.set_xticklabels([f"{tv[(basis, p)]:.2f}" for p in have])
            sec.tick_params(colors=MUTED, labelsize=7.5, length=2)
            sec.spines["top"].set_visible(False)
            sec.set_xlabel(
                "total variation of our model from the exact one (Figure 1)",
                fontsize=8, color=MUTED,
            )  # fmt: skip
        for ax in (top, low):
            ax.grid(True, which="major", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=8.5, which="both")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
    axes[0][0].set_ylabel("logical error rate a shot", fontsize=9.5, color=INK_2)
    axes[1][0].set_ylabel("LER / LER with exact priors", fontsize=9.5, color=INK_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    limit = Line2D(
        [], [], ls="", marker="v", ms=5, markerfacecolor="white",
        markeredgecolor=INK_2, markeredgewidth=1.0,
    )  # fmt: skip
    fig.legend(
        [*handles, limit], [*labels, "no failure: 95% upper limit"],
        title="priors handed to the decoder", fontsize=8, title_fontsize=8,
        frameon=False, loc="center left", bbox_to_anchor=(0.93, 0.5),
        labelcolor=INK_2,
    )  # fmt: skip
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
