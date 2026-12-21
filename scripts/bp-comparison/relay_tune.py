"""
The relay-BP tuning table: for each circuit, variant and budget, the
configuration picked at each LER, from the per-shot results of `relay_grid.py`'s
runs (`*_shots.npz`).

At a budget of B iterations, vanilla relay BP outputs the lowest-weight
correction among the legs converged by B (`deploy.build.vanilla_pick`); a shot
with none is unconverged, not a failure. Each configuration thus has a
convergence (converged shots / shots) and an LER (wrong outputs / converged
shots), counted on the shots every configuration decoded (`common_shots`). At
each LER ceiling (`CEILINGS`), `tier` picks one configuration; a tier is listed
when its pick differs from the tier below's (`select`).

    python scripts/bp-comparison/relay_tune.py --data DIR [DIR ...] \
        [--budgets 100,200,300] [--configs some.json] [--contenders out.json] \
        [--variants loss,ladder] [--csv table.csv]

`--csv` writes the paper's comparison table (`comparison`). `--contenders`
writes every listed tier's best, pick and ties as a JSON list, for a top-up run
(`relay_grid.py --configs`); `--configs` ranks only the configurations of such
a list.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

#: the tiers' LER ceilings: ten per decade (the R10 series), 1e-5 to 0.1
R10 = (1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0)
CEILINGS = [m * 10.0**e for e in range(-5, -1) for m in R10] + [0.1]
#: the z at which a shot-by-shot difference counts (two standard errors)
Z = 2.0
#: the variants, in the order the table's columns take them
VARIANTS = ("loss", "ladder", "lossless")
#: the relay settings that must match across the runs compared. Not its cap
#: (`iterations`): a leg's gammas and layer orders do not depend on how many legs
#: follow, so a shot decodes the same up to the smaller cap.
SHARED = ("layers", "check_order", "layer_shuffle", "seed", "latch_every")
#: a configuration's knobs (`deploy.build.RelaySettings`)
KNOBS = ("gamma0", "gamma0_iters", "gamma_center", "gamma_width", "leg_max_iter",
         "quorum")  # fmt: skip


@dataclass
class Shots:
    """
    One configuration's shots of one basis and seed, all `[shots, quorum]`.

    Per shot, its first `quorum` converged legs: the iteration each ended at
    (-1 for none), its correction's weight and whether it was wrong.
    """

    conv_iter: npt.NDArray[np.int32]
    conv_weight: npt.NDArray[np.float32]
    conv_wrong: npt.NDArray[np.bool_]


#: per configuration name, its shots per (basis, seed)
Graph = dict[str, dict[tuple[str, int], Shots]]


def load(
    data_dirs: list[Path], only: set[str] | None = None
) -> tuple[dict[tuple[str, str], Graph], dict[str, dict[str, Any]], int]:
    """
    Every relay run with per-shot results in `data_dirs`.

    Args:
        data_dirs: Folders holding the runs' JSON and `*_shots.npz` files.
        only: The configuration names to keep; None for all.

    Returns:
        The graphs by `(circuit, variant)` on their common shots, every
        configuration's knobs by name, and the smallest cap of the runs (the
        largest budget they all read).

    Raises:
        ValueError: If runs differ in what they must share (`SHARED`, the loss
            model, the noise), a name has two sets of knobs, or one
            configuration's (basis, seed) is in two runs.

    """
    graphs: dict[tuple[str, str], Graph] = {}
    knobs: dict[str, dict[str, Any]] = {}
    shared = None
    cap = math.inf
    paths = sorted(p for d in data_dirs for p in d.glob("*_relay*shots.json"))
    for path in paths:
        run = json.loads(path.read_text())
        relay = run["decoders"]["relay"]
        cap = min(cap, int(relay["iterations"]))
        these = (
            [relay.get(k) for k in SHARED],
            run["decoders"].get("loss_model"),
            run["noise"],
            relay.get("selection"),
        )
        shared = shared or these
        if these != shared:
            raise ValueError(f"{path.name}: settings differ from another run's")
        arrays = np.load(path.with_name(path.stem + "_shots.npz"))
        for key in arrays.files:
            name, variant, basis, what = key.split("/")
            if what != "conv_iter" or (only is not None and name not in only):
                continue
            k = {knob: relay["configs"][name][knob] for knob in KNOBS}
            if knobs.setdefault(name, k) != k:
                raise ValueError(f"{path.name}: {name} has other knobs elsewhere")
            blocks = graphs.setdefault((run["circuit"], variant), {}).setdefault(
                name, {}
            )
            block = (basis, int(run["seeds"][basis]))
            if block in blocks:
                raise ValueError(f"{path.name}: {name} {variant} {block} is twice")
            stem = f"{name}/{variant}/{basis}"
            blocks[block] = Shots(
                arrays[f"{stem}/conv_iter"],
                arrays[f"{stem}/conv_weight"],
                arrays[f"{stem}/conv_wrong"],
            )
    return (
        {key: common_shots(g) for key, g in graphs.items()},
        knobs,
        int(cap) if paths else 0,
    )


def common_shots(g: Graph) -> Graph:
    """
    `g` on the shots every configuration decoded.

    Keeps the (basis, seed) blocks all configurations have, each cut to the
    shortest one's length. Blocks of one length on a seed hold the same shots;
    a shorter block holds the first shots of each sampler shard, so cut by index
    it shares only its first shard's shots with a longer one.

    Raises:
        ValueError: If no block is common to every configuration.

    """
    blocks = set.intersection(*(set(b) for b in g.values()))
    if not blocks:
        raise ValueError(f"no shots every configuration decoded: {sorted(g)}")
    out: Graph = {name: {} for name in g}
    for block in sorted(blocks):
        n = min(len(g[name][block].conv_iter) for name in g)
        for name in g:
            s = g[name][block]
            out[name][block] = Shots(
                s.conv_iter[:n], s.conv_weight[:n], s.conv_wrong[:n]
            )
    return out


def outputs(
    s: Shots, budget: int
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.integer[Any]]]:
    """
    Per shot at `budget`: converged, wrong, and the iterations it ran.

    A shot's output is its first lowest-weight leg converged by `budget`; it ran
    to its quorum-th converged leg, else to `budget`.
    """
    by = (s.conv_iter >= 0) & (s.conv_iter <= budget)
    converged = cast("npt.NDArray[np.bool_]", by.any(axis=1))
    out = np.argmin(np.where(by, s.conv_weight, np.inf), axis=1)
    wrong = converged & s.conv_wrong[np.arange(len(out)), out]
    stop = s.conv_iter[:, -1]
    iterations = np.where((stop >= 0) & (stop <= budget), stop, budget)
    return converged, wrong, iterations


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval of `k` successes in `n` trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(centre - half, 0.0), min(centre + half, 1.0)


@dataclass
class Row:
    """One configuration at one budget, all its shots summed."""

    name: str
    shots: int
    converged: int
    wrong: int
    mean_iters: float

    @property
    def convergence(self) -> float:
        """Converged shots / shots."""
        return self.converged / self.shots

    @property
    def ler(self) -> float:
        """Wrong outputs / converged shots."""
        return self.wrong / self.converged if self.converged else math.nan

    @property
    def bound(self) -> float:
        """The upper end of the LER's 95% Wilson interval."""
        return wilson(self.wrong, self.converged)[1]


def row(name: str, blocks: dict[tuple[str, int], Shots], budget: int) -> Row:
    """One configuration's `Row` at `budget`."""
    c, w, it = (
        np.concatenate(x) for x in zip(*(outputs(s, budget) for s in blocks.values()))
    )
    return Row(name, len(c), int(c.sum()), int(w.sum()), float(it.mean()))


def z_more(g: Graph, a: str, b: str, budget: int, what: int) -> float:
    """
    McNemar z that `a` has more shots of `what` (0 converged, 1 wrong) than `b`.

    Paired shot by shot (`common_shots`); 0 if no shot differs.
    """
    a_only = b_only = 0
    for block in g[a]:
        x = outputs(g[a][block], budget)[what]
        y = outputs(g[b][block], budget)[what]
        a_only += int(np.sum(x & ~y))
        b_only += int(np.sum(y & ~x))
    differ = a_only + b_only
    return (a_only - b_only) / math.sqrt(differ) if differ else 0.0


CONVERGED, WRONG = 0, 1


@dataclass
class Tier:
    """One LER ceiling: its most converged, those tied with it, and the pick."""

    ceiling: float
    best: Row
    tied: list[Row]  # the best and those tied with it
    pick: Row


def tier(g: Graph, rows: list[Row], budget: int, ceiling: float) -> Tier | None:
    """
    The tier at `ceiling` of `rows` (`g`'s at `budget`); None if empty.

    The tier holds every configuration whose LER's 95% Wilson upper end is at or
    under `ceiling`. Its best converges most (ties: fewer mean iterations); the
    others are tied with it unless it converges on significantly more of the
    shots both decoded (McNemar z >= 2). The pick is the best, unless tied ones
    have significantly fewer wrong outputs: then the most converged of those.
    """
    # 1. the tier: every configuration whose LER bound is under the ceiling
    members = [r for r in rows if r.bound <= ceiling]
    if not members:
        return None
    # 2. the most converged, and those it does not significantly beat
    best = max(members, key=lambda r: (r.convergence, -r.mean_iters))
    tied = [r for r in members if z_more(g, best.name, r.name, budget, CONVERGED) < Z]
    # 3. the best, unless tied ones are significantly less wrong than it
    less_wrong = [r for r in tied if z_more(g, best.name, r.name, budget, WRONG) >= Z]
    pick = max(less_wrong or [best], key=lambda r: (r.convergence, -r.mean_iters))
    return Tier(ceiling, best, tied, pick)


def every_tier(g: Graph, budget: int) -> list[Tier | None]:
    """The tier at every one of `CEILINGS` (None where empty)."""
    rows = [row(name, g[name], budget) for name in sorted(g)]  # ties: by name
    return [tier(g, rows, budget, ceiling) for ceiling in CEILINGS]


def select(g: Graph, budget: int) -> list[Tier]:
    """The tiers at `budget`, each listed when its pick differs from the last."""
    tiers: list[Tier] = []
    for t in every_tier(g, budget):
        if t and (not tiers or t.pick.name != tiers[-1].pick.name):
            tiers.append(t)
    return tiers


def _line(r: Row) -> str:
    lo, hi = wilson(r.wrong, r.converged)
    return (
        f"{r.name:32s} {100 * r.convergence:7.2f}% {r.wrong:5d}/{r.converged:<6d} "
        f"{r.ler:8.1e} [{lo:7.1e}, {hi:7.1e}] {r.mean_iters:6.1f}"
    )


HEAD = (
    f"{'configuration':32s} {'converged':>8s} {'wrong/conv':>12s} {'LER':>8s} "
    f"{'95% interval':>18s} {'mean it':>7s}"
)


def table(g: Graph, budget: int) -> str:
    """The picks per tier, then every configuration by its LER bound."""
    lines = [f"  {'tier':11s} {HEAD}"]
    for t in select(g, budget):
        lines.append(f"  <= {t.ceiling:<8.2e} {_line(t.pick)}   pick")
        if t.best is not t.pick:
            lines.append(f"  {'':11s} {_line(t.best)}   most converged")
        others = [r.name for r in t.tied if r not in (t.best, t.pick)]
        if others:
            lines.append(f"  {'':11s} also tied: {', '.join(others)}")
    lines.append(f"  every configuration, by its LER bound:\n  {'':11s} {HEAD}")
    rows = sorted((row(n, g[n], budget) for n in g), key=lambda r: (r.bound, r.name))
    lines += [f"  {'':11s} {_line(r)}" for r in rows]
    return "\n".join(lines)


def comparison(
    graphs: dict[tuple[str, str], Graph], variants: list[str], budgets: list[int]
) -> list[dict[str, Any]]:
    """
    The paper's comparison table (`--csv`), one row per LER ceiling.

    Per circuit, budget and variant (columns `{circuit}_{budget}_{variant}_...`,
    `CELLS`), the pick at that ceiling with its convergence and LER and their
    95% Wilson error bars; a pick repeats over the ceilings it spans. The rows
    run from the first ceiling any column reaches to the first above which no
    pick changes.
    """
    circuits = sorted({c for c, _ in graphs})
    tiers = {
        (c, b, v): every_tier(graphs[(c, v)], b)
        for c in circuits
        for b in budgets
        for v in variants
    }
    first = min(i for ts in tiers.values() for i, t in enumerate(ts) if t)
    last = max(_settled(ts) for ts in tiers.values())
    out = []
    for i in range(first, last + 1):
        line: dict[str, Any] = {"ler_ceiling": f"{CEILINGS[i]:.3g}"}
        for (c, b, v), ts in tiers.items():
            t = ts[i]
            line |= _cells(f"{c}_{b}_{v}", t.pick if t else None)
        out.append(line)
    return out


def _settled(ts: list[Tier | None]) -> int:
    """The first ceiling from which every tier has the top one's pick."""
    top = ts[-1].pick.name if ts[-1] else None
    return 1 + max(
        (i for i, t in enumerate(ts) if t and t.pick.name != top), default=-1
    )


#: the cells of each circuit, budget and variant in the `--csv` table; `_minus`
#: and `_plus` are the error bars below and above, to the ends of the 95% Wilson
#: interval (not symmetric)
CELLS = ("config", "shots", "converged", "convergence", "convergence_minus",
         "convergence_plus", "wrong", "ler", "ler_minus", "ler_plus")  # fmt: skip


def _cells(column: str, r: Row | None) -> dict[str, Any]:
    """`r`'s cells, each named `{column}_{cell}`; blank if no pick."""
    if r is None:
        return {f"{column}_{c}": "" for c in CELLS}
    c_lo, c_hi = wilson(r.converged, r.shots)
    l_lo, l_hi = wilson(r.wrong, r.converged)
    values = (r.name, r.shots, r.converged,
              r.convergence, r.convergence - c_lo, c_hi - r.convergence,
              r.wrong, r.ler, r.ler - l_lo, l_hi - r.ler)  # fmt: skip
    return {
        f"{column}_{c}": f"{x:.6g}" if isinstance(x, float) else x
        for c, x in zip(CELLS, values, strict=True)
    }


def names(path: Path | None) -> set[str] | None:
    """The configuration names of a JSON list (`--configs`), None for all."""
    return None if path is None else {c["name"] for c in json.loads(path.read_text())}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--budgets", default="100,200,300")
    ap.add_argument("--configs", type=Path, help="rank only these (a JSON list)")
    ap.add_argument("--contenders", type=Path)
    ap.add_argument("--variants", help="only these, in this order (default: all)")
    ap.add_argument("--csv", type=Path, help="write the comparison table here")
    args = ap.parse_args(argv)

    graphs, knobs, cap = load(args.data, names(args.configs))
    if not graphs:
        raise SystemExit(f"no relay run with per-shot results in {args.data}")
    budgets = [int(b) for b in args.budgets.split(",")]
    if max(budgets) > cap:
        raise SystemExit(f"a budget above {cap}, the smallest cap of the runs")
    variants = (
        args.variants.split(",")
        if args.variants
        else [v for v in VARIANTS if v in {v for _, v in graphs}]
    )
    graphs = {k: g for k, g in graphs.items() if k[1] in variants}
    keep: dict[str, dict[str, Any]] = {}
    for (circuit, variant), g in sorted(graphs.items()):
        for budget in budgets:
            print(
                f"\n== {circuit}, {variant}, budget {budget}: {len(g)} configurations"
            )
            print(table(g, budget))
            for t in select(g, budget):
                for r in t.tied:
                    keep[r.name] = {"name": r.name, **knobs[r.name]}
    if args.contenders:
        args.contenders.write_text(json.dumps(list(keep.values()), indent=1) + "\n")
        print(f"\nwrote {len(keep)} configurations to {args.contenders}")
    if args.csv:
        lines = comparison(graphs, variants, budgets)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
        print(f"\nwrote {len(lines)} rows to {args.csv}")


if __name__ == "__main__":
    main()
