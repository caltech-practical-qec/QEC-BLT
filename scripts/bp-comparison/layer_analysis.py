r"""
Plain BP under five schedules: the status of the runs in `data_layers/` and the
launch script that tops them up.

    python scripts/bp-comparison/layer_analysis.py status
    python scripts/bp-comparison/layer_analysis.py plan --shots 200000 \
        [--python PATH] [--modal-profile NAME] > launch_layers.sh

`status` lists the shots and seeds of each (schedule, circuit, variant). `plan`
writes a launch script (`launch_parallel.sh`) that brings every curve to
`--shots`: a variant first decodes the seed pairs the other variants of its
schedule and circuit already have, so the curves of one panel share shots, then
new seed pairs; no seed pair is decoded twice for a variant. `plot_layers.py`
draws the result.

The schedules (`POINTS`), by layers per iteration:

    flooding          1 layer, at a lower noise point (at 0.2% it converges
                      almost nothing)
    24 time slices    24 slices of the detector order
    216 colored       216 classes of the coloring (`job.layers=colored216`)
    224 time slices   224 slices of the detector order
    serial            one check per layer

Every run has the correlation patches (which only ladder BP runs), 150
iterations read every 5.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = HERE / "data_layers"
CIRCUITS = ("onebit4", "memory")
VARIANTS = ("loss", "ladder", "lossless")
BASES = ("X", "Z")
ITERS = 150
#: container-seconds per shot and variant (both bases), for the launch script's
#: cost estimate
SECONDS = {
    "flooding": 1.5e-3,
    "24": 2.3e-3,
    "colored216": 2.5e-3,
    "224": 2.0e-3,
    "serial": 5.1e-3,
}
#: dollars per GPU container-hour, for the same estimate
DOLLARS_PER_HOUR = 4.6


@dataclass(frozen=True)
class Point:
    """One schedule of the analysis: its name, `job.layers` and noise point."""

    name: str
    layers: str
    noise: float


POINTS = (
    Point("flooding", "flooding", 0.00125),
    Point("24 time slices", "24", 0.002),
    Point("216 colored", "colored216", 0.002),
    Point("224 time slices", "224", 0.002),
    Point("serial", "serial", 0.002),
)


@dataclass
class Curve:
    """
    One variant's latched counts at one (schedule, circuit), summed over its
    runs: `shots` decoded, and at each of `iterations` the accepted and the
    wrong-accepted shots; `pairs` the seed pairs (basis X's seed) and the shots
    each held.
    """

    iterations: list[int]
    shots: int = 0
    accepted: list[int] | None = None
    wrong: list[int] | None = None
    pairs: dict[int, int] | None = None


def _add(a: list[int] | None, b: list[int]) -> list[int]:
    return list(b) if a is None else [x + y for x, y in zip(a, b, strict=True)]


def point_of(run: dict[str, Any]) -> Point | None:
    """The analysis point a run belongs to, None for a run of none."""
    layers = str(run["decoders"]["bp"]["layers"])
    noise = float(run["noise"]["dep"])
    for p in POINTS:
        if p.layers == layers and math.isclose(p.noise, noise):
            return p
    return None


def load(data_dir: Path = DATA_DIR) -> dict[tuple[str, str, str], Curve]:
    """
    Every run in `data_dir`, as curves keyed by (point name, circuit, variant).

    Raises:
        ValueError: On a run of no analysis point, one without the correlation
            patches, one of other iterations, or a (variant, basis, seed) two
            runs both decoded.

    """
    curves: dict[tuple[str, str, str], Curve] = {}
    seen: set[tuple[str, str, str, str, int]] = set()
    for path in sorted(data_dir.glob("*_150iters_bp*shots.json")):
        run = json.loads(path.read_text())
        p = point_of(run)
        if p is None:
            raise ValueError(f"{path.name}: no point of the layer analysis")
        if not run["decoders"].get("loss_model", {}).get("correlation_patches"):
            raise ValueError(f"{path.name}: without the correlation patches")
        its = list(run["bp"]["iterations"])
        if its[-1] != ITERS:
            raise ValueError(f"{path.name}: {its[-1]} iterations, not {ITERS}")
        for v in VARIANTS:
            if v not in run["bp"]:
                continue
            c = curves.setdefault((p.name, run["circuit"], v), Curve(its, pairs={}))
            if c.iterations != its:
                raise ValueError(f"{path.name}: other checkpoints than another run")
            for b in BASES:
                key = (p.name, run["circuit"], v, b, int(run["seeds"][b]))
                if key in seen:
                    raise ValueError(f"{path.name}: {key} is already in another run")
                seen.add(key)
                latched = run["bp"][v][b]["latched"]
                c.shots += int(run["shots"][b])
                c.accepted = _add(
                    c.accepted,
                    [x + y for x, y in zip(latched["correct"], latched["wrong"])],
                )
                c.wrong = _add(c.wrong, latched["wrong"])
            pair = int(run["seeds"]["X"])
            assert c.pairs is not None
            c.pairs[pair] = c.pairs.get(pair, 0) + sum(run["shots"].values())
    return curves


def plan_point(
    have: dict[str, dict[int, int]], target: int
) -> list[tuple[tuple[str, ...], int, int]]:
    """
    The runs that bring each variant of one (schedule, circuit) to `target` shots.

    `have` is per variant its seed pairs and their shots. Every variant short of
    `target` first decodes the seed pairs another variant has and it does not
    (as many shots as there, at most its deficit), then a new seed pair (the
    smallest even seed no variant has), as many shots as it still lacks.

    Returns:
        `(variants, seed, shots)` per run, the variants of one run decoding
        the same shots.

    """
    have = {v: dict(have.get(v, {})) for v in VARIANTS}
    total = {v: sum(have[v].values()) for v in VARIANTS}
    runs: list[tuple[tuple[str, ...], int, int]] = []

    def add(group: dict[int, list[str]], seed: int) -> None:
        for shots in sorted(group, reverse=True):
            vs = tuple(v for v in VARIANTS if v in group[shots])
            runs.append((vs, seed, shots))
            for v in vs:
                have[v][seed] = shots
                total[v] += shots

    pairs = sorted({s for v in VARIANTS for s in have[v]})
    for seed in pairs:
        held = max(have[v].get(seed, 0) for v in VARIANTS)
        group: dict[int, list[str]] = defaultdict(list)
        for v in VARIANTS:
            if seed not in have[v] and total[v] < target:
                group[_even(min(held, target - total[v]))].append(v)
        add(group, seed)
    short = {v: target - total[v] for v in VARIANTS if total[v] < target}
    if short:
        seed = 0
        while any(seed in have[v] for v in VARIANTS):
            seed += 2
        group = defaultdict(list)
        for v, lack in short.items():
            group[_even(lack)].append(v)
        add(group, seed)
    return runs


def _even(n: int) -> int:
    """Shots split half per basis: round up to even."""
    return n + (n % 2)


def plan(
    curves: dict[tuple[str, str, str], Curve], target: int
) -> list[tuple[Point, str, tuple[str, ...], int, int]]:
    """Every run that brings every curve of the analysis to `target` shots."""
    out = []
    for p in POINTS:
        for circuit in CIRCUITS:
            have = {
                v: dict(curves[(p.name, circuit, v)].pairs or {})
                for v in VARIANTS
                if (p.name, circuit, v) in curves
            }
            for vs, seed, shots in plan_point(have, target):
                out.append((p, circuit, vs, seed, shots))
    return out


def command(
    p: Point, circuit: str, variants: tuple[str, ...], seed: int, shots: int,
    python: str,
) -> str:  # fmt: skip
    """
    One run's `deploy.main` command, on Modal, writing into `data_layers/`.

    Tagged with its seed: a file name holds no seed, so a top-up of as many shots
    on another seed would otherwise take an earlier run's file name.
    """
    noise = f"{p.noise:g}"
    args = [
        python, "-m", "deploy.main", "job=bp_comparison", "launcher=modal",
        f"job.layers={p.layers}", f"job.variants=[{','.join(variants)}]",
        "job.correlation_patches=true", f"job.circuit={circuit}",
        f"job.dep={noise}", f"job.loss={noise}", f"job.shots={shots}",
        f"job.seed={seed}", f"job.tag=seed{seed}",
        f"job.out_dir={DATA_DIR.relative_to(REPO)}",
        "launcher.timeout_s=10800",
    ]  # fmt: skip
    return " ".join(shlex.quote(a) for a in args)


def launch_script(
    runs: list[tuple[Point, str, tuple[str, ...], int, int]],
    target: int,
    *,
    python: str = "python",
    modal_profile: str | None = None,
) -> str:
    """The launch script of `runs`: every plan, one typed yes, all at once."""
    seconds = sum(SECONDS[p.layers] * shots * len(vs) for p, _, vs, _, shots in runs)
    hours = seconds / 3600
    lines = [
        "#!/bin/sh",
        f"# plain-BP layer analysis to {target:,} shots per curve: {len(runs)} runs, "
        f"2 H100 containers each, capped at 3 h; estimated {hours:.1f} "
        f"container-hours, about ${hours * DOLLARS_PER_HOUR:.0f}",
        "# (`layer_analysis.py plan`). Prints every plan, asks ONE typed yes, starts "
        "them at once; keep the terminal up until all end.",
        f"cd {shlex.quote(str(REPO))} || exit 1",
        "export PYTHONPATH=src:QEC-Atom/src",
    ]
    if modal_profile:
        lines.append(f"export MODAL_PROFILE={shlex.quote(modal_profile)}")
    lines.append(
        "exec scripts/bp-comparison/launch_parallel.sh "
        f"runs/launch_logs/layers_{target} <<'EOF'"
    )
    for p, circuit, vs, seed, shots in runs:
        lines.append(f"# {p.name}, {circuit}: {','.join(vs)}, seed {seed}, {shots:,}")
        lines.append(command(p, circuit, vs, seed, shots, python))
    lines.append("EOF")
    return "\n".join(lines) + "\n"


def status(curves: dict[tuple[str, str, str], Curve]) -> str:
    """The shots of every curve of the analysis and their seed pairs."""
    lines = []
    for p in POINTS:
        for circuit in CIRCUITS:
            for v in VARIANTS:
                c = curves.get((p.name, circuit, v))
                held = (
                    ", ".join(f"seed {s}: {n:,}" for s, n in sorted(c.pairs.items()))
                    if c and c.pairs
                    else "none"
                )
                shots = c.shots if c else 0
                lines.append(
                    f"  {p.name:16s} {p.noise:<8g} {circuit:8s} {v:9s} "
                    f"{shots:>9,}  ({held})"
                )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    pl = sub.add_parser("plan")
    pl.add_argument("--shots", type=int, required=True, help="shots per curve")
    pl.add_argument("--python", default="python")
    pl.add_argument("--modal-profile")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)
    curves = load(args.data)
    if args.cmd == "status":
        print(status(curves))
        return
    runs = plan(curves, args.shots)
    if not runs:
        print(f"every curve has {args.shots:,} shots already", file=sys.stderr)
        return
    sys.stdout.write(
        launch_script(
            runs, args.shots, python=args.python, modal_profile=args.modal_profile
        )
    )


if __name__ == "__main__":
    main()
