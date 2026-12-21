r"""
The relay-BP tuning grid and its launch script.

Every configuration (`deploy.build.RelaySettings`) is one combination of the
constants below (`configs()`, named by `config`). Each run decodes some
configurations on one circuit, every variant, on the same shots (one seed), so
`relay_tune.py` compares configurations shot by shot. The total iterations are
not tuned but read at `READS`; a converged shot is recorded at the end of its
leg, so every configuration must end a leg at every read (`check`).

    python scripts/bp-comparison/relay_grid.py --list
    python scripts/bp-comparison/relay_grid.py --name grid3 --seed 4000 \
        --shots 100000 --parts 6 > runs/launch_grid3.sh

`--configs file.json` (as `relay_tune.py --contenders` writes) launches those
configurations in place of the grid. The launch script runs
`launch_parallel.sh`: every run's plan, one typed `yes`, all runs at once.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shlex
import sys
from dataclasses import asdict, dataclass

# --- the grid: every combination is one configuration -----------------------
GAMMA0 = (0.0,)
FIRST = (20, 40, 80)
RANGES = {"tuned": (-0.15, 0.65), "ibm": (-0.24, 0.66)}
LEG = (10, 20)
QUORUM = (1, 3)

# --- what every run shares ---------------------------------------------------
ITERS = 300  # every configuration runs to 300 iterations
READS = (100, 200, 300)  # the budgets the plots and tables read
NOISE = 0.002  # Pauli rate = loss rate
CIRCUITS = ("memory", "onebit4")
VARIANTS = ("loss", "ladder", "lossless")
LAYERS = "colored"  # the 24-layer colored cut of the main analyses


@dataclass(frozen=True)
class Config:
    """One relay configuration, as `job.relay` takes it."""

    name: str
    gamma0: float
    gamma0_iters: int
    gamma_center: float
    gamma_width: float
    leg_max_iter: int
    quorum: int


def config(
    gamma0: float, first: int, lo: float, hi: float, leg: int, quorum: int
) -> Config:
    """
    One configuration, named `g{gamma0}_r{lo}to{hi}_T{first}L{leg}_S{quorum}`.

    The first leg runs `first` iterations at memory strength `gamma0`; each later
    leg runs `leg` iterations with strengths drawn per variable from U(lo, hi);
    a shot stops once `quorum` legs have converged.
    """
    name = f"g{gamma0:g}_r{lo:g}to{hi:g}_T{first}L{leg}_S{quorum}"
    center, width = round((lo + hi) / 2, 6), round(hi - lo, 6)
    return Config(name, gamma0, first, center, width, leg, quorum)


def ends_a_leg(c: Config, iteration: int) -> bool:
    """Whether a leg of `c` ends at `iteration`."""
    after_first = iteration - c.gamma0_iters
    return after_first >= 0 and after_first % c.leg_max_iter == 0


def check(c: Config) -> None:
    """Refuse a configuration that does not end a leg at every read."""
    missed = [r for r in (*READS, ITERS) if not ends_a_leg(c, r)]
    if missed:
        raise ValueError(f"{c.name}: no leg ends at {missed}")


def configs() -> list[Config]:
    """Every combination of the grid's constants."""
    out = [
        config(g0, first, lo, hi, leg, s)
        for g0, (lo, hi), first, leg, s in itertools.product(
            GAMMA0, RANGES.values(), FIRST, LEG, QUORUM
        )
    ]
    for c in out:
        check(c)
    return out


def command(
    part: list[Config], circuit: str, shots: int, seed: int, tag: str,
    out_dir: str, timeout_s: int, python: str,
) -> str:  # fmt: skip
    """One run's `deploy.main` command: `part`'s configurations on `circuit`."""
    relay = ",".join(
        "{" + ",".join(f"{k}:{v}" for k, v in asdict(c).items()) + "}" for c in part
    )
    args = [
        python, "-m", "deploy.main", "job=bp_comparison", "launcher=modal",
        "job.decoder=relay", f"job.iters={ITERS}", f"job.layers={LAYERS}",
        f"job.circuit={circuit}", f"job.dep={NOISE:g}", f"job.loss={NOISE:g}",
        f"job.shots={shots}", f"job.seed={seed}", "job.per_shot=true",
        f"job.variants=[{','.join(VARIANTS)}]", f"job.tag={tag}",
        f"job.relay=[{relay}]", f"job.out_dir={out_dir}",
        f"launcher.timeout_s={timeout_s}",
    ]  # fmt: skip
    return " ".join(shlex.quote(a) for a in args)


def launch_script(
    cs: list[Config], name: str, n_parts: int, shots: int, seed: int,
    out_dir: str, timeout_s: int, python: str = "python",
    modal_profile: str | None = None,
) -> str:  # fmt: skip
    """
    The launch script: per circuit, the configurations in `n_parts` runs.

    All runs start at once on one typed `yes` (`launch_parallel.sh`), logging
    to `runs/launch_logs/{name}/`.
    """
    size = -(-len(cs) // n_parts)  # configurations per run, rounded up
    parts = [cs[i : i + size] for i in range(0, len(cs), size)]
    lines = [
        "#!/bin/sh",
        f"# relay tuning {name} (`relay_grid.py`): {len(cs)} configurations x "
        f"{len(CIRCUITS)} circuits in {len(parts) * len(CIRCUITS)} runs, "
        f"{shots:,} shots each (seed {seed}), {timeout_s} s per container.",
        "# Prints every plan, asks ONE typed yes, starts them all at once; keep "
        "the terminal up (tmux) until they end.",
        'cd "$(git rev-parse --show-toplevel)" || exit 1',
        "export PYTHONPATH=src:QEC-Atom/src",
    ]
    if modal_profile:
        lines.append(f"export MODAL_PROFILE={shlex.quote(modal_profile)}")
    lines.append(
        f"exec scripts/bp-comparison/launch_parallel.sh runs/launch_logs/{name} <<'EOF'"
    )
    for circuit in CIRCUITS:
        for k, part in enumerate(parts, start=1):
            tag = f"{name}_p{k:02d}of{len(parts):02d}"
            lines.append(f"# {circuit} part {k}: {', '.join(c.name for c in part)}")
            lines.append(
                command(part, circuit, shots, seed, tag, out_dir, timeout_s, python)
            )
    lines.append("EOF")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the configurations")
    ap.add_argument("--configs", help="a JSON list of configurations, not the grid")
    ap.add_argument("--name", default="grid")
    ap.add_argument("--seed", type=int, help="basis X's seed; Z's is the next")
    ap.add_argument("--shots", type=int, default=40000, help="per run, both bases")
    ap.add_argument("--parts", type=int, default=1, help="runs per circuit")
    ap.add_argument("--out-dir", default="scripts/bp-comparison/data_relay")
    ap.add_argument("--timeout-s", type=int, default=3600)
    ap.add_argument("--python", default="python")
    ap.add_argument("--modal-profile")
    args = ap.parse_args(argv)

    if args.configs:
        with open(args.configs) as f:
            cs = [Config(**c) for c in json.load(f)]
        for c in cs:
            check(c)
    else:
        cs = configs()
    if args.list:
        print(f"{len(cs)} configurations")
        for c in cs:
            print(f"  {c.name}")
        return
    if args.seed is None:
        ap.error("--seed is required to write a launch script")
    sys.stdout.write(
        launch_script(
            cs,
            args.name,
            args.parts,
            args.shots,
            args.seed,
            args.out_dir,
            args.timeout_s,
            args.python,
            args.modal_profile,
        )  # fmt: skip
    )


if __name__ == "__main__":
    main()
