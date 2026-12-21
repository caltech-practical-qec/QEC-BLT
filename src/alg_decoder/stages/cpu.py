"""
The CPU stage kinds: the five strategies of `cpu/strategies.py` as stages
(`CPU_KINDS`), and their knobs.

The cascade's CPU stages share one `cpu.engine.CpuEngine` per context and loss
policy, and `cpu.stage.CpuStage` runs each. A stage's knobs are its strategy's
fields plus the ladder's settings (`LADDER_KNOBS`). The decoder's blend fixes
the loss policy (the mask at blend 0, else the ladder), so the ladder's
settings are set exactly when the blend is above 0. Likewise
`cpu_quorum_relay`'s mem relay settings (`MEM_KNOBS`) are set exactly when
`relay_kind` is "mem".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from alg_decoder.cpu.engine import LossPolicy
from alg_decoder.cpu.strategies import (
    MemRelay,
    P0Sweep,
    P1PriorRelay,
    P2QuorumRelay,
    P3SingleSweep,
    P4RelayTable,
)
from alg_decoder.stages.kind import Place, StageKind, StageSpec

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

#: A CPU strategy: the runner a CPU stage's knobs configure.
CpuStrategy = P0Sweep | P1PriorRelay | P2QuorumRelay | P3SingleSweep | P4RelayTable

#: The strategies in the stack's order, and their stage kinds.
CPU_KINDS: dict[type[CpuStrategy], str] = {
    P0Sweep: "cpu_sweep",
    P1PriorRelay: "cpu_prior_relay",
    P2QuorumRelay: "cpu_quorum_relay",
    P3SingleSweep: "cpu_single_sweep",
    P4RelayTable: "cpu_relay_table",
}
#: The ladder's settings, in every CPU kind's knobs (`LossPolicy`).
LADDER_KNOBS = ("ladder_every", "loss_damping")
#: The mem relay's settings in `QuorumRelayKnobs` (`MemRelay`).
MEM_KNOBS = ("gamma0", "gamma0_iters", "gamma_center", "gamma_width")


# The knobs in a config.


@dataclass(frozen=True)
class SweepKnobs:
    """
    A `cpu_sweep` stage (P0Sweep): single BP legs over variants.

    Attributes:
        variants: (label, prior scale, noise std, seed offset) per leg.
        iters: BP iterations per leg.
        alpha_max: the min-sum normalization's limit.
        tau: the normalization schedule's time constant.
        consensus: legs that must agree on the observables (1:
            first-converged-wins).
        ladder_every: the ladder sweep runs every this many iterations; None
            at blend 0.
        loss_damping: the ladder sweep's damping; None at blend 0.

    """

    variants: tuple[tuple[str, float, float, int], ...]
    iters: int
    alpha_max: float
    tau: float
    consensus: int
    ladder_every: int | None
    loss_damping: float | None


@dataclass(frozen=True)
class PriorRelayKnobs:
    """
    A `cpu_prior_relay` stage (P1PriorRelay): relay legs per prior scale.

    Attributes:
        priors: the prior scales, one group of relay legs per scale.
        runs: relay legs per prior scale.
        iters: BP iterations per leg.
        alpha_max: the min-sum normalization's limit.
        tau: the normalization schedule's time constant.
        consensus: legs that must agree on the observables (1:
            first-converged-wins).
        ladder_every: the ladder sweep runs every this many iterations; None
            at blend 0.
        loss_damping: the ladder sweep's damping; None at blend 0.

    """

    priors: tuple[float, ...]
    runs: int
    iters: int
    alpha_max: float
    tau: float
    consensus: int
    ladder_every: int | None
    loss_damping: float | None


@dataclass(frozen=True)
class QuorumRelayKnobs:
    """
    A `cpu_quorum_relay` stage (P2QuorumRelay): a relay ensemble with
    coset-quorum acceptance.

    Attributes:
        variants: (prior scale, noise std) per variant.
        runs, iters: relay legs per variant, BP iterations per leg.
        alpha_max, tau: the min-sum normalization's limit and time constant.
        quorum: the votes a logical coset needs, from converged legs of any variant.
        stop_nconv: the cap on converged legs per variant.
        relay_kind: "remix" or "mem" (the C-level mem relay, `strategies.MemRelay`).
        ladder_every, loss_damping: the ladder's period and damping; None at blend 0.
        gamma0, gamma0_iters: the mem relay's leg 0 gamma and its iterations;
            None unless `relay_kind` is "mem", as the next two.
        gamma_center, gamma_width: legs 1 on draw each variable's gamma from
            `gamma_center +- gamma_width / 2`.
        mem_ladder: merge the ladder into the mem relay; needs `relay_kind`
            "mem" and the ladder.

    """

    variants: tuple[tuple[float, float], ...]
    runs: int
    iters: int
    alpha_max: float
    tau: float
    quorum: int
    stop_nconv: int
    relay_kind: str
    ladder_every: int | None
    loss_damping: float | None
    gamma0: float | None
    gamma0_iters: int | None
    gamma_center: float | None
    gamma_width: float | None
    mem_ladder: bool


@dataclass(frozen=True)
class SingleSweepKnobs:
    """
    A `cpu_single_sweep` stage (P3SingleSweep): hand-tuned single legs.

    Attributes:
        variants: (label, prior scale, iterations, noise std, alpha_max) per
            leg.
        n_seeds: seeds per noisy variant (noise std above 0).
        tau: the normalization schedule's time constant.
        consensus: legs that must agree on the observables (1:
            first-converged-wins).
        ladder_every: the ladder sweep runs every this many iterations; None
            at blend 0.
        loss_damping: the ladder sweep's damping; None at blend 0.

    """

    variants: tuple[tuple[str, float, int, float, float], ...]
    n_seeds: int
    tau: float
    consensus: int
    ladder_every: int | None
    loss_damping: float | None


@dataclass(frozen=True)
class RelayTableKnobs:
    """
    A `cpu_relay_table` stage (P4RelayTable): a table of relay variants.

    Attributes:
        variants: (label, prior scale, noise std, runs, iterations, alpha_max)
            per variant.
        tau: the normalization schedule's time constant.
        quorum: the votes a logical coset needs to be accepted, pooled across
            the variants.
        quorum_distinct: the quorum counted in distinct variants.
        stop_nconv: the cap on converged legs per variant.
        ladder_every: the ladder sweep runs every this many iterations; None
            at blend 0.
        loss_damping: the ladder sweep's damping; None at blend 0.

    """

    variants: tuple[tuple[str, float, float, int, int, float], ...]
    tau: float
    quorum: int
    quorum_distinct: bool
    stop_nconv: int
    ladder_every: int | None
    loss_damping: float | None


@dataclass(frozen=True)
class CpuExecution:
    """
    A CPU stage's execution settings.

    Attributes:
        threads: worker threads.

    """

    threads: int


#: A CPU kind's knobs in a config.
CpuKnobs = (
    SweepKnobs | PriorRelayKnobs | QuorumRelayKnobs | SingleSweepKnobs | RelayTableKnobs
)
#: each strategy's knobs in a config
KNOB_TYPES: dict[type[CpuStrategy], type[CpuKnobs]] = {
    P0Sweep: SweepKnobs,
    P1PriorRelay: PriorRelayKnobs,
    P2QuorumRelay: QuorumRelayKnobs,
    P3SingleSweep: SingleSweepKnobs,
    P4RelayTable: RelayTableKnobs,
}
_STRATEGY_OF = {v: k for k, v in KNOB_TYPES.items()}
#: each strategy's own fields, read from its knobs of the same names
_FIELDS: dict[type[CpuStrategy], tuple[str, ...]] = {
    P0Sweep: ("variants", "iters", "alpha_max", "tau", "consensus"),
    P1PriorRelay: ("priors", "runs", "iters", "alpha_max", "tau", "consensus"),
    P2QuorumRelay: (
        "variants",
        "runs",
        "iters",
        "alpha_max",
        "tau",
        "quorum",
        "stop_nconv",
        "relay_kind",
    ),
    P3SingleSweep: ("variants", "n_seeds", "tau", "consensus"),
    P4RelayTable: ("variants", "tau", "quorum", "quorum_distinct", "stop_nconv"),
}


def strategy(knobs: CpuKnobs) -> CpuStrategy:
    """Build the strategy (`cpu.strategies`) a CPU stage's knobs configure."""
    cls = _STRATEGY_OF[type(knobs)]
    kw = {f: getattr(knobs, f) for f in _FIELDS[cls]}
    if cls is P2QuorumRelay:
        # `_check` guarantees the mem settings are set under relay_kind "mem"
        q = cast("QuorumRelayKnobs", knobs)
        kw["mem"] = (
            MemRelay(
                gamma0=cast("float", q.gamma0),
                gamma0_iters=cast("int", q.gamma0_iters),
                gamma_center=cast("float", q.gamma_center),
                gamma_width=cast("float", q.gamma_width),
                ladder=q.mem_ladder,
            )
            if q.relay_kind == "mem"
            else None
        )
    if cls is P4RelayTable:
        kw["variants"] = list(kw["variants"])
    return cls(**kw)


def _legs(knobs: CpuKnobs) -> int:
    """The most legs the stage's votes can come from, over all its variants."""
    if isinstance(knobs, QuorumRelayKnobs):
        # the mem relay runs a warm-up leg before its `runs` randomized ones
        per = knobs.runs + (knobs.relay_kind == "mem")
        return len(knobs.variants) * per
    if isinstance(knobs, RelayTableKnobs):
        return sum(v[3] for v in knobs.variants)
    return 0


def _check_counts(knobs: CpuKnobs) -> None:
    """
    Refuse counts that would make the stage run and silently accept nothing.

    That is: no variants, a zero iteration or leg count, a quorum or consensus
    below 1, or a quorum above the stage's legs. Also refuses a `stop_nconv`
    below the quorum, which the runner would raise to the quorum.
    """
    table = knobs.priors if isinstance(knobs, PriorRelayKnobs) else knobs.variants
    if not table:
        raise ValueError("the stage has no variants (or priors): drop the stage")
    counts = {
        k: getattr(knobs, k) for k in ("iters", "runs", "n_seeds") if hasattr(knobs, k)
    }
    if isinstance(knobs, SingleSweepKnobs):
        counts["variant iters"] = min(v[2] for v in knobs.variants)
    if isinstance(knobs, RelayTableKnobs):
        counts["variant runs"] = min(v[3] for v in knobs.variants)
        counts["variant iters"] = min(v[4] for v in knobs.variants)
    low = [k for k, v in counts.items() if v < 1]
    if low:
        raise ValueError(f"{low} must be >= 1")
    for name in ("quorum", "consensus"):
        if getattr(knobs, name, 1) < 1:
            raise ValueError(f"{name} {getattr(knobs, name)} must be >= 1")
    legs = _legs(knobs)
    quorum = getattr(knobs, "quorum", 1)
    if legs and quorum > legs and not getattr(knobs, "quorum_distinct", False):
        raise ValueError(
            f"quorum {quorum} is more than the stage's {legs} legs: it could "
            "never accept"
        )
    stop = getattr(knobs, "stop_nconv", None)
    if stop is not None and stop < quorum:
        raise ValueError(
            f"stop_nconv {stop} is below quorum {quorum}: a variant would stop "
            f"before a quorum can form, so the runner caps at the quorum; set "
            f"stop_nconv to at least {quorum}"
        )


def loss_policy(knobs: CpuKnobs, blend_alpha: float) -> LossPolicy:
    """
    Read the loss policy a CPU stage decodes with.

    Returns:
        The mask at blend 0, else the ladder at that blend with the knobs'
        ladder settings (`cpu.engine.LossPolicy.of`).

    """
    return LossPolicy.of(blend_alpha, knobs.ladder_every, knobs.loss_damping)


def _check(knobs: CpuKnobs, execution: CpuExecution, blend_alpha: float) -> None:
    """
    Check a CPU stage's knobs: a knob nothing reads must be None, one that is
    read must be set, so a run never records a setting it did not use.
    """
    on = blend_alpha > 0
    wrong = [k for k in LADDER_KNOBS if (getattr(knobs, k) is None) == on]
    if wrong:
        raise ValueError(
            f"{wrong} are the ladder's settings: set exactly when the decoder's "
            f"blend_alpha > 0 (here {blend_alpha:g}), else None"
        )
    if isinstance(knobs, QuorumRelayKnobs):
        mem = knobs.relay_kind == "mem"
        wrong = [k for k in MEM_KNOBS if (getattr(knobs, k) is None) == mem]
        if wrong:
            raise ValueError(
                f"{wrong} are the mem relay's settings: set exactly when "
                f"relay_kind is 'mem' (here {knobs.relay_kind!r}), else None"
            )
        if knobs.mem_ladder and not (mem and on):
            raise ValueError(
                "mem_ladder merges the ladder into the mem relay: it needs "
                "relay_kind 'mem' and the ladder (a decoder blend_alpha > 0)"
            )
    if execution.threads < 1:
        raise ValueError(f"threads {execution.threads} must be >= 1")
    strategy(knobs)  # the runner's own checks
    _check_counts(knobs)
    loss_policy(knobs, blend_alpha)


def _build(
    ctx: FactorGraph | DemContext,
    stage: StageSpec,
    execution: CpuExecution,
    blend_alpha: float,
    place: Place,
) -> CpuStage:
    from alg_decoder.cpu.stage import CpuStage

    block = strategy(stage.knobs)
    policy = loss_policy(stage.knobs, blend_alpha)
    # one engine per context and loss policy, shared by the cascade's CPU
    # stages; it admits the first block at construction, each later one here
    key = ("cpu_engine", id(ctx), policy)
    if key not in place.shared:
        place.shared[key] = _engine(ctx, policy, block)
    else:
        place.shared[key].admit(block)
    return CpuStage(
        place.shared[key],
        block,
        stage.name,
        stage.label,
        threads=execution.threads,
        last_cpu=place.last_cpu,
        terminal=place.terminal,
    )


def _engine(
    ctx: FactorGraph | DemContext, policy: LossPolicy, block: CpuStrategy
) -> CpuEngine:
    """
    Build the CPU engine on `ctx` under `policy`; the context is passed under
    either policy.
    """
    from alg_decoder.cpu.engine import CpuEngine

    return CpuEngine(
        ctx.H_csr,
        policy=policy,
        stack=[block],
        L=ctx.L_csr,
        ladder_ctx=ctx,
    )


def _runs_ladder(knobs: CpuKnobs, blend_alpha: float) -> bool:
    on = blend_alpha > 0
    if isinstance(knobs, QuorumRelayKnobs):  # its mem relay masks unless told
        on = on and (knobs.relay_kind == "remix" or knobs.mem_ladder)
    return on


KINDS = tuple(
    StageKind(
        name=kind,
        device="cpu",
        knob_type=KNOB_TYPES[cls],
        execution_type=CpuExecution,
        build=_build,
        check=_check,
        runs_ladder=_runs_ladder,
    )
    for cls, kind in CPU_KINDS.items()
)


__all__ = [
    "CPU_KINDS",
    "CpuExecution",
    "KINDS",
    "KNOB_TYPES",
    "LADDER_KNOBS",
    "MEM_KNOBS",
    "PriorRelayKnobs",
    "QuorumRelayKnobs",
    "RelayTableKnobs",
    "SingleSweepKnobs",
    "SweepKnobs",
    "loss_policy",
    "strategy",
]
