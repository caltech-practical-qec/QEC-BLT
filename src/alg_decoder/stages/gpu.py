"""
The GPU stage kinds: their knobs, their checks, and the builds that wrap a
decoder in its stage wrappers (`gpu/stage.py`).

- `gpu_bp`: BP (`gpu.bp.GpuBP`).
- `gpu_bp_split`: a `gpu_bp` run on each check type's detectors alone
  (`gpu/split.py`); a shot is accepted where both sides converge and the
  combined correction reproduces every detector.
- `gpu_relay`: Relay-BP (`gpu.relay.GpuRelayBP`).
- `gpu_relay_agree`, `gpu_relay_largest`: `consensus` passes read by a vote
  (`Consensus`).
- `*_quant`: the vote kinds with fixed-point relay messages; `*_fixed`: also
  the loss sweep and memory strengths in fixed point (`gpu/kernels/quant.py`).

Each variant is a kind of its own rather than a knob, since a config states
every knob of its kind. `blend_alpha` (0: static loss prior, 1: pure ladder) is
the decoder's, not a knob, since the batch masking uses the same value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from alg_decoder.gpu.kernels.common import COLORED
from alg_decoder.gpu.stage import (
    Consensus,
    CostVeto,
    GpuStage,
    LatchStops,
    PauliJitter,
    ScaledPrior,
    SoftMerge,
)
from alg_decoder.stages.kind import Place, StageKind, StageSpec

if TYPE_CHECKING:
    from typing import TypeAlias

    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.quant import MessageQuant, SweepQuant
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.gpu.stage import LatchedTier
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.loss.soft_merge import SoftTables

    #: A GPU stage's decoder: a raw decoder, or a stage wrapper around one.
    _Tier: TypeAlias = (
        GpuBP
        | GpuRelayBP
        | Consensus
        | LatchStops
        | CostVeto
        | PauliJitter
        | SoftMerge
        | ScaledPrior
    )

#: On a card with at least this much memory a full-shot decoder runs every
#: unstopped BP stage at `T1_WIDE_SCALE` times its chunk width
#: (`t1_chunk_scale`). Execution only: a BP stage at the tuned widths is
#: launch-bound, so a wider chunk costs little more per launch. A windowed
#: decoder keeps 1, since every window kind builds its own BP stages.
T1_WIDE_MEMORY = 40 * 2**30
T1_WIDE_SCALE = 4


def t1_chunk_scale(total_memory: int | None = None) -> int:
    """
    Choose the multiple of its tuned chunk width a full-shot BP stage runs at.

    A call no wider than the tuned width still runs at that width, so a small
    call's cost does not change with the scale.

    Args:
        total_memory: the card's memory in bytes; None: this process's card.

    Returns:
        `QEC_T1_CHUNK_SCALE` if set, else `T1_WIDE_SCALE` from
        `T1_WIDE_MEMORY` up, else 1.

    Raises:
        ValueError: If `QEC_T1_CHUNK_SCALE` is set below 1.

    """
    env = os.environ.get("QEC_T1_CHUNK_SCALE")
    if env:
        scale = int(env)
        if scale < 1:
            raise ValueError(f"QEC_T1_CHUNK_SCALE must be >= 1; got {env!r}")
        return scale
    if total_memory is None:
        import cupy as cp

        total_memory = cp.cuda.Device().mem_info[1]
    return T1_WIDE_SCALE if total_memory >= T1_WIDE_MEMORY else 1


@dataclass(frozen=True)
class BpKnobs:
    """
    A `gpu_bp` stage's knobs.

    Attributes:
        iters: BP iterations.
        k: layer count (k contiguous row blocks of checks), clamped to the checks.
        algorithm, hybrid_sp_iters: the BP update rule; "hybrid" runs
            sum-product for `hybrid_sp_iters` iterations, then min-sum.
        alpha_max, alpha_tau: the min-sum normalization's limit and time constant.
        offset: the min-sum offset.
        latch_every: 0: off; k: a lane keeps its first satisfying iterate,
            checked every k iterations.
        check_order: 0: the identity; -1: reversed; a seed > 0: a fixed permutation.
        remove_frozen: pin a frozen mechanism at 1e20 rather than 20, which in
            min-sum deletes it from the graph.
        cost_veto: None: off; c: reject a converged shot whose correction
            costs more than c (sum |channel LLR| over its mechanisms).
        pauli_jitter, jitter_seed: 0 and None: off; s and a seed: every live
            Pauli LLR scaled by a fixed `max(1 + s z, 0.05)`, z per mechanism.
        soft_merge: None: off; "gauge": per shot, each Pauli with a live plain
            twin is frozen and the twin carries the mechanism; "full": also
            common and member twins (`loss/soft_merge.py`). The merge freezes
            before `pauli_jitter` moves the Paulis left live.
        ladder_every: the ladder sweep runs every this many iterations.
        prior_scale: the stage's live LLRs scaled by this, in (0, 2]; 1: off.

    """

    iters: int
    k: int
    algorithm: str
    hybrid_sp_iters: int
    alpha_max: float
    alpha_tau: float
    offset: float
    latch_every: int
    check_order: int
    remove_frozen: bool
    cost_veto: float | None
    pauli_jitter: float
    jitter_seed: int | None
    soft_merge: str | None
    ladder_every: int
    prior_scale: float


@dataclass(frozen=True)
class BpExecution:
    """
    A `gpu_bp` stage's execution settings; none changes a decode.

    Attributes:
        chunk_size: lanes per call.
        chunk_scale: the stage runs at `chunk_size x chunk_scale` lanes (a
            full-shot decoder sets it from the card, `t1_chunk_scale`).
        stops: None, or increasing iteration counts below `iters` at which a
            latched BP stops to drop its latched lanes, decoding exactly as the
            full run (`LatchStops`).
        stop_piece: the run width after the first stop (with `stops` only).
        graph_segment: 0: off; S: replay one captured S-iteration graph
            segment where the iterations repeat.
        exit_every: 0: off; E, a multiple of `latch_every`: stop once every lane
            of the call has latched, checked every E iterations.

    """

    chunk_size: int
    chunk_scale: int
    stops: tuple[int, ...] | None
    stop_piece: int | None
    graph_segment: int
    exit_every: int


@dataclass(frozen=True)
class RelayKnobs:
    """
    A `gpu_relay` stage's knobs.

    Attributes:
        k: layer count, as `gpu_bp`'s.
        num_sets: the disordered legs after leg 0 (`num_sets + 1` legs in all).
        quorum: accept once this many converged legs agree on the observables.
        gamma_center, gamma_width: each leg after leg 0 draws one memory
            strength gamma per mechanism from `gamma_center +- gamma_width / 2`.
        leg_max_iter: iterations per leg.
        gamma0, gamma0_iters: the first leg's gamma and iterations.
        alpha, alpha_const: the min-sum normalization, constant when `alpha_const`.
        check_order: as `gpu_bp`'s, or -2 - s: the layers are the classes of
            a balanced coloring of seed s (`common.colored_check_order`).
        reshuffle: 0: off; a seed: every captured iteration draws a new cut of
            the checks into layers, or, under a colored `check_order`, a new
            order of its layers.
        seed: the seed of the legs' gamma disorder.
        consensus: the number of passes: on a `gpu_relay` 1 is off and k > 1
            runs k passes that must each accept and agree; on the vote kinds,
            the passes `agree` reads.
        pass_check_perm: each later consensus pass runs its own fixed check
            order (another coloring under a colored `check_order`).
        pass_gamma_center: a later consensus pass's gamma center; None: the stage's.
        latch_every, remove_frozen, soft_merge, ladder_every, prior_scale: as
            `gpu_bp`'s.

    """

    k: int
    num_sets: int
    quorum: int
    gamma_center: float
    gamma_width: float
    leg_max_iter: int
    gamma0: float
    gamma0_iters: int
    alpha: float
    alpha_const: bool
    latch_every: int
    remove_frozen: bool
    check_order: int
    reshuffle: int
    seed: int
    consensus: int
    pass_check_perm: bool
    pass_gamma_center: float | None
    soft_merge: str | None
    ladder_every: int
    prior_scale: float


@dataclass(frozen=True)
class RelayAgreeKnobs(RelayKnobs):
    """
    A `gpu_relay_agree` or `gpu_relay_largest` stage's knobs.

    Attributes:
        agree: a shot is accepted once this many of the stage's `consensus`
            passes have accepted it with the same observables (1: the first
            pass that accepts it); `gpu_relay_largest` also needs that group
            to be larger than every other.

    """

    agree: int


@dataclass(frozen=True)
class RelayAgreeQuantKnobs(RelayAgreeKnobs):
    """
    A `*_quant` stage's knobs: the vote kinds' and the fixed-point format of
    the relay messages (`gpu.kernels.quant.MessageQuant`).

    Attributes:
        message_bits: the message word's width, sign included: a stored
            check-to-variable message and the value a check reads.
        message_step: one level of the message word, in LLR.
        posterior_bits: the posterior word's width, sign and fraction
            included: a posterior, an iteration's bias, a live prior.
        posterior_fraction_bits: the binary places the posterior word has
            below a message level (0: one grid for both words).

    """

    message_bits: int
    message_step: float
    posterior_bits: int
    posterior_fraction_bits: int


@dataclass(frozen=True)
class RelayFixedKnobs(RelayAgreeQuantKnobs):
    """
    A `*_fixed` stage's knobs: a quant kind's, and the loss sweep and memory
    strengths in fixed point.

    Attributes:
        sweep_bits: the loss sweep's word, sign included
            (`gpu.kernels.quant.SweepQuant`).
        sweep_step: one level of the sweep's word, in log units.
        sweep_table: entries of max*'s correction table; 0 plain max-log, -1
            every entry that does not round to 0.
        strength_step: the memory strengths' grid; 0 leaves them in float.

    """

    sweep_bits: int
    sweep_step: float
    sweep_table: int
    strength_step: float


@dataclass(frozen=True)
class RelayExecution:
    """
    A relay stage's execution settings; neither changes a decode.

    Attributes:
        batch_size: shots per relay chunk (`gpu/relay_chunks.py`), the width
            of the relay's CUDA-graph bundles.
        chunk_size: shots per call of the decoder (`GpuStage.chunk_size`).

    """

    batch_size: int
    chunk_size: int


#: the most shots one call hands a stopped `gpu_bp` (`LatchStops` chunks within it)
STOPS_CALL = 1 << 16
#: the kinds that compare every pass's answer, and their `Consensus` rule
GROUP_KINDS = {"gpu_relay_largest": "largest"}
#: the kinds that run their relays with fixed-point messages, and the float
#: kind each reads its passes as
QUANT_KINDS = {
    "gpu_relay_agree_quant": "gpu_relay_agree",
    "gpu_relay_largest_quant": "gpu_relay_largest",
}
#: the kinds that run the whole BP decoder in fixed point (messages, loss sweep,
#: memory strengths), and the float kind each reads its passes as
FIXED_KINDS = {
    "gpu_relay_agree_fixed": "gpu_relay_agree",
    "gpu_relay_largest_fixed": "gpu_relay_largest",
}
#: the merge's levels (`soft_merge`)
SOFT_MERGE_LEVELS = (None, "gauge", "full")
#: the BP update rules `GpuBP` takes
BP_ALGORITHMS = ("min_sum", "sum_product", "hybrid")


def _check_shared(knobs: BpKnobs | RelayKnobs, blend_alpha: float) -> None:
    """
    Check the knobs BP and relay kinds share: `soft_merge` and what it
    excludes, `prior_scale`, `k`, `latch_every` and `ladder_every`.
    """
    if knobs.soft_merge not in SOFT_MERGE_LEVELS:
        raise ValueError(f"soft_merge {knobs.soft_merge!r}: one of {SOFT_MERGE_LEVELS}")
    if knobs.soft_merge is not None and float(blend_alpha) != 1.0:
        # a blended mechanism is not the variable the merge merges
        raise ValueError(f"soft_merge needs blend_alpha 1, not {blend_alpha}")
    if knobs.soft_merge == "full" and getattr(knobs, "cost_veto", None) is not None:
        # the veto would price a merged Pauli's twin at the twin's own prior,
        # leaving out the Pauli's
        raise ValueError("soft_merge 'full' with cost_veto is not supported")
    if not 0.0 < knobs.prior_scale <= 2.0:
        raise ValueError(f"prior_scale {knobs.prior_scale} outside (0, 2]")
    if knobs.k < 1:
        raise ValueError(f"k {knobs.k} must be >= 1")
    if knobs.latch_every < 0:
        raise ValueError(f"latch_every {knobs.latch_every} must be >= 0")
    if knobs.ladder_every < 1:
        raise ValueError(f"ladder_every {knobs.ladder_every} must be >= 1")


def _check_bp(knobs: BpKnobs, execution: BpExecution, blend_alpha: float) -> None:
    """
    Check a BP stage without a context, so a config is refused before any
    context is built.

    `stops` must be increasing iteration counts below `iters`, each a multiple
    of `latch_every`, on a latched BP: then the stops decode as the full run.
    `jitter_seed` is set exactly when there is a jitter.
    """
    _check_shared(knobs, blend_alpha)
    if knobs.check_order < -1:
        # the latency model prices a colored cut for relays only
        raise ValueError(
            f"check_order {knobs.check_order} is -1, 0 or a seed > 0 on a BP stage"
        )
    if knobs.algorithm not in BP_ALGORITHMS:
        raise ValueError(f"algorithm {knobs.algorithm!r}: one of {BP_ALGORITHMS}")
    if knobs.iters < 1:
        raise ValueError(f"iters {knobs.iters} must be >= 1")
    if execution.graph_segment < 0:
        raise ValueError(f"graph_segment {execution.graph_segment} must be >= 0")
    if execution.exit_every and (
        execution.exit_every < 0
        or not knobs.latch_every
        or execution.exit_every % knobs.latch_every
    ):
        raise ValueError(
            f"exit_every={execution.exit_every} needs a latched BP stage "
            f"(latch_every > 0) and a multiple of latch_every={knobs.latch_every}"
        )
    stops = execution.stops
    if stops is not None:
        every = knobs.latch_every
        if not every:
            raise ValueError("stops needs a latched gpu_bp (latch_every > 0)")
        if (
            list(stops) != sorted(set(stops))
            or not stops
            or stops[0] < 1
            or stops[-1] >= knobs.iters
        ):
            raise ValueError(
                f"stops {list(stops)}: increasing, in [1, iters={knobs.iters})"
            )
        if any(s % every for s in stops):
            raise ValueError(
                f"stops {list(stops)}: each a multiple of latch_every={every}"
            )
    if execution.stop_piece is not None:
        if stops is None:
            raise ValueError("stop_piece sizes the runs after the first stop")
        if execution.stop_piece < 1:
            raise ValueError("stop_piece must be >= 1")
    if knobs.pauli_jitter < 0.0:
        raise ValueError(f"pauli_jitter {knobs.pauli_jitter} must be >= 0")
    if (knobs.pauli_jitter == 0.0) != (knobs.jitter_seed is None):
        raise ValueError(
            "jitter_seed seeds pauli_jitter: None if and only if pauli_jitter is 0 "
            f"(pauli_jitter {knobs.pauli_jitter}, jitter_seed {knobs.jitter_seed})"
        )


def _check_relay(
    knobs: RelayKnobs, execution: RelayExecution, blend_alpha: float
) -> None:
    """
    Check a relay stage, refusing also a knob nothing would read: the
    per-pass knobs without a consensus, and `pass_check_perm` beside a
    `reshuffle` with no `check_order` (each pass already redraws its cut from
    its own seed).
    """
    _check_shared(knobs, blend_alpha)
    if knobs.quorum < 1:
        raise ValueError(f"quorum {knobs.quorum} must be >= 1")
    if knobs.num_sets < 0 or knobs.leg_max_iter < 1 or knobs.gamma0_iters < 1:
        raise ValueError(
            f"num_sets {knobs.num_sets} must be >= 0, leg_max_iter "
            f"{knobs.leg_max_iter} and gamma0_iters {knobs.gamma0_iters} >= 1"
        )
    if knobs.quorum > knobs.num_sets + 1:
        raise ValueError(
            f"quorum {knobs.quorum} is more than the relay's {knobs.num_sets + 1} "
            f"legs (leg 0 and num_sets {knobs.num_sets}): it could never accept"
        )
    if not knobs.alpha_const:
        # the ramp's time constant is the relay's own, not a knob
        raise ValueError(
            "alpha_const=False would run the relay's alpha ramp at a time "
            "constant no knob sets; set alpha_const true (a constant alpha)"
        )
    if knobs.consensus < 1:
        raise ValueError(f"consensus {knobs.consensus} must be >= 1")
    if knobs.reshuffle < 0:
        raise ValueError(f"reshuffle {knobs.reshuffle} is 0 or a seed > 0")
    colored = knobs.check_order <= COLORED
    if colored and not knobs.reshuffle:
        raise ValueError(
            "a colored cut (check_order -2 and below) is run with its layers "
            "reshuffled: set reshuffle, the seed of the sequences"
        )
    if knobs.reshuffle and knobs.check_order and not colored:
        raise ValueError(
            "reshuffle beside a check_order reshuffles the layers of a colored cut "
            f"(check_order -2 and below), not of check_order {knobs.check_order}: "
            "drop one of them"
        )
    if knobs.reshuffle and knobs.pass_check_perm and not knobs.check_order:
        raise ValueError(
            "reshuffle with no check_order gives every consensus pass its own "
            "stream of check orders: drop pass_check_perm, or name the cut "
            "whose layers are reshuffled (check_order)"
        )
    if knobs.consensus == 1 and (
        knobs.pass_check_perm or knobs.pass_gamma_center is not None
    ):
        raise ValueError(
            "pass_check_perm / pass_gamma_center set passes 2+: consensus > 1"
        )


def _check_relay_agree(
    knobs: RelayAgreeKnobs, execution: RelayExecution, blend_alpha: float
) -> None:
    """
    Check a vote kind: a `gpu_relay`'s checks, at least two passes, `agree`
    in [1, consensus), no `pass_gamma_center` (the vote reads passes that are
    alike), and passes on a cut and layer sequence of their own (else a later
    pass repeats the first's plain leg and its agreement says nothing).
    """
    _check_relay(knobs, execution, blend_alpha)
    if knobs.pass_gamma_center is not None:
        raise ValueError(
            "pass_gamma_center gives passes 2+ another gamma center than the "
            "first: a gpu_relay_agree stage reads passes that are alike"
        )
    if knobs.consensus < 2:
        raise ValueError(
            f"consensus {knobs.consensus}: a gpu_relay_agree stage reads two or "
            "more passes (one pass is a gpu_relay)"
        )
    if not 1 <= knobs.agree < knobs.consensus:
        raise ValueError(
            f"agree {knobs.agree} is not between 1 and one less than the stage's "
            f"{knobs.consensus} passes (all of them agreeing is a gpu_relay)"
        )
    if not (knobs.pass_check_perm and knobs.reshuffle):
        raise ValueError(
            "a gpu_relay_agree stage reads passes that differ in their draws: set "
            "pass_check_perm and a reshuffle beside a colored check_order"
        )


def _message_quant(knobs: BpKnobs | RelayKnobs) -> MessageQuant | None:
    """
    Give the fixed-point message format of a quant kind; None for other kinds.

    Raises:
        ValueError: If `MessageQuant` refuses the format.

    """
    if not isinstance(knobs, RelayAgreeQuantKnobs):
        return None
    from alg_decoder.gpu.kernels.quant import MessageQuant

    return MessageQuant(
        bits=knobs.message_bits,
        step=knobs.message_step,
        posterior_bits=knobs.posterior_bits,
        fraction_bits=knobs.posterior_fraction_bits,
    )


def _check_relay_agree_quant(
    knobs: RelayAgreeQuantKnobs, execution: RelayExecution, blend_alpha: float
) -> None:
    """Check a quant kind: a vote kind's checks and a valid message format."""
    _check_relay_agree(knobs, execution, blend_alpha)
    _message_quant(knobs)


def _sweep_quant(knobs: BpKnobs | RelayKnobs) -> SweepQuant | None:
    """
    Give the fixed-point loss-sweep format of a fixed kind; None for others.

    Raises:
        ValueError: If `SweepQuant` refuses the format.

    """
    if not isinstance(knobs, RelayFixedKnobs):
        return None
    from alg_decoder.gpu.kernels.quant import SweepQuant

    return SweepQuant(
        bits=knobs.sweep_bits, step=knobs.sweep_step, table=knobs.sweep_table
    )


def _strength_step(knobs: BpKnobs | RelayKnobs) -> float:
    """Give a fixed kind's memory-strength grid; 0 (float) for other kinds."""
    return float(knobs.strength_step) if isinstance(knobs, RelayFixedKnobs) else 0.0


def _check_relay_fixed(
    knobs: RelayFixedKnobs, execution: RelayExecution, blend_alpha: float
) -> None:
    """Check a fixed kind: a quant kind's checks, sweep format and grid."""
    _check_relay_agree_quant(knobs, execution, blend_alpha)
    _sweep_quant(knobs)
    from alg_decoder.gpu.kernels.quant import round_strength

    round_strength(0.0, knobs.strength_step)


def build_tier(
    on: FactorGraph | DemContext,
    knobs: BpKnobs | RelayKnobs,
    execution: BpExecution | RelayExecution,
    *,
    blend_alpha: float,
    soft: SoftTables | None = None,
    pad_to: int = 0,
    pad_small: int = 0,
) -> GpuBP | GpuRelayBP:
    """
    Build the raw decoder: BP for `BpKnobs`, Relay-BP for `RelayKnobs`.

    The stage wrappers' knobs (`cost_veto`, `pauli_jitter`, `soft_merge`,
    `consensus`, `prior_scale`) are not read here. `k` is clamped to the
    graph's check count.

    Args:
        on: the decoder's factor graph, or a `DemContext` (its graph under the
            default loss model).
        knobs, execution: the stage's knobs and execution settings.
        blend_alpha: the decoder's loss blend.
        soft: `soft_merge.soft_tables`' arrays to run the ladder on the soft
            kernels; None: the plain sweep.
        pad_to: BP only: run every call of more than one lane at this width;
            0: off.
        pad_small: run a call of at most this many lanes at this width.

    Returns:
        The decoder.

    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import DEFAULT_PHASE, GpuRelayBP, RelayPhase
    from alg_decoder.loss.graph import graph_of

    ctx = graph_of(on)
    k = min(knobs.k, int(ctx.H_csr.shape[0]))
    dc_pad, dv_pad = compute_degree_padding(ctx.H_csr)
    tier: GpuBP | GpuRelayBP
    if isinstance(knobs, BpKnobs):
        # the config pairs each kind with its execution_type
        bp_ex = cast("BpExecution", execution)
        tier = GpuBP(
            ctx.H_csr,
            ctx.channel_llr_base,
            K=k,
            dc_pad=dc_pad,
            dv_pad=dv_pad,
            n_iters=knobs.iters,
            algorithm=knobs.algorithm,
            hybrid_sp_iters=knobs.hybrid_sp_iters,
            alpha_max=knobs.alpha_max,
            alpha_tau=knobs.alpha_tau,
            offset=knobs.offset,
            latch_every=knobs.latch_every,
            check_order=knobs.check_order,
            remove_frozen=knobs.remove_frozen,
            graph_segment=bp_ex.graph_segment,
            exit_every=bp_ex.exit_every,
            pad_to=int(pad_to),
            pad_small=int(pad_small),
            obs_matrix=ctx.L_csr,
            verbose=True,
            ladder_ctx=ctx,
            blend_alpha=float(blend_alpha),
            ladder_every=knobs.ladder_every,
        )
    else:
        relay_ex = cast("RelayExecution", execution)
        phase = RelayPhase(
            DEFAULT_PHASE.name,
            DEFAULT_PHASE.priors,
            num_sets=knobs.num_sets,
            quorum=knobs.quorum,
            gamma_center=knobs.gamma_center,
            gamma_width=knobs.gamma_width,
            leg_max_iter=knobs.leg_max_iter,
            gamma0=knobs.gamma0,
            gamma0_iters=knobs.gamma0_iters,
            alpha=knobs.alpha,
            alpha_const=knobs.alpha_const,
        )
        tier = GpuRelayBP(
            ctx.H_csr,
            ctx.channel_llr_base,
            obs_matrix=ctx.L_csr,
            dc_pad=dc_pad,
            dv_pad=dv_pad,
            phase=phase,
            K=k,
            batch_size=relay_ex.batch_size,
            verbose=True,
            # a stage never reads the posterior
            return_posterior=False,
            ladder_ctx=ctx,
            blend_alpha=float(blend_alpha),
            ladder_every=knobs.ladder_every,
            latch_every=knobs.latch_every,
            remove_frozen=knobs.remove_frozen,
            check_order=knobs.check_order,
            # beside a check_order the seed reshuffles that cut's layers
            reshuffle=0 if knobs.check_order else knobs.reshuffle,
            layer_shuffle=knobs.reshuffle if knobs.check_order else 0,
            base_seed=knobs.seed,
            message_quant=_message_quant(knobs),
            sweep_quant=_sweep_quant(knobs),
            strength_step=_strength_step(knobs),
        )
    if (
        soft is not None
    ):  # BP and relay BP sweep their ladders with one `LadderSweepGpu`
        tier.enable_soft(soft)
    return tier


def build_consensus(
    ctx: FactorGraph,
    knobs: RelayKnobs,
    execution: RelayExecution,
    *,
    blend_alpha: float,
    soft: SoftTables | None = None,
    rule: str | None = None,
) -> Consensus:
    """
    Build `knobs.consensus` relay passes as one `Consensus` decoder.

    Pass 0 is the stage's own relay. Pass p >= 1 draws its own leg gammas
    (seed + 1000 p); under `reshuffle` it reshuffles from seed reshuffle + p;
    with `pass_check_perm` it runs its own fixed check order (seed 1000 + p,
    or coloring check_order - p); `pass_gamma_center` sets its gamma center.

    Args:
        ctx: the decoder's factor graph.
        knobs, execution: the stage's knobs and execution settings.
        blend_alpha: the decoder's loss blend.
        soft: the soft kernels' tables, as `build_tier` takes them.
        rule: None, or the passes' reading rule (`Consensus`).

    Returns:
        The passes as one decoder.

    """
    passes = []
    for p in range(knobs.consensus):
        over: dict[str, Any] = {}
        if p:
            over["seed"] = knobs.seed + 1000 * p
            if knobs.reshuffle:
                over["reshuffle"] = knobs.reshuffle + p
            if knobs.pass_check_perm:
                colored = knobs.check_order <= COLORED
                over["check_order"] = knobs.check_order - p if colored else 1000 + p
            if knobs.pass_gamma_center is not None:
                over["gamma_center"] = float(knobs.pass_gamma_center)
        passes.append(
            build_tier(
                ctx,
                replace(knobs, **over),
                execution,
                blend_alpha=blend_alpha,
                soft=soft,
            )
        )
    agree = knobs.agree if isinstance(knobs, RelayAgreeKnobs) else None
    return Consensus(passes, ctx.L_csr, agree, rule=rule)


def _tier(
    ctx: FactorGraph,
    stage: StageSpec,
    execution: BpExecution | RelayExecution,
    blend_alpha: float,
) -> tuple[_Tier, int]:
    """
    Build a GPU stage's decoder on a factor graph, its wrappers included.

    Returns:
        The decoder, and the chunk a call of the stage hands it (`STOPS_CALL`
        for a stopped BP).

    """
    knobs = stage.knobs
    bp = isinstance(knobs, BpKnobs)
    # a BpExecution only under `bp`; read only there
    bp_ex = cast("BpExecution", execution)
    stops = bp_ex.stops if bp else None
    chunk = execution.chunk_size
    scale = knobs.prior_scale
    merge = SoftMerge.merge_of(ctx, knobs.soft_merge, blend_alpha)
    soft = merge.tables(ctx, prior_scale=scale) if merge is not None else None
    # an unstopped BP stage runs every call at its scaled chunk width, a call
    # no wider than the tuned chunk at the tuned width; a stopped one at the
    # widths `LatchStops` pads to
    tuned = chunk
    if bp and not stops:
        chunk *= bp_ex.chunk_scale
    pad, small = (0, 0) if stops else (chunk, tuned if tuned < chunk else 0)
    tier: _Tier = (
        build_tier(
            ctx,
            knobs,
            execution,
            blend_alpha=blend_alpha,
            soft=soft,
            pad_to=pad,
            pad_small=small,
        )
        if bp or knobs.consensus == 1
        else build_consensus(
            ctx,
            knobs,
            cast("RelayExecution", execution),
            blend_alpha=blend_alpha,
            soft=soft,
            rule=GROUP_KINDS.get(
                {**QUANT_KINDS, **FIXED_KINDS}.get(stage.kind, stage.kind)
            ),
        )
    )
    if stops:
        # the stops run the raw decoders; the veto and the jitter wrap the
        # stopped run as a whole, as in the unstopped run
        shorter = [
            build_tier(
                ctx,
                replace(knobs, iters=s),
                execution,
                blend_alpha=blend_alpha,
                soft=soft,
            )
            for s in stops
        ]
        piece = bp_ex.stop_piece
        # stops exist on BP stages only: every decoder here is a latched GpuBP
        latched = cast("list[LatchedTier]", [*shorter, tier])
        tier = LatchStops(latched, chunk, piece=piece or max(32, chunk // 8))
    if bp and knobs.cost_veto is not None:
        tier = CostVeto(tier, float(knobs.cost_veto))
    if bp and knobs.pauli_jitter > 0.0:
        tier = PauliJitter(
            tier, int(ctx.num_mech_pauli), knobs.pauli_jitter, knobs.jitter_seed
        )
    if merge is not None:
        tier = SoftMerge(tier, merge)
    if scale != 1.0:
        tier = ScaledPrior(tier, scale)
    # a stopped BP chunks its own first stop and pools the later stops over
    # the whole call (`LatchStops`)
    return tier, (STOPS_CALL if stops else chunk)


def _build(
    on: FactorGraph | DemContext,
    stage: StageSpec,
    execution: BpExecution | RelayExecution,
    blend_alpha: float,
    place: Place,
) -> GpuStage:
    from alg_decoder.loss.graph import graph_of

    tier, chunk = _tier(graph_of(on), stage, execution, blend_alpha)
    return GpuStage(stage.name, stage.label, tier, chunk)


def _build_split(
    on: FactorGraph | DemContext,
    stage: StageSpec,
    execution: BpExecution | RelayExecution,
    blend_alpha: float,
    place: Place,
) -> GpuStage:
    from alg_decoder.gpu.split import SplitTypes, one_type_graph
    from alg_decoder.loss.graph import graph_of

    ctx = graph_of(on)
    if ctx.det_check_type is None:
        raise ValueError(
            f"stage {stage.name!r} (gpu_bp_split) decodes each check type alone "
            "and needs each detector's check type: the DEM carries none "
            "(DemContext.det_check_type, read from the circuit's detector "
            "coordinates)"
        )
    types = np.asarray(ctx.det_check_type)
    for t in (1, 0):
        if not (types == t).any():
            raise ValueError(
                f"stage {stage.name!r} (gpu_bp_split) decodes each check type "
                f"alone, and the graph has no detector of check type {t}"
            )
    sides = []
    chunk = 0
    # type 1 first: a column of both types takes its value
    for t in (1, 0):
        side = one_type_graph(ctx, types == t)
        tier, chunk = _tier(side.graph, stage, execution, blend_alpha)
        sides.append((tier, side))
    return GpuStage(stage.name, stage.label, SplitTypes(sides, ctx.H_csr), chunk)


def _check_split(knobs: BpKnobs, execution: BpExecution, blend_alpha: float) -> None:
    """Check a `gpu_bp_split` stage: a `gpu_bp`'s checks, and no `stops`."""
    _check_bp(knobs, execution, blend_alpha)
    if execution.stops:
        raise ValueError("a gpu_bp_split stage takes no stops")


def _runs_ladder(knobs: BpKnobs | RelayKnobs, blend_alpha: float) -> bool:
    return blend_alpha > 0


KINDS = (
    StageKind(
        name="gpu_bp",
        device="gpu",
        knob_type=BpKnobs,
        execution_type=BpExecution,
        build=_build,
        check=_check_bp,
        runs_ladder=_runs_ladder,
    ),
    StageKind(
        name="gpu_bp_split",
        device="gpu",
        knob_type=BpKnobs,
        execution_type=BpExecution,
        build=_build_split,
        check=_check_split,
        runs_ladder=_runs_ladder,
    ),
    StageKind(
        name="gpu_relay",
        device="gpu",
        knob_type=RelayKnobs,
        execution_type=RelayExecution,
        build=_build,
        check=_check_relay,
        runs_ladder=_runs_ladder,
    ),
    StageKind(
        name="gpu_relay_agree",
        device="gpu",
        knob_type=RelayAgreeKnobs,
        execution_type=RelayExecution,
        build=_build,
        check=_check_relay_agree,
        runs_ladder=_runs_ladder,
    ),
    *(
        StageKind(
            name=name,
            device="gpu",
            knob_type=RelayAgreeKnobs,
            execution_type=RelayExecution,
            build=_build,
            check=_check_relay_agree,
            runs_ladder=_runs_ladder,
        )
        for name in GROUP_KINDS
    ),
    *(
        StageKind(
            name=name,
            device="gpu",
            knob_type=RelayAgreeQuantKnobs,
            execution_type=RelayExecution,
            build=_build,
            check=_check_relay_agree_quant,
            runs_ladder=_runs_ladder,
        )
        for name in QUANT_KINDS
    ),
    *(
        StageKind(
            name=name,
            device="gpu",
            knob_type=RelayFixedKnobs,
            execution_type=RelayExecution,
            build=_build,
            check=_check_relay_fixed,
            runs_ladder=_runs_ladder,
        )
        for name in FIXED_KINDS
    ),
)


__all__ = [
    "BpExecution",
    "BpKnobs",
    "KINDS",
    "RelayExecution",
    "RelayAgreeKnobs",
    "RelayAgreeQuantKnobs",
    "RelayFixedKnobs",
    "RelayKnobs",
    "SOFT_MERGE_LEVELS",
    "STOPS_CALL",
    "T1_WIDE_MEMORY",
    "T1_WIDE_SCALE",
    "build_consensus",
    "build_tier",
    "t1_chunk_scale",
]
