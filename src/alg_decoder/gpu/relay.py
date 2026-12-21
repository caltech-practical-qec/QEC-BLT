"""
Relay BP on the GPU (`GpuRelayBP`): legs of layered min-sum with memory,
coset-quorum acceptance, and the ladder's loss inference inside every
iteration.

A call decodes in chunks of `batch_size` shots, each on a CUDA-graph bundle of
standing width (`relay_chunks`). Leg 0 runs `gamma0_iters` iterations from the
shot's prior Lambda0 with one memory strength gamma0: every iteration's bias is
Lambda(t) = (1 - gamma) Lambda0 + gamma M(t-1), M the previous posterior. Each
of the `num_sets` disordered legs after it starts from the last leg's posterior
and draws one gamma per variable from U(gamma_center +- gamma_width / 2), seeded
by the prior entry and the leg only, so a shot decodes the same in any batch. A
leg whose hard decision reproduces the detector values records its logical
coset (`L @ correction`); a shot is accepted once `quorum` converged legs agree
on one coset, and returns the minimum-weight correction of its converged legs.
Shots with their quorum stop relaying, and the live lanes are repacked into a
narrower bundle (`relay_chunks.rebatch`). At `blend_alpha = 0` no ladder work is
emitted: plain relay BP.

The ladder rewrites Lambda0 (`prior_in`), from which `memory_iter_init` rebuilds
the bias every iteration. The memory term applies to loss columns too, so the
sweep reads clip(posterior - prior_in) = clip(S + gamma (M(t-1) - prior_in)), S
the check messages; the CPU mem relay gives loss mechanisms gamma 0 and reads S.
"""

from __future__ import annotations

import hashlib
import logging
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    cp = None
    _CUPY_AVAILABLE = False

from alg_decoder.contract import LADDER_MAX_OUT
from alg_decoder.gpu.bp_schedule import alpha_ramp
from alg_decoder.gpu.kernels.common import (
    BWARP,
    LATCH_ROWS,
    LLR_MAX,
    N_WARPS,
    PIN_INF,
    GraphBundleCache,
    build_arrays,
    check_sign_cache,
    layer_ranges,
    layer_touched_vars,
    schedule_order,
    var_warps,
)
from alg_decoder.gpu.kernels.quant import round_strength
from alg_decoder.gpu.kernels.sources import (
    RELAY_BASE,
    RELAY_LATCH,
    RELAY_MIN_BLOCKS,
    relay_source,
)
from alg_decoder.gpu.relay_chunks import ActivityMask, run_phase
from alg_decoder.gpu.relay_graph import CheckOrder, RelayGraphs, _RelayGraphBundle
from alg_decoder.loss.graph import graph_of
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.gpu.kernels.quant import MessageQuant, SweepQuant
    from alg_decoder.loss.graph import FactorGraph

logger = logging.getLogger(__name__)

# The decoder's defaults. A `gpu_relay` stage states every value in its config
# (`stages.gpu.RelayKnobs`).
DEFAULT_K = 64
DEFAULT_BATCH_SIZE = 2048
DEFAULT_NUM_SETS = 40
DEFAULT_LEG_MAX_ITER = 60
DEFAULT_GAMMA0 = 0.1
DEFAULT_GAMMA0_ITERS = 120
DEFAULT_GAMMA_CENTER = 0.21
DEFAULT_GAMMA_WIDTH = 0.90
DEFAULT_ALPHA = 1.0
DEFAULT_ALPHA_CONST = True
DEFAULT_QUORUM = 2

# Rebatching: as a chunk's shots reach their quorum, the live lanes move to the
# smallest bucket that holds them (`relay_chunks.rebatch`). The buckets reach
# down to 8 because a relay in a cascade sees few survivors per call.
DEFAULT_REBATCH = True
DEFAULT_REBATCH_BUCKETS = (8, 16, 32, 64, 128, 256, 512)


def _alpha_schedule(
    max_iter: int, alpha_max: float, tau: float, const: bool
) -> npt.NDArray[np.float32]:
    """
    Return the check update's scale per iteration, float32 `[max_iter]`:
    constant or the exponential ramp (`bp_schedule.alpha_ramp`).
    """
    if const:
        return np.full(max_iter, np.float32(alpha_max), dtype=np.float32)
    return alpha_ramp(max_iter, alpha_max, tau)


@dataclass
class RelayPhase:
    """
    A relay-BP phase: `num_sets` disordered legs follow one ordered leg 0.

    Attributes:
        name: the phase's name; an accepted shot's `config` is
            `f"{name}_p{prior_scale}"`.
        priors: the prior entries `[(prior_scale, noise_std)]`, in turn.
        num_sets: disordered legs after leg 0.
        leg_max_iter: iterations of a disordered leg.
        gamma0: leg 0's memory strength.
        gamma0_iters: iterations of leg 0.
        gamma_center: center of a disordered leg's gamma draws.
        gamma_width: width of a disordered leg's gamma draws.
        alpha: the check update's scale (the ramp's limit if not constant).
        alpha_const: a constant scale; else the ramp.
        tau: the ramp's time constant, in iterations.
        quorum: converged legs that must agree on one coset.

    """

    name: str
    priors: list[tuple[float, float]]  # [(prior_scale, noise_std)]
    num_sets: int = DEFAULT_NUM_SETS
    leg_max_iter: int = DEFAULT_LEG_MAX_ITER
    gamma0: float = DEFAULT_GAMMA0
    gamma0_iters: int = DEFAULT_GAMMA0_ITERS
    gamma_center: float = DEFAULT_GAMMA_CENTER
    gamma_width: float = DEFAULT_GAMMA_WIDTH
    alpha: float = DEFAULT_ALPHA
    alpha_const: bool = DEFAULT_ALPHA_CONST
    tau: float = 5.0
    quorum: int = DEFAULT_QUORUM

    @property
    def n_runs(self) -> int:
        """
        The legs of a relay: leg 0 and the disordered legs.
        """
        return self.num_sets + 1  # leg 0 + disordered legs


DEFAULT_PHASE = RelayPhase("stock_bp_T2", [(1.0, 0.0)])


class _OrderSet:
    """
    One relay pass's check orders on a device: leg 0's and the later legs'
    (one per captured iteration under a `reshuffle`, else one order), and under
    a `layer_shuffle` the sequence each captured iteration
    visits the one order's layers in (`seq0`, `seqs`; None otherwise). Built
    once and only read.
    """

    __slots__ = ("__weakref__", "leg0", "legs", "seq0", "seqs")

    def __init__(
        self,
        leg0: list[CheckOrder],
        legs: list[CheckOrder],
        seq0: list[npt.NDArray[np.int64]] | None = None,
        seqs: list[npt.NDArray[np.int64]] | None = None,
    ) -> None:
        self.leg0, self.legs = leg0, legs
        self.seq0, self.seqs = seq0, seqs


#: The order sets alive, keyed by what a set is a function of: the graph, K,
#: the order settings, the two legs' lengths and the device. Relays with equal
#: keys share one set, since a `reshuffle`'s orders take much device memory.
#: The values are weak, so a set is freed with the last relay that holds it.
_ORDER_SETS: weakref.WeakValueDictionary[tuple[Any, ...], _OrderSet] = (
    weakref.WeakValueDictionary()
)


class GpuRelayBP(RelayGraphs):
    """
    Relay BP on one DEM check matrix `H`, base prior `channel_llr` and
    observables `obs_matrix`: the relay of `phase` over chunks of `batch_size`
    shots, with the ladder sweep of `ladder_ctx` in every `ladder_every`-th
    iteration (none at `blend_alpha` 0).

    A check may have up to N_WARPS * 128 = 4096 edges (`common.check_sign_cache`
    refuses more). The check kernels return the lanes `b >= B` before two of
    their barriers, relying on exited threads not holding up a later
    `__syncthreads()`, which CUDA leaves undefined in divergent code.

    Args:
        H: DEM check matrix `[n_det, n_mech]`, in any sparse format or dense.
        channel_llr: float32 `[n_mech]`, the base prior and a correction's weights.
        obs_matrix: observable matrix L `[n_obs, n_mech]`, for the coset quorum.
        dc_pad: padded check degree (`common.compute_degree_padding`).
        dv_pad: padded variable degree.
        K: number of layers.
        phase: the relay's legs; its `priors` must be `[(1.0, 0.0)]`.
        batch_size: shots per chunk, the standing width.
        base_seed: seed of the disordered legs' gamma draws.
        verbose: log the decoder's shape and cache estimate at construction.
        rebatch: repack the live lanes into narrower bundles.
        rebatch_buckets: the narrower widths, ascending.
        return_posterior: whether `run` returns the posteriors.
        ladder_ctx: the sweep's `loss.graph.FactorGraph`, or a `DemContext`;
            required unless `allow_no_ladder`.
        blend_alpha: weight of the inferred loss prior; 0 emits no ladder work.
        ladder_every: the ladder sweeps every `ladder_every`-th iteration.
        allow_no_ladder: opt into plain relay BP (no `ladder_ctx`, `blend_alpha` 0).
        latch_every: k > 0: a lane converged at a k-th iteration of a leg ends
            the leg with its first such posterior, though it runs on; 0 off.
        remove_frozen: pin frozen mechanisms at PIN_INF, an exact removal from H.
        check_order: 0 the identity, -1 reversed, a seed > 0 random, -2 - s the
            colored layers of seed s (`common.schedule_order`).
        reshuffle: a seed > 0 gives each captured iteration its own random order.
        message_quant: fixed-point message path (`kernels/quant.py`); None: float.
        sweep_quant: the sweep in fixed point; None for float.
        strength_step: the memory strengths' grid, leg 0's included; 0 for float.
        layer_shuffle: a seed > 0 gives each captured iteration its own sequence
            over the layers of `check_order`'s cut; excludes `reshuffle`.
        record_legs: also return each shot's first `quorum` converged legs, for
            vanilla relay BP (`deploy.build.vanilla_pick`); changes no verdict.

    Raises:
        RuntimeError: If cupy is missing or the check kernel needs more shared
            memory than the device allows.
        ValueError: If a knob is out of range, knobs conflict, `phase.priors` is
            not `[(1.0, 0.0)]`, or `ladder_ctx` is missing or does not match `H`.

    """

    def __init__(
        self,
        H: sp.spmatrix | npt.NDArray[np.generic],
        channel_llr: npt.ArrayLike,
        *,
        obs_matrix: sp.spmatrix | npt.NDArray[np.generic],
        dc_pad: int,
        dv_pad: int,
        K: int = DEFAULT_K,
        phase: RelayPhase = DEFAULT_PHASE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        base_seed: int = 12345,
        verbose: bool = True,
        rebatch: bool = DEFAULT_REBATCH,
        rebatch_buckets: tuple[int, ...] = DEFAULT_REBATCH_BUCKETS,
        return_posterior: bool = True,
        # the ladder's arguments
        ladder_ctx: FactorGraph | DemContext | None = None,
        blend_alpha: float = 1.0,
        ladder_every: int = 1,
        allow_no_ladder: bool = False,
        latch_every: int = 0,
        remove_frozen: bool = False,
        check_order: int = 0,
        reshuffle: int = 0,
        message_quant: MessageQuant | None = None,
        sweep_quant: SweepQuant | None = None,
        strength_step: float = 0.0,
        layer_shuffle: int = 0,
        record_legs: bool = False,
    ) -> None:
        if not _CUPY_AVAILABLE:
            raise RuntimeError(
                "cupy is required for GpuRelayBP: install the package with "
                "its cupy extra (`pip install -e '.[cupy]'`) on a CUDA machine."
            )
        if int(phase.quorum) < 1:
            raise ValueError(f"quorum must be >= 1; got {phase.quorum}")
        if [(float(s), float(z)) for s, z in phase.priors] != [(1.0, 0.0)]:
            raise ValueError(
                "GpuRelayBP relays one prior entry, the identity (1.0, 0.0); got "
                f"phase.priors={phase.priors}"
            )

        arr = build_arrays(H, dc_pad, dv_pad)
        self.m = arr["m"]
        self.n = arr["n"]
        self.E = arr["nnz"]
        self.dc_pad = arr["dc_pad"]
        self.dv_pad = arr["dv_pad"]
        self.dc_real = arr["dc_real"]
        self.dv_real = arr["dv_real"]
        self.channel_llr = np.ascontiguousarray(channel_llr, dtype=np.float32)
        self.K = int(K)
        self.phase = phase
        self.batch_size = int(batch_size)
        self.BASE_SEED = int(base_seed)
        self.rebatch = bool(rebatch)
        self.return_posterior = bool(return_posterior)
        self.rebatch_buckets = tuple(int(b) for b in rebatch_buckets)
        #: rebatches run (`relay_chunks.rebatch`), for inspection
        self.rebatch_events = 0

        import cupyx.scipy.sparse as cusp

        L_csr = sp.csr_matrix(obs_matrix)
        self.k = int(L_csr.shape[0])
        self._L_gpu = cusp.csr_matrix(L_csr.astype(np.float32))

        check_sign_cache(self.dc_pad)

        layer_ranges(self.m, self.K)  # validates K against m

        self._c2e_d = cp.asarray(arr["c2e"])
        self._c_neigh_padded_d = cp.asarray(arr["c_neigh_padded"])
        self._v2e_d = cp.asarray(arr["v2e"])
        self._c_neighbors_d = cp.asarray(arr["c_neighbors"])
        self._c_valid_d = cp.asarray(arr["c_valid"])

        c_degrees = arr["c_degrees"]
        self._c_degrees_d = cp.asarray(c_degrees)

        # A `CheckOrder` per captured iteration, for leg 0 and for the later
        # legs: a graph replays, so no order can be drawn at run time.
        if reshuffle < 0:
            raise ValueError(f"reshuffle {reshuffle} is 0 or a seed > 0")
        if layer_shuffle < 0:
            raise ValueError(f"layer_shuffle {layer_shuffle} is 0 or a seed > 0")
        if reshuffle and layer_shuffle:
            raise ValueError(
                "reshuffle draws a new cut every iteration, layer_shuffle keeps "
                "one: set one of them"
            )
        self.check_order, self.reshuffle = int(check_order), int(reshuffle)
        self.layer_shuffle = int(layer_shuffle)
        self.record_legs = bool(record_legs)

        def schedule(order: npt.NDArray[np.int32] | None) -> CheckOrder:
            flat, offsets = layer_touched_vars(arr["csr"], self.K, order)
            ident = np.arange(self.m, dtype=np.int32)
            return (
                cp.asarray(ident if order is None else order),
                cp.asarray(flat),
                offsets,
            )

        csr = arr["csr"]
        order_key = (
            hashlib.sha1(
                csr.indptr.tobytes() + csr.indices.tobytes(), usedforsecurity=False
            ).hexdigest(),
            csr.shape,
            self.K,
            self.check_order,
            self.reshuffle,
            self.layer_shuffle,
            int(phase.gamma0_iters),
            int(phase.leg_max_iter),
            int(cp.cuda.Device().id),
        )
        held = _ORDER_SETS.get(order_key)
        #: A `layer_shuffle`'s sequences: iteration `it` of a leg visits the
        #: layers `seq[it]` of the one order the leg holds. None otherwise.
        self._seq0: list[npt.NDArray[np.int64]] | None = None
        self._seqN: list[npt.NDArray[np.int64]] | None = None
        if held is not None:
            self._orders0, self._ordersN = held.leg0, held.legs
            self._seq0, self._seqN = held.seq0, held.seqs
        elif self.reshuffle:
            rng = np.random.default_rng(self.reshuffle)
            self._orders0 = [
                schedule(rng.permutation(self.m).astype(np.int32))
                for _ in range(phase.gamma0_iters)
            ]
            self._ordersN = [
                schedule(rng.permutation(self.m).astype(np.int32))
                for _ in range(phase.leg_max_iter)
            ]
        elif self.layer_shuffle:
            # one cut for every iteration; only the sequence its K layers are
            # visited in is drawn per captured iteration
            cut = schedule_order(arr["csr"], self.K, self.check_order)
            cut = np.arange(self.m, dtype=np.int32) if cut is None else cut
            cut = np.ascontiguousarray(cut, dtype=np.int32)
            longer = self.m % self.K  # the first `longer` layers hold one more
            rng = np.random.default_rng(self.layer_shuffle)

            def visit() -> npt.NDArray[np.int64]:
                seq = rng.permutation(self.K)
                if longer:  # a layer keeps a position of its own size
                    seq = np.concatenate([seq[seq < longer], seq[seq >= longer]])
                return seq

            self._orders0 = self._ordersN = [schedule(cut)]
            self._seq0 = [visit() for _ in range(phase.gamma0_iters)]
            self._seqN = [visit() for _ in range(phase.leg_max_iter)]
        else:
            order = schedule_order(arr["csr"], self.K, self.check_order)
            self._orders0 = self._ordersN = [schedule(order)]
        if held is None:
            held = _OrderSet(self._orders0, self._ordersN, self._seq0, self._seqN)
            _ORDER_SETS[order_key] = held
        #: keeps the shared set alive for as long as this relay is
        self._order_set = held

        self._mod = cp.RawModule(code=RELAY_BASE)
        self._resid = self._mod.get_function("residual_count")
        self._weight = self._mod.get_function("compute_weight")
        self._sel_perb_init = self._mod.get_function("select_perb_init")
        self._sel_perb_step = self._mod.get_function("select_perb_step")
        self._sel_var_init = self._mod.get_function("select_var_init")
        self._sel_var_step = self._mod.get_function("select_var_step")
        #: 0 = off; k > 0 = latch every k-th iteration of a leg.
        if latch_every < 0:
            raise ValueError(f"latch_every must be >= 0; got {latch_every}")
        self.latch_every = int(latch_every)
        #: Pin frozen mechanisms at PIN_INF (exact removal), not LLR_MAX.
        self.remove_frozen = bool(remove_frozen)
        if self.latch_every:
            self._latch_mod = cp.RawModule(code=RELAY_LATCH)
            self._latch_copy = self._latch_mod.get_function("latch_post_copy")
            self._latch_rows = LATCH_ROWS
            self._latch_flag = self._latch_mod.get_function("latch_flag")
            self._latch_restore = self._latch_mod.get_function("latch_restore")

        self._var_warps = var_warps()
        #: The fixed-point format of the messages; None for float.
        self.message_quant = message_quant
        #: The sweep's fixed-point format; None for float.
        self.sweep_quant = sweep_quant
        #: The memory strengths' grid; 0 for float.
        self.strength_step = float(strength_step)
        round_strength(np.zeros(1), self.strength_step)  # refuses a bad step
        src = relay_source(
            self.dc_pad,
            self.dv_pad,
            frozen_thr=FROZEN_THR,
            var_warps=self._var_warps,
            remove_frozen=self.remove_frozen,
            quant=message_quant,
        )
        self._tmod = cp.RawModule(code=src)
        self._lcompute = self._tmod.get_function("layered_check_compute_inplace")
        self._lresync_sub = self._tmod.get_function("layered_var_resync_subset")
        self._mem_init = self._tmod.get_function("memory_iter_init")
        #: the priors' rounding; None with float messages
        self._quant_prior = (
            None if message_quant is None else self._tmod.get_function("quant_prior_in")
        )

        smem_check = self._smem_check()
        if smem_check > 48 * 1024:
            cap = int(
                cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlockOptin", 0)
            )
            if cap and smem_check > cap:
                raise RuntimeError(
                    f"check kernel needs {smem_check} B of dynamic shmem but "
                    f"device opt-in cap is {cap} B."
                )
            self._lcompute.max_dynamic_shared_size_bytes = smem_check

        # one stream for every chunk's work
        self._stream = cp.cuda.Stream(non_blocking=True)
        if ladder_ctx is None and allow_no_ladder and float(blend_alpha) == 0.0:
            # plain relay BP on a lossless graph: no sweeper (every call site
            # checks `_sweeper`)
            self.ladder_graph: FactorGraph | None = None
            self.blend_alpha = 0.0
            self.ladder_every = max(1, int(ladder_every))
            self._sweeper = None
        else:
            if ladder_ctx is None:
                raise ValueError(
                    "GpuRelayBP requires ladder_ctx (a factor graph, or a context "
                    "to build it from); without it this is plain relay BP; "
                    "pass allow_no_ladder=True with blend_alpha=0.0 to opt into that "
                    "explicitly rather than silently decoding with no loss inference."
                )
            from alg_decoder.gpu.kernels.sweep import LadderSweepGpu

            graph = graph_of(ladder_ctx)
            if graph.num_mech != self.n:
                raise ValueError(
                    f"the ladder's graph has num_mech={graph.num_mech} != H "
                    f"columns {self.n}"
                )
            #: the factor graph the sweep runs (`loss.graph.FactorGraph`)
            self.ladder_graph = graph
            self.blend_alpha = float(blend_alpha)
            self.ladder_every = max(1, int(ladder_every))
            # max_out below FROZEN_THR, which `memory_iter_init` reads as
            # frozen: the ladder never freezes an active mechanism
            self._sweeper = LadderSweepGpu(
                graph,
                blend_alpha=self.blend_alpha,
                max_out=LADDER_MAX_OUT,
                frozen_thr=FROZEN_THR,
                quant=sweep_quant,
            )

        # One bundle per width: the standing widths (`batch_size` and the
        # rebatch buckets) always, plus at most one other. `run_chunk` and a
        # rebatch ask for standing widths only, so the bundle a rebatch drains
        # is never evicted.
        self._graph_cache = GraphBundleCache(
            self._build_bundle,
            keep=lambda n_lanes: n_lanes in (self.batch_size, *self.rebatch_buckets),
            others=lambda: 1,
            drop=self._drop_width,
        )
        self._channel_llr_d = cp.asarray(self.channel_llr)
        #: the weight vector of a correction: the base prior, on the grid
        #: under fixed-point messages
        self._weight_llr_d = (
            self._channel_llr_d
            if message_quant is None
            else cp.asarray(message_quant.round_prior(self.channel_llr, FROZEN_THR))
        )

        if c_degrees.size and verbose:
            logger.info(
                "[relay BP] dc: min=%s avg=%.1f max=%s dc_pad=%s dv_pad=%s K=%s "
                "n_warps=%s lb_min_blocks=%s num_sets=%s leg_max_iter=%s "
                "gamma0_iters=%s gamma0=%s gamma_center=%s gamma_width=%s quorum=%s "
                "batch_size=%s rebatch=%s rebatch_buckets=%s",
                int(c_degrees.min()),
                float(c_degrees.mean()),
                int(c_degrees.max()),
                int(self.dc_pad),
                int(self.dv_pad),
                self.K,
                N_WARPS,
                RELAY_MIN_BLOCKS,
                phase.num_sets,
                phase.leg_max_iter,
                phase.gamma0_iters,
                phase.gamma0,
                phase.gamma_center,
                phase.gamma_width,
                phase.quorum,
                self.batch_size,
                self.rebatch,
                self.rebatch_buckets,
            )

        if self.rebatch and verbose:
            # Worst case: a bundle at every standing width, each about
            # 4*n_lanes*(6*n_var+nnz) bytes (six float32 `[n_var, n_lanes]`
            # buffers and c2v dominate).
            worst_case_B_units = self.batch_size + sum(self.rebatch_buckets)
            est_bytes = 4 * worst_case_B_units * (6 * self.n + self.E)
            est_gb = est_bytes / (1024**3)
            logger.info(
                "[relay BP] rebatch worst-case cache memory estimate: %.1fGB "
                "(batch_size=%s + buckets=%s, n_var=%s, nnz=%s)",
                est_gb,
                self.batch_size,
                self.rebatch_buckets,
                self.n,
                self.E,
            )
            if est_gb > 12.0:
                logger.warning(
                    "[relay BP] estimated worst-case rebatch cache memory (%.1fGB) "
                    "exceeds the 12GB safety margin used to choose the default "
                    "rebatch_buckets; consider a shallower rebatch_buckets for this "
                    "DEM size, or a smaller batch_size.",
                    est_gb,
                )

        self._alpha0 = _alpha_schedule(
            phase.gamma0_iters, phase.alpha, phase.tau, phase.alpha_const
        )
        self._alphaN = _alpha_schedule(
            phase.leg_max_iter, phase.alpha, phase.tau, phase.alpha_const
        )

        #: Work tally in lane-iterations: BP iterations executed, summed over
        #: the lanes they ran on, padded lanes included (as `GpuBP`'s).
        self.cost_lane_iters = 0
        #: The same count over real lanes only.
        self.cost_real_lane_iters = 0
        self.cost_shots = 0

        # the disordered legs' gamma range (`_sample_gamma_sched`)
        self._gamma_lo = float(phase.gamma_center - phase.gamma_width / 2.0)
        self._gamma_hi = float(phase.gamma_center + phase.gamma_width / 2.0)
        #: `_sample_gamma_sched`'s draws, by everything a draw reads
        self._gamma_cache: dict[
            tuple[int, int, int, int, float, float, float], Any
        ] = {}
        # the uploads above ran on the null stream, which the non-blocking
        # `self._stream` does not wait for
        cp.cuda.Stream.null.synchronize()

    def enable_soft(self, tables: dict[str, npt.NDArray[Any]]) -> None:
        """
        Sweep this decoder's ladders with the soft-merge kernels from now on
        (`LadderSweepGpu.enable_soft`).

        Before the first batch: a captured graph records the kernels it
        launched.

        Args:
            tables: the soft plan's host arrays (`soft_merge.soft_tables`).

        Raises:
            ValueError: If the decoder has no ladder.

        """
        if self._sweeper is None:
            raise ValueError("a decoder with no ladder has no sweep to make soft")
        self._sweeper.enable_soft(tables)
        # the soft tables' uploads, before `run`'s non-blocking stream reads them
        cp.cuda.Stream.null.synchronize()

    def _smem_check(self) -> int:
        """
        Return the check kernel's dynamic shared memory in bytes.
        """
        return (2 * self.dc_pad + 4 * N_WARPS * BWARP) * 4

    def _get_bundle(self, n_lanes: int) -> _RelayGraphBundle:
        """
        Return width `n_lanes`'s bundle, built on first use (`_graph_cache`).
        """
        if logger.isEnabledFor(logging.DEBUG) and n_lanes in self._graph_cache:
            logger.debug("[relay timing] bundle cache HIT for n_lanes=%s", n_lanes)
        return self._graph_cache.bundle(n_lanes)

    def _drop_width(self, n_lanes: int) -> None:
        """
        Free an evicted width's ladder buffers with its bundle.
        """
        if self._sweeper is not None:
            self._sweeper.drop_batch(n_lanes)

    def _sample_gamma_sched(self, prior_idx: int, n_runs: int) -> cp.ndarray:
        """
        Draw the disordered-gamma schedule on the device: float32 `[n_runs,
        n_mech]`, one row per leg (row 0 unused), broadcast across every shot.

        The seed depends on the prior entry and the leg only, so a shot's relay
        does not depend on where it sits in a batch. The draw is cached per
        key; the rows are only ever copied from.
        """
        key = (
            self.BASE_SEED,
            int(prior_idx),
            int(n_runs),
            self.n,
            self._gamma_lo,
            self._gamma_hi,
            self.strength_step,
        )
        legs = self._gamma_cache.get(key)
        if legs is not None:
            return legs
        legs = cp.empty((n_runs, self.n), dtype=cp.float32)
        for leg in range(1, n_runs):
            seed = (self.BASE_SEED + prior_idx * 100003 + leg * 7919) & 0xFFFFFFFF
            g = (
                np.random.default_rng(seed)
                .uniform(self._gamma_lo, self._gamma_hi, size=self.n)
                .astype(np.float32)
            )
            if self.strength_step:  # on the strengths' grid
                g = round_strength(g, self.strength_step)
            legs[leg] = cp.asarray(g)
        self._gamma_cache[key] = legs
        return legs

    def gamma0_value(self, gamma0: float) -> np.float32:
        """
        Give leg 0's memory strength as the kernels take it: `gamma0`, on the
        strengths' grid when one is set (`strength_step`).
        """
        return np.float32(round_strength(np.float32(gamma0), self.strength_step))

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        time_budget_s: float | None = None,
        *,
        wire_active: ActivityMask | None = None,
        project_obs: bool = False,
    ) -> dict[str, Any]:
        """
        Decode a batch of detector values.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]` per-shot prior (the masking's);
                None for the base prior. Entries >= FROZEN_THR are pinned frozen.
            time_budget_s: wall-clock seconds for this call; once spent, no leg,
                chunk or prior entry starts and shots without a quorum stay
                unconverged.
            wire_active: bool `[n_wire, n_shots]` (`masking.loss_masks`); required
                when `blend_alpha > 0`.
            project_obs: leave the correction on the card; return "obs" only.

        Returns:
            Per shot, leading axis `n_shots`: "converged" bool; "correction"
            uint8 `[n_shots, n_mech]`, None with `project_obs`; "obs" bool
            `[n_shots, n_obs]`, its `L @ correction` mod 2 (on the card, float32
            sums exact below 2^24); "posterior_llr" float32 `[n_shots, n_mech]`,
            frozen at LLR_MAX, or `[n_shots, 0]` without `return_posterior`;
            "best_residual" int32; "best_weight" float64; "n_conv" int32;
            "accept_leg" int32, the leg that brought the quorum (0 for leg 0),
            -1 if not accepted; "config" object, `f"{phase.name}_p{prior_scale}"`
            of the accepting entry, else "NC". With `record_legs`, the first
            `quorum` converged legs: "conv_legs" int32 `[n_shots, quorum]` (-1
            padded), "conv_weights" float32 (inf padded), "conv_obs" bool
            `[n_shots, quorum, n_obs]`.

        Raises:
            ValueError: If `channel_llr` or `wire_active` is misshapen, or
                `wire_active` is missing while the ladder is live.

        """
        det_values = np.asarray(det_values, dtype=np.uint8)
        n_shots = det_values.shape[0]
        if channel_llr is not None:
            channel_llr = np.ascontiguousarray(channel_llr, dtype=np.float32)
            if channel_llr.shape != (n_shots, self.n):
                raise ValueError(
                    f"channel_llr shape {channel_llr.shape} != "
                    f"(n_shots={n_shots}, n={self.n})"
                )

        deadline = (time.time() + time_budget_s) if time_budget_s is not None else None
        if self.blend_alpha > 0.0 and wire_active is None:
            raise ValueError(
                "GpuRelayBP.run() requires wire_active when blend_alpha > 0 (see "
                "masking.loss_masks). Defaulting to all-active would let the "
                "ladder write loss mechanisms whose measurement reported no loss."
            )
        if self.blend_alpha > 0.0:
            assert self.ladder_graph is not None  # blend_alpha is 0 without one
            assert wire_active is not None  # refused above when missing
            rows = self.ladder_graph.num_wires
            if wire_active.shape != (rows, n_shots):
                raise ValueError(
                    f"wire_active shape {wire_active.shape} != expected "
                    f"({rows}, {n_shots})"
                )
        p = run_phase(
            self,
            det_values,
            self.phase,
            self.batch_size,
            channel_llr,
            deadline,
            wire_active=wire_active,
            correction=not project_obs,
        )

        conv = p["converged"]
        config = np.array(["NC"] * n_shots, dtype=object)
        for i in range(n_shots):
            vi = int(p["variant_idx"][i])
            if conv[i] and 0 <= vi < len(self.phase.priors):
                ps = self.phase.priors[vi][0]
                config[i] = f"{self.phase.name}_p{ps}"

        out = {
            "converged": conv,
            "correction": None if project_obs else p["best_corr"],
            "obs": p["obs"] != 0,
            # a frozen mechanism reads LLR_MAX, not the internal PIN_INF
            "posterior_llr": np.where(
                p["best_llr"] == np.float32(PIN_INF), LLR_MAX, p["best_llr"]
            ),
            "best_residual": p["best_res"],
            "best_weight": p["best_weight"],
            "n_conv": p["n_conv"],
            "accept_leg": p["accept_leg"],
            "config": config,
        }
        if self.record_legs:
            out["conv_legs"] = p["conv_legs"]
            out["conv_weights"] = p["conv_weights"]
            out["conv_obs"] = p["conv_obs"] != 0
        return out


__all__ = ["GpuRelayBP", "RelayPhase", "DEFAULT_PHASE"]
