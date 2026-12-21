"""
The GPU BP stage (`GpuBP`): a fixed number of layered BP iterations with the
ladder's loss inference inside them.

A batch decodes as one replay of a CUDA graph bundle captured per batch width
(`bp_graph`; iteration schedule in `bp_schedule`, CUDA in `kernels/cuda/`). Each
iteration runs the ladder sweep (`gpu.kernels.sweep.LadderSweepGpu`), which
rewrites the active loss mechanisms' priors from the check-side evidence, then
the K layers in turn: each updates its checks (min-sum, sum-product, or the
hybrid: sum-product for the first `hybrid_sp_iters` iterations) and re-syncs the
variables those checks touch. Capture sets `posterior = prior`, so iteration 0
sweeps on priors alone (`lam_chk = 0`), as the CPU kernel does. A shot is
converged if and only if its final hard decision reproduces its detector values.

Numbered notes, cited by number in error messages:

10. Early exit (`exit_every = E > 0`, a multiple of `latch_every`): a bundle is
    captured in pieces of at most E iterations, and `run` skips to the final check
    once all lanes latched. Posteriors keep moving, so it refuses `return_posterior`.
12. Checkpoints (`run(checkpoints=True)`, for `deploy/bp_comparison.py`). Needs
    the pieces of note 10 and `obs_matrix`; records the current and the latched
    decision after every piece, with the launches of a run without the flag.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.contract import LADDER_MAX_OUT
from alg_decoder.gpu import bp_schedule
from alg_decoder.gpu.bp_graph import BPGraphs
from alg_decoder.gpu.kernels.common import (
    BWARP,
    LATCH_ROWS,
    LLR_MAX,
    N_WARPS,
    PIN_INF,
    GraphBundleCache,
    build_arrays,
    check_sign_cache,
    compute_degree_padding,
    layer_touched_vars,
    schedule_order,
    var_warps,
)
from alg_decoder.gpu.kernels.sources import BP_BASE, BP_LATCH, bp_source
from alg_decoder.loss.graph import graph_of
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    cp = None
    _CUPY_AVAILABLE = False

logger = logging.getLogger(__name__)

#: Open lanes move (`compact`) on a card of at least this much memory, unless
#: `QEC_BP_LANE_MOVE` says otherwise (`lane_move`). A stage that moves lanes
#: holds every power-of-two width from a warp up, about twice the graphs.
LANE_MOVE_MEMORY = 40 * 2**30
#: Widths a BP stage caches (LRU) beside the ones it always holds: its two
#: padded widths, `pad_small` and `pad_to`. The power-of-two widths open lanes
#: move to (`compact`) are not counted here.
_GRAPH_CACHE_MAX = 2
#: Past this many captured kernel nodes (`graph_nodes`) a BP stage caches one
#: width, since each node costs device memory and two graphs of a long run can
#: fill the card. Caching only; results are unchanged.
GRAPH_NODES_ONE_WIDTH = 80_000


def graph_nodes(K: int, n_iters: int) -> int:
    """
    Count the kernel nodes a BP bundle's batched graph records: a check kernel
    and a variable re-sync per layer per iteration (the ladder, latch and
    final-check launches are few beside them).

    Args:
        K: number of layers.
        n_iters: captured iterations; with segment replay (`graph_segment`) pass
            `GpuBP.captured_iters`, not the iterations run.

    Returns:
        `2 * K * n_iters`.

    """
    return 2 * int(K) * int(n_iters)


def lane_move(total_memory: int | None = None) -> bool:
    """
    Choose whether an exiting BP call's open lanes move to a narrower bundle
    (`GpuBP`'s `compact`): on a card with room for the bundles a move keeps.

    Args:
        total_memory: the card's memory in bytes; None: this process's card.

    Returns:
        `QEC_BP_LANE_MOVE` ("1" or "0") if set, else whether the card has
        `LANE_MOVE_MEMORY`.

    Raises:
        ValueError: If `QEC_BP_LANE_MOVE` is set to anything else.

    """
    env = os.environ.get("QEC_BP_LANE_MOVE")
    if env:
        if env not in ("0", "1"):
            raise ValueError(f"QEC_BP_LANE_MOVE must be 0 or 1; got {env!r}")
        return env == "1"
    if total_memory is None:
        total_memory = cp.cuda.Device().mem_info[1]
    return int(total_memory) >= LANE_MOVE_MEMORY


# The decoder's defaults. A `gpu_bp` stage states every value in its config
# (`stages.gpu.BpKnobs`).
DEFAULT_ALGORITHM = "hybrid"
DEFAULT_HYBRID_SP_ITERS = 5
DEFAULT_N_ITERS = 10
DEFAULT_ALPHA_MAX = 0.95
DEFAULT_ALPHA_TAU = 4.0
DEFAULT_K = 224


class GpuBP(BPGraphs):
    """
    BP on one DEM check matrix `H` and base prior `channel_llr`: `n_iters`
    layered iterations over `K` layers, the ladder sweep of `ladder_ctx` in
    every `ladder_every`-th (none at `blend_alpha` 0), one CUDA graph bundle per
    batch width.

    A check may have up to N_WARPS * 128 = 4096 edges (`common.check_sign_cache`
    refuses more); N_WARPS cannot grow, as BWARP * N_WARPS is CUDA's 1024
    threads per block.

    Args:
        H: DEM check matrix `[n_det, n_mech]`, in any sparse format or dense.
        channel_llr: float32 `[n_mech]`, the base prior when `run` gets none.
        dc_pad: padded check degree (`compute_degree_padding`).
        dv_pad: padded variable degree.
        algorithm: "min_sum", "sum_product" or "hybrid".
        hybrid_sp_iters: the hybrid's sum-product iterations.
        n_iters: BP iterations per run.
        alpha_max: the limit of the check update's scale (`bp_schedule.alpha_ramp`).
        alpha_tau: the ramp's time constant, in iterations.
        K: number of layers.
        offset: the min-sum update's offset.
        return_posterior: whether `run` returns the posteriors.
        verbose: log the decoder's shape at construction.
        ladder_ctx: the sweep's `loss.graph.FactorGraph`, or a `DemContext`;
            required (lossless: `lossless_context(H, L, priors)`, `blend_alpha` 0).
        blend_alpha: weight of the inferred loss prior; 0 emits no ladder work.
        ladder_every: the ladder sweeps every `ladder_every`-th iteration.
        latch_every: k > 0: after every k-th iteration a lane whose decision
            reproduces its detector values keeps it and returns converged; 0 off.
        check_order: 0 the identity, -1 reversed, a seed > 0 random, -2 - s the
            colored layers of seed s (`common.schedule_order`).
        remove_frozen: pin frozen mechanisms at PIN_INF, an exact removal from H.
        graph_segment: S > 0 replays one captured S-iteration segment, bit-exact.
        exit_every: note 10; 0 for off.
        compact: move an exiting call's open lanes to narrower bundles, bit-exact;
            None: by the card (`lane_move`).
        pad_to: run calls of fewer shots at this width, padded with copies of
            lane 0; 0 off.
        pad_small: the narrower width calls of at most this many shots run at.
        obs_matrix: observable matrix `[n_obs, n_mech]`, for `project_obs`.

    Raises:
        RuntimeError: If cupy is missing or the check kernel needs more shared
            memory than the device allows.
        ValueError: If a knob is out of range, knobs conflict, or `ladder_ctx`
            is missing or does not match `H`.

    """

    def __init__(
        self,
        H: sp.spmatrix | npt.NDArray[np.generic],
        channel_llr: npt.ArrayLike,
        *,
        dc_pad: int,
        dv_pad: int,
        algorithm: str = DEFAULT_ALGORITHM,
        hybrid_sp_iters: int = DEFAULT_HYBRID_SP_ITERS,
        n_iters: int = DEFAULT_N_ITERS,
        alpha_max: float = DEFAULT_ALPHA_MAX,
        alpha_tau: float = DEFAULT_ALPHA_TAU,
        K: int = DEFAULT_K,
        offset: float = 0.0,
        return_posterior: bool = False,
        verbose: bool = True,
        # the ladder's arguments
        ladder_ctx: FactorGraph | DemContext | None = None,
        blend_alpha: float = 1.0,
        ladder_every: int = 1,
        latch_every: int = 0,
        check_order: int = 0,
        remove_frozen: bool = False,
        graph_segment: int = 0,
        exit_every: int = 0,
        pad_to: int = 0,
        pad_small: int = 0,
        obs_matrix: sp.spmatrix | npt.NDArray[np.generic] | None = None,
        compact: bool | None = None,
    ) -> None:
        if not _CUPY_AVAILABLE:
            raise RuntimeError(
                "cupy is required for GpuBP: install the package with "
                "its cupy extra (`pip install -e '.[cupy]'`) on a CUDA machine."
            )
        if algorithm not in ("min_sum", "sum_product", "hybrid"):
            raise ValueError(
                "algorithm must be 'min_sum', 'sum_product', or 'hybrid'; "
                f"got {algorithm!r}"
            )
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1; got {n_iters}")
        if latch_every < 0:
            raise ValueError(f"latch_every must be >= 0; got {latch_every}")
        if graph_segment < 0:
            raise ValueError(f"graph_segment must be >= 0; got {graph_segment}")
        if exit_every and (
            exit_every < 0 or not latch_every or exit_every % latch_every
        ):
            raise ValueError(
                f"exit_every={exit_every} needs a latched BP stage (latch_every > 0) "
                f"and a multiple of latch_every={latch_every} (note 10)"
            )
        if exit_every and return_posterior:
            raise ValueError(
                "exit_every skips iterations that move the posteriors; it cannot "
                "return them (note 10)"
            )

        #: 0 = off; k > 0 = latch every k-th iteration.
        self.latch_every = int(latch_every)
        self.n_iters = int(n_iters)
        #: the check update's scale per iteration (`bp_schedule.alpha_ramp`)
        self.alpha = bp_schedule.alpha_ramp(self.n_iters, alpha_max, alpha_tau)

        #: Work tally in lane-iterations: BP iterations executed, summed over
        #: the lanes they ran on (padding included; `cost_real_lane_iters`
        #: excludes it).
        self.cost_lane_iters = 0
        self.cost_real_lane_iters = 0
        self.cost_shots = 0
        self.K = int(K)
        self.algorithm = algorithm
        self.hybrid_sp_iters = int(hybrid_sp_iters)
        self.offset = float(offset)
        self.return_posterior = bool(return_posterior)
        #: Pin frozen mechanisms at PIN_INF (exact removal), not LLR_MAX.
        self.remove_frozen = bool(remove_frozen)

        arr = build_arrays(H, dc_pad, dv_pad)
        self.m = arr["m"]
        self.n = arr["n"]
        self.E = arr["nnz"]
        self.dc_pad = arr["dc_pad"]
        self.dv_pad = arr["dv_pad"]
        self.dc_real = arr["dc_real"]
        self.dv_real = arr["dv_real"]

        check_sign_cache(self.dc_pad)  # before any upload

        self.channel_llr = np.ascontiguousarray(channel_llr, dtype=np.float32)
        self._channel_llr_d = cp.asarray(self.channel_llr)

        self.c2e_d = cp.asarray(arr["c2e"])
        self.c_neigh_padded_d = cp.asarray(arr["c_neigh_padded"])
        self.v2e_d = cp.asarray(arr["v2e"])
        self._c_neighbors_d = cp.asarray(arr["c_neighbors"])
        self._c_valid_d = cp.asarray(arr["c_valid"])

        self.c_degrees_d = cp.asarray(arr["c_degrees"])

        # Layer k holds checks order[ls:le].
        self.check_order = int(check_order)
        order = schedule_order(arr["csr"], self.K, self.check_order)

        flat, offsets = layer_touched_vars(arr["csr"], self.K, order)
        self.touched_flat_d = cp.asarray(flat)
        self.touched_offsets = offsets

        self.check_order_d = (
            cp.arange(self.m, dtype=cp.int32) if order is None else cp.asarray(order)
        )

        self._mod = cp.RawModule(code=BP_BASE)
        self._resid = self._mod.get_function("residual_count")
        self._zero_f32 = self._mod.get_function("zero_buffer_f32")
        self._zero_i32 = self._mod.get_function("zero_buffer_i32")
        self._hard_decision = self._mod.get_function("hard_decision")
        if self.latch_every:
            self._latch_mod = cp.RawModule(code=BP_LATCH)
            self._latch_copy = self._latch_mod.get_function("latch_copy")
            self._latch_rows = LATCH_ROWS
            self._latch_flag = self._latch_mod.get_function("latch_flag")
            self._latch_merge = self._latch_mod.get_function("latch_merge")

        # with remove_frozen the sum-product check reads a message above 1e19
        # as the pin and drops its term
        src = bp_source(
            self.dc_pad,
            self.dv_pad,
            frozen_thr=FROZEN_THR,
            remove_frozen=self.remove_frozen,
        )
        self._tmod = cp.RawModule(code=src)
        self._lcompute_ms = self._tmod.get_function("layered_check_compute_inplace")
        self._lcompute_sp = self._tmod.get_function("sum_product_check_compute_inplace")

        self._lresync_sub = self._tmod.get_function("layered_var_resync_subset_mw")
        self._lresync_vw = self._tmod.get_function("layered_var_resync_subset_vw")
        #: Warps of one variable each per re-sync block (`common.var_warps`);
        #: 0: one variable a block, its lanes across the block's warps.
        self._resync_warps = w if (w := var_warps()) > 1 else 0

        smem_ms = self._smem_check_for("min_sum")
        smem_sp = self._smem_check_for("sum_product")
        smem_max = max(smem_ms, smem_sp)
        if smem_max > 48 * 1024:
            cap = int(
                cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlockOptin", 0)
            )
            if cap and smem_max > cap:
                raise RuntimeError(
                    f"check kernel needs {smem_max} B of dynamic shmem but device "
                    f"opt-in cap is {cap} B (dc_pad={self.dc_pad}, BWARP={BWARP}, "
                    f"N_WARPS={N_WARPS})."
                )
            if smem_ms > 48 * 1024:
                self._lcompute_ms.max_dynamic_shared_size_bytes = smem_ms
            if smem_sp > 48 * 1024:
                self._lcompute_sp.max_dynamic_shared_size_bytes = smem_sp

        if ladder_ctx is None:
            raise ValueError(
                "GpuBP requires ladder_ctx (a factor graph, or a context to build "
                "it from); for a lossless graph pass "
                "`lossless_context(H, L, priors)` and decode at blend_alpha 0, "
                "rather than decode loss data with no loss inference."
            )
        from alg_decoder.gpu.kernels.sweep import LadderSweepGpu

        graph = graph_of(ladder_ctx)
        if graph.num_mech != self.n:
            raise ValueError(
                f"the ladder's graph has num_mech={graph.num_mech} != H columns "
                f"{self.n}; the DEM and H must be the same graph"
            )
        #: the factor graph the sweep runs (`loss.graph.FactorGraph`)
        self.ladder_graph = graph
        self.blend_alpha = float(blend_alpha)
        self.ladder_every = max(1, int(ladder_every))
        # max_out below FROZEN_THR: no prior the ladder writes reads as frozen
        self._sweeper = LadderSweepGpu(
            graph,
            blend_alpha=self.blend_alpha,
            max_out=LADDER_MAX_OUT,
            frozen_thr=FROZEN_THR,
        )
        # the loss block, the only variables the ladder writes: re-synced after
        # each sweep so the rewritten priors reach `posterior` in that iteration
        self._loss_mechs_d = cp.arange(
            int(graph.num_mech_pauli), self.n, dtype=cp.int32
        )
        self._n_loss_mechs = int(self._loss_mechs_d.size)

        #: Segment length; 0 = one graph of every iteration.
        self.graph_segment = int(graph_segment)
        #: what every iteration launches (`bp_schedule.IterStep`)
        self.steps = bp_schedule.iter_steps(
            self.alpha,
            algorithm=self.algorithm,
            hybrid_sp_iters=self.hybrid_sp_iters,
            ladder_every=self.ladder_every if self.blend_alpha > 0.0 else 0,
            latch_every=self.latch_every,
        )
        self.segment_plan = bp_schedule.segment_plan(self.steps, self.graph_segment)
        #: Note 10: exit cadence; 0 = run every iteration.
        self.exit_every = int(exit_every)
        #: Padded widths; 0 = every call at its own width.
        self.pad_to = int(pad_to)
        self.pad_small = int(pad_small)
        #: The observable matrix `[n_obs, n]`, uploaded at the first projecting
        #: call.
        self._obs_h = None if obs_matrix is None else sp.csr_matrix(obs_matrix)
        self._obs_d: Any = None

        # One bundle per width, bounded: two (the padded widths), or one past
        # GRAPH_NODES_ONE_WIDTH nodes; plus, where open lanes move, every
        # power-of-two width from one warp up.
        one_width = graph_nodes(self.K, self.captured_iters) > GRAPH_NODES_ONE_WIDTH
        #: An exiting call's open lanes move to a narrower bundle.
        able = bool(self.exit_every) and not one_width
        self.compact = able and (lane_move() if compact is None else bool(compact))
        self._graph_cache = GraphBundleCache(
            self._build_graph,
            keep=lambda n_lanes: (
                self.compact and n_lanes >= BWARP and not n_lanes & (n_lanes - 1)
            ),
            others=lambda: 1 if one_width else _GRAPH_CACHE_MAX,
            drop=lambda n_lanes: self._sweeper.drop_batch(n_lanes),
        )

        if verbose:
            if self.alpha.std() < 1e-6:
                alpha_str = f"alpha={float(self.alpha[0]):.3f}"
            else:
                alpha_str = f"alpha=[{self.alpha[0]:.3f}..{self.alpha[-1]:.3f}]"
            logger.info(
                "[BP] algorithm=%s schedule=layered n_iters=%s %s K=%s",
                self.algorithm,
                self.n_iters,
                alpha_str,
                self.K,
            )
            logger.info(
                "[BP] H=%sx%s nnz=%s dc_real=%s dv_real=%s dc_pad=%s dv_pad=%s",
                self.m,
                self.n,
                self.E,
                self.dc_real,
                self.dv_real,
                self.dc_pad,
                self.dv_pad,
            )

    def enable_soft(self, tables: dict[str, npt.NDArray[Any]]) -> None:
        """
        Sweep this decoder's ladders with the soft-merge kernels from now on
        (`LadderSweepGpu.enable_soft`).

        Before the first batch: a captured graph records the kernels it
        launched.

        Args:
            tables: the soft plan's host arrays (`soft_merge.soft_tables`).

        """
        self._sweeper.enable_soft(tables)

    def _smem_check_for(self, algo: str) -> int:
        """
        Return the check kernel's dynamic shared memory in bytes, for
        "min_sum" or "sum_product".
        """
        n_partials = 2 if algo == "sum_product" else 4
        return (2 * self.dc_pad + n_partials * N_WARPS * BWARP) * 4

    def _smem_resync(self) -> int:
        """
        Return the re-sync kernel's dynamic shared memory in bytes.
        """
        return self.dv_pad * 4

    # Graph capture.

    @property
    def captured_iters(self) -> int:
        """
        The iterations a bundle's graphs hold, a replayed segment once.
        """
        return bp_schedule.captured_iters(self.n_iters, self.segment_plan)

    def _launch_with_checkpoints(
        self, bundle: Any, n_real: int
    ) -> tuple[int, list[dict[str, Any]]]:
        """
        Launch every piece in order, then the final check, and record the
        decision after each piece (note 12).

        Args:
            bundle: the bundle `run` launches, captured in pieces (note 10).
            n_real: the call's real lanes.

        Returns:
            The iterations run, and one dict per piece that ran iterations:
            "iters" (iterations done), "snapshot_converged" bool `[n_real]`
            and "snapshot_obs" bool `[n_real, n_obs]` (the current hard
            decision), "latched_converged" and "latched_obs" (the first decision
            that reproduced the detector values, else the current one).

        """
        assert bundle.pieces is not None and bundle.latched is not None
        n_lanes = bundle.n_lanes
        gy = (n_lanes + BWARP - 1) // BWARP
        res_grid = (n_lanes + 255) // 256
        snapshot_residual = cp.zeros((n_lanes,), dtype=cp.int32)

        checkpoint_list = []
        done = 0
        for graph, replays, its in bundle.pieces:
            for _ in range(replays):
                graph.launch()
                done += its
                if its == 0:  # the first piece may hold only the capture's start
                    continue

                # The snapshot: count each lane's unsatisfied checks under its
                # current hard decision, with the kernel the latch uses.
                self._zero_i32(
                    (res_grid,), (256,), (snapshot_residual, np.int64(n_lanes))
                )
                self._resid(
                    (self.m, gy),
                    (BWARP,),
                    (
                        bundle.posterior,
                        self._c_neighbors_d,
                        self._c_valid_d,
                        bundle.det_values,
                        np.int32(n_lanes),
                        np.int32(self.m),
                        np.int32(self.n),
                        np.int32(self.dc_real),
                        snapshot_residual,
                        bundle.unsat,
                    ),
                )
                snapshot_converged = snapshot_residual[:n_real] == 0
                snapshot_corr = (bundle.posterior[:, :n_real] < 0).astype(cp.uint8)

                # The latched decision: a lane that latched at an earlier
                # check keeps its first correction; any other lane has the
                # snapshot.
                latched = bundle.latched[:n_real] != 0
                latched_corr = cp.where(
                    latched[None, :], bundle.latch_corr[:, :n_real], snapshot_corr
                )
                latched_converged = latched | snapshot_converged

                checkpoint_list.append(
                    {
                        "iters": done,
                        "snapshot_converged": cp.asnumpy(snapshot_converged),
                        "snapshot_obs": self._observables(snapshot_corr),
                        "latched_converged": cp.asnumpy(latched_converged),
                        "latched_obs": self._observables(latched_corr),
                    }
                )
        bundle.finish.launch()
        return done, checkpoint_list

    def _observables(self, corr_d: Any) -> npt.NDArray[np.bool_]:
        """
        Project corrections onto the observables on the device (note 12).

        Args:
            corr_d: uint8 `[n_mech, n_lanes]` on the device.

        Returns:
            bool `[n_lanes, n_obs]`, `L @ correction` mod 2.

        """
        if self._obs_d is None:
            import cupyx.scipy.sparse as cpsp

            assert self._obs_h is not None  # run refuses checkpoints without it
            self._obs_d = cpsp.csr_matrix(self._obs_h.astype(np.float32))
        counts = cp.asnumpy(self._obs_d @ corr_d.astype(cp.float32))
        return np.ascontiguousarray((counts.astype(np.int64) % 2).T != 0)

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        *,
        wire_active: npt.ArrayLike | None = None,
        project_obs: bool = False,
        checkpoints: bool = False,
        device_correction: bool = False,
    ) -> dict[str, Any]:
        """
        Decode a batch of detector values.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]` per-shot prior, host or cupy;
                None for the base prior. Entries >= FROZEN_THR are pinned frozen.
            wire_active: bool `[n_wire, n_shots]` (`masking.loss_masks`), uploaded
                before replay; required when `blend_alpha > 0`.
            project_obs: return the observables `L @ correction`, computed on the
                device (float32 sums, exact below 2^24), instead of the correction.
            checkpoints: record the decision after every piece (note 12).
            device_correction: return the correction as a C-contiguous cupy copy.

        Returns:
            "converged" bool `[n_shots]`; "correction" uint8 `[n_shots, n_mech]`
            (None with `project_obs`); "best_residual" int32 `[n_shots]`;
            "n_iters_used" int; "posterior_llr" float32 `[n_shots, n_mech]`, or
            `[n_shots, 0]` without `return_posterior`; with `project_obs`, "obs"
            bool `[n_shots, n_obs]`; with `checkpoints`, "checkpoints"
            (`_launch_with_checkpoints`).

        Raises:
            ValueError: If an input's shape or the flags do not fit the decoder.

        """
        if project_obs and device_correction:
            raise ValueError("project_obs returns no correction: no device_correction")
        if project_obs and self._obs_h is None:
            raise ValueError("project_obs needs the decoder built with obs_matrix")
        if checkpoints and (not self.exit_every or self._obs_h is None):
            raise ValueError(
                "checkpoints (note 12) needs the decoder built with latch_every, "
                "exit_every and obs_matrix"
            )
        det_values = np.asarray(det_values, dtype=np.uint8)
        n_real = det_values.shape[0]
        if det_values.shape[1] != self.m:
            raise ValueError(
                f"det_values shape {det_values.shape} != (n_shots={n_real}, m={self.m})"
            )
        if n_real == 0:  # no lane to run, and no width-0 bundle to capture
            empty: dict[str, Any] = {
                "converged": np.zeros(0, dtype=bool),
                "correction": None,
                "best_residual": np.zeros(0, dtype=np.int32),
                "n_iters_used": 0,
                "posterior_llr": np.empty(
                    (0, self.n if self.return_posterior else 0), dtype=np.float32
                ),
            }
            if project_obs:
                assert self._obs_h is not None  # refused above without it
                empty["obs"] = np.zeros((0, self._obs_h.shape[0]), dtype=bool)
            elif device_correction:
                empty["correction"] = cp.zeros((0, self.n), dtype=cp.uint8)
            else:
                empty["correction"] = np.zeros((0, self.n), dtype=np.uint8)
            return empty
        # the lanes past n_real are copies of lane 0
        if 0 < n_real <= self.pad_small:
            n_lanes = self.pad_small
        elif 0 < n_real < self.pad_to:
            n_lanes = self.pad_to
        else:
            n_lanes = n_real

        bundle = self._graph_cache.bundle(n_lanes)

        det_values_d = cp.asarray(np.ascontiguousarray(det_values))
        bundle.det_values[:, :n_real] = det_values_d.T
        bundle.det_values[:, n_real:] = det_values_d[:1].T

        if channel_llr is None:
            bundle.channel_batch[...] = self._channel_llr_d[:, None]
        else:
            if isinstance(channel_llr, cp.ndarray):  # already on the card
                llr_d = channel_llr.astype(cp.float32, copy=False)
            else:
                llr_d = cp.asarray(np.ascontiguousarray(channel_llr, dtype=np.float32))
            if llr_d.shape != (n_real, self.n):
                raise ValueError(
                    f"channel_llr shape {llr_d.shape} != (n_shots={n_real}, n={self.n})"
                )
            bundle.channel_batch[:, :n_real] = llr_d.T
            bundle.channel_batch[:, n_real:] = llr_d[:1].T

        # at blend_alpha 0 the graph holds no ladder work, so no mask is needed
        if self.blend_alpha > 0.0:
            if wire_active is None:
                raise ValueError(
                    "GpuBP.run() requires wire_active whenever blend_alpha > 0 "
                    "(see masking.loss_masks). Defaulting it to all-active would "
                    "let the ladder write loss mechanisms for measurements that "
                    "reported no loss."
                )
            wa = np.ascontiguousarray(wire_active, dtype=np.uint8)
            expected = (self.ladder_graph.num_wires, n_real)
            if wa.shape != expected:
                raise ValueError(
                    f"wire_active of shape {wa.shape} != expected {expected}"
                )
            if n_lanes > n_real:
                pad = np.zeros(n_lanes - n_real, dtype=np.int64)
                wa = np.concatenate([wa, wa[:, pad]], axis=1)
            self._sweeper.set_active(wa, n_lanes)

        iters_run = self.n_iters
        lane_iters, real_iters = n_lanes * iters_run, n_real * iters_run
        checkpoint_list: list[dict[str, Any]] = []
        if checkpoints:  # note 12
            iters_run, checkpoint_list = self._launch_with_checkpoints(bundle, n_real)
        elif bundle.pieces is not None:  # note 10
            iters_run, lane_iters, real_iters = self._launch_until_latched(
                bundle, n_real
            )
        elif bundle.segments is None:
            bundle.graph.launch()
        else:  # segment replay
            for graph, replays in bundle.segments:
                for _ in range(replays):
                    graph.launch()
        cp.cuda.Stream.null.synchronize()
        self.cost_lane_iters += int(lane_iters)
        self.cost_real_lane_iters += int(real_iters)
        self.cost_shots += int(n_real)

        residual_h = cp.asnumpy(bundle.residual[:n_real])
        converged = residual_h == 0

        out: dict[str, Any] = {
            "converged": converged,
            "correction": None,
            "best_residual": residual_h,
            "n_iters_used": iters_run,
        }
        if checkpoints:  # note 12
            out["checkpoints"] = checkpoint_list
        corr_d = bundle.correction[:, :n_real]
        if project_obs:
            if self._obs_d is None:
                import cupyx.scipy.sparse as cpsp

                assert self._obs_h is not None  # refused above without it
                self._obs_d = cpsp.csr_matrix(self._obs_h.astype(np.float32))
            counts = cp.asnumpy(self._obs_d @ corr_d.astype(cp.float32))
            out["obs"] = np.ascontiguousarray((counts.astype(np.int64) % 2).T != 0)
        elif device_correction:  # a copy: the bundle's buffer is the next call's
            out["correction"] = cp.array(corr_d.T, dtype=cp.uint8, order="C")
        else:
            out["correction"] = cp.asnumpy(cp.ascontiguousarray(corr_d.T))
        if self.return_posterior:
            # a frozen mechanism reads LLR_MAX, not the internal PIN_INF
            post = cp.asnumpy(cp.ascontiguousarray(bundle.posterior[:, :n_real].T))
            out["posterior_llr"] = np.where(post == np.float32(PIN_INF), LLR_MAX, post)
        else:
            out["posterior_llr"] = np.empty((n_real, 0), dtype=np.float32)
        return out


__all__ = [
    "GRAPH_NODES_ONE_WIDTH",
    "LANE_MOVE_MEMORY",
    "GpuBP",
    "compute_degree_padding",
    "graph_nodes",
    "lane_move",
]
