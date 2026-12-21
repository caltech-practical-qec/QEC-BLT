"""
The CUDA graphs a BP stage captures per batch width (`BPGraphs`, mixed into
`GpuBP`): one BP solve's launches (ladder sweep, check updates, re-syncs), the
latch's, a bundle's graphs captured whole, in segments or in pieces for the
early exit, and the lane move.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.gpu import bp_schedule
from alg_decoder.gpu.kernels.common import (
    BWARP,
    N_WARPS,
    capture,
    layer_ranges,
)

if TYPE_CHECKING:
    from alg_decoder.gpu.bp_schedule import IterStep, SegmentPlan
    from alg_decoder.gpu.kernels.common import GraphBundleCache
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu

try:
    import cupy as cp
except ImportError:
    cp = None


#: Warps per block of the one-variable-a-block re-sync
#: (`layered_var_resync_subset_mw`, used where `common.var_warps` is 1).
_VAR_NWY = 4


@dataclass
class _BPGraphBundle:
    """
    One batch width's device buffers and the graphs captured on them.

    Buffers are lane-minor (column `b` is lane `b`); the latch's are None
    unless `latch_every`.

    Attributes:
        graph: the whole run's graph; None when captured in segments or pieces.
        det_values: uint8 `[n_det, n_lanes]`, the detector values.
        prior: float32 `[n_mech, n_lanes]`, the prior the ladder rewrites.
        channel_batch: float32 `[n_mech, n_lanes]`, each lane's prior from `run`.
        c2v: float32 `[nnz + 1, n_lanes]`, the check-to-variable messages.
        posterior: float32 `[n_mech, n_lanes]`.
        residual: int32 `[n_lanes]`, each lane's unsatisfied checks.
        unsat: uint8 `[n_det, n_lanes]`, 1 where a check is unsatisfied.
        correction: uint8 `[n_mech, n_lanes]`, the hard decision.
        n_lanes: batch width.
        latched: int32 `[n_lanes]`, nonzero once a lane latched.
        latch_corr: uint8 `[n_mech, n_lanes]`, a latched lane's correction.
        segments: `[(graph, replays)]`, launched in order in place of `graph`.
        pieces: `[(graph, replays, iterations)]` for `exit_every`, then `finish`.
        finish: the final check's graph with `pieces`.

    """

    graph: Any
    det_values: cp.ndarray
    prior: cp.ndarray
    channel_batch: cp.ndarray
    c2v: cp.ndarray
    posterior: cp.ndarray
    residual: cp.ndarray
    unsat: cp.ndarray
    correction: cp.ndarray
    n_lanes: int
    latched: cp.ndarray | None = None
    latch_corr: cp.ndarray | None = None
    segments: list[tuple[Any, int]] | None = None
    pieces: list[tuple[Any, int, int]] | None = None
    finish: Any = None


class BPGraphs:
    """
    A BP stage's graph capture, as methods over the state `GpuBP.__init__`
    sets (declared below; device arrays and kernels are cupy objects).
    """

    m: int
    n: int
    E: int
    K: int
    n_iters: int
    offset: float
    dv_pad: int
    dc_real: int
    latch_every: int
    exit_every: int
    compact: bool
    blend_alpha: float
    _graph_cache: GraphBundleCache[_BPGraphBundle]
    steps: list[IterStep]
    segment_plan: SegmentPlan | None
    touched_offsets: npt.NDArray[np.int32]
    c2e_d: Any
    c_neigh_padded_d: Any
    check_order_d: Any
    c_degrees_d: Any
    v2e_d: Any
    touched_flat_d: Any
    _c_neighbors_d: Any
    _c_valid_d: Any
    _loss_mechs_d: Any
    _n_loss_mechs: int
    _sweeper: LadderSweepGpu
    _lcompute_ms: Any
    _lcompute_sp: Any
    _lresync_sub: Any
    _lresync_vw: Any
    _resync_warps: int
    _resid: Any
    _zero_f32: Any
    _zero_i32: Any
    _hard_decision: Any
    _latch_copy: Any
    _latch_rows: int
    _latch_flag: Any
    _latch_merge: Any
    _smem_resync: Callable[[], int]
    _smem_check_for: Callable[[str], int]

    def _emit_one_bp_solve(
        self, bundle: _BPGraphBundle, n_lanes: int, its: range | None = None
    ) -> None:
        """
        Record iterations `its` (default: every one) onto the current stream.
        """
        m, n, E = self.m, self.n, self.E
        gy = (n_lanes + BWARP - 1) // BWARP
        check_block = (BWARP, N_WARPS)
        for it in range(self.n_iters) if its is None else its:
            step = self.steps[it]

            # The ladder derives `lam_chk = clip(posterior - prior)`; the loss
            # re-sync brings its rewritten priors to `posterior` before the
            # layers. At blend_alpha 0 neither is emitted: plain BP, bit for bit.
            if step.sweep:
                self._sweeper.emit(bundle.prior, bundle.posterior, n_lanes)
                if self._n_loss_mechs:  # a zero-sized grid is not launchable
                    self._emit_resync(
                        bundle, self._loss_mechs_d, self._n_loss_mechs, n_lanes
                    )

            if step.sum_product:
                cur_kernel = self._lcompute_sp
                cur_smem = self._smem_check_for("sum_product")
            else:
                cur_kernel = self._lcompute_ms
                cur_smem = self._smem_check_for("min_sum")

            offsets = self.touched_offsets
            for k_layer, (ls, le) in enumerate(layer_ranges(m, self.K)):
                cur_kernel(
                    (le - ls, gy),
                    check_block,
                    (
                        self.c2e_d,
                        self.c_neigh_padded_d,
                        self.check_order_d,
                        self.c_degrees_d,
                        bundle.det_values,
                        np.float32(step.alpha),
                        np.float32(self.offset),
                        np.int32(n_lanes),
                        np.int32(m),
                        np.int32(n),
                        np.int32(E),
                        np.int32(ls),
                        bundle.posterior,
                        bundle.c2v,
                    ),
                    shared_mem=cur_smem,
                )
                off0 = int(offsets[k_layer])
                off1 = int(offsets[k_layer + 1])
                n_layer = off1 - off0
                if n_layer == 0:
                    continue
                subset_view = self.touched_flat_d[off0:off1]
                self._emit_resync(bundle, subset_view, n_layer, n_lanes)

            # the last iteration's check is the final one, merged in
            # `_build_graph`
            if step.latch:
                self._emit_latch(bundle, n_lanes)

    def _emit_resync(
        self, bundle: _BPGraphBundle, subset_d: Any, n_sub: int, n_lanes: int
    ) -> None:
        """
        Record the re-sync of the `n_sub` variables `subset_d`: each one's
        posterior, its prior plus every incoming message.
        """
        args = (
            bundle.c2v,
            self.v2e_d,
            bundle.prior,
            subset_d,
            np.int32(n_lanes),
            np.int32(n_sub),
            np.int32(self.E),
            np.int32(self.dv_pad),
            bundle.posterior,
        )
        w = self._resync_warps
        if w:  # one variable a warp, w of them a block
            gy = (n_lanes + BWARP - 1) // BWARP
            self._lresync_vw((-(-n_sub // w), gy), (BWARP, w), args)
            return
        lanes = BWARP * _VAR_NWY  # one variable a block
        self._lresync_sub(
            (n_sub, (n_lanes + lanes - 1) // lanes),
            (BWARP, _VAR_NWY),
            args,
            shared_mem=self._smem_resync(),
        )

    def _emit_latch(self, bundle: _BPGraphBundle, n_lanes: int) -> None:
        """
        Record the latch: lanes whose current hard decision
        reproduces the detector values and have not latched yet copy it to
        `latch_corr` and latch.
        """
        m, n = self.m, self.n
        gy = (n_lanes + BWARP - 1) // BWARP
        res_grid = (n_lanes + 255) // 256
        self._zero_i32((res_grid,), (256,), (bundle.residual, np.int64(n_lanes)))
        self._resid(
            (m, gy),
            (BWARP,),
            (
                bundle.posterior,
                self._c_neighbors_d,
                self._c_valid_d,
                bundle.det_values,
                np.int32(n_lanes),
                np.int32(m),
                np.int32(n),
                np.int32(self.dc_real),
                bundle.residual,
                bundle.unsat,
            ),
        )
        rows = self._latch_rows
        self._latch_copy(
            (-(-n // rows), gy),
            (BWARP,),
            (
                bundle.posterior,
                bundle.residual,
                bundle.latched,
                np.int32(n_lanes),
                np.int32(n),
                np.int32(rows),
                bundle.latch_corr,
            ),
        )
        self._latch_flag(
            (res_grid,), (256,), (bundle.residual, bundle.latched, np.int32(n_lanes))
        )

    #: The BP kernels index `c2v` and `posterior` as `e * n_lanes + b` in int32
    #: (the relay kernels use `long long`). Past 2^31 the offset wraps and
    #: silently corrupts memory, so wider batches are refused; a 64-bit index
    #: would cost an op in the hottest loop.
    _INDEX_LIMIT = 2**31 - 1

    def _check_index_range(self, n_lanes: int) -> None:
        """
        Refuse a width whose `e * n_lanes + b` would wrap the kernels' int32
        index (`_INDEX_LIMIT`).

        Raises:
            ValueError: If `max(E + 1, n) * n_lanes` exceeds `_INDEX_LIMIT`.

        """
        widest = max(
            self.E + 1, self.n
        )  # c2v is [E + 1, n_lanes]; posterior is [n_mech, n_lanes]
        if widest * n_lanes > self._INDEX_LIMIT:
            raise ValueError(
                f"BP batch n_lanes={n_lanes} with E={self.E} n={self.n} would index "
                f"past int32 ({widest} * {n_lanes} = {widest * n_lanes} > "
                f"{self._INDEX_LIMIT}). The kernels compute `e * n_lanes + b` in "
                f"int32, so this wraps: silent wrong answers, not an error. Cap the "
                f"batch at n_lanes <= {self._INDEX_LIMIT // widest} for this DEM "
                f"(`chunk_size`), or widen the index in the BP kernels to "
                f"(long long) as the relay kernels do."
            )

    def _build_graph(self, n_lanes: int) -> _BPGraphBundle:
        """
        Allocate width `n_lanes`'s buffers and capture its graphs: whole, in
        segments (`graph_segment`) or in pieces (`exit_every`).
        """
        m, n, E = self.m, self.n, self.E
        self._check_index_range(n_lanes)
        # before capture: allocation inside capture is illegal, and the graph
        # records the buffers' addresses
        self._sweeper.ensure_batch(n_lanes)
        det_values_d = cp.zeros((m, n_lanes), dtype=cp.uint8)
        prior_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        # each lane's prior, written by `run` before each launch
        channel_batch_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        c2v_d = cp.zeros((E + 1, n_lanes), dtype=cp.float32)
        posterior_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        residual_d = cp.zeros((n_lanes,), dtype=cp.int32)
        unsat_d = cp.zeros((m, n_lanes), dtype=cp.uint8)
        correction_d = cp.zeros((n, n_lanes), dtype=cp.uint8)

        bundle = _BPGraphBundle(
            graph=None,
            det_values=det_values_d,
            prior=prior_d,
            channel_batch=channel_batch_d,
            c2v=c2v_d,
            posterior=posterior_d,
            residual=residual_d,
            unsat=unsat_d,
            correction=correction_d,
            n_lanes=n_lanes,
        )
        if self.latch_every:
            bundle.latched = cp.zeros((n_lanes,), dtype=cp.int32)
            bundle.latch_corr = cp.zeros((n, n_lanes), dtype=cp.uint8)

        gy = (n_lanes + BWARP - 1) // BWARP
        threads_per_block = 256
        c2v_blocks = (E + 1) * n_lanes
        c2v_grid = (c2v_blocks + threads_per_block - 1) // threads_per_block
        res_grid = (n_lanes + threads_per_block - 1) // threads_per_block

        def start() -> None:
            # prior = channel_batch: the BP stage runs one leg, with no scale.
            prior_d[...] = channel_batch_d
            posterior_d[...] = prior_d
            self._zero_f32(
                (c2v_grid,), (threads_per_block,), (c2v_d, np.int64(c2v_blocks))
            )
            if self.latch_every:  # every replay starts unlatched
                self._zero_i32(
                    (res_grid,),
                    (threads_per_block,),
                    (bundle.latched, np.int64(n_lanes)),
                )

        def finish() -> None:
            # residual_count accumulates via atomicAdd: zero it every replay
            self._zero_i32(
                (res_grid,), (threads_per_block,), (residual_d, np.int64(n_lanes))
            )

            self._resid(
                (m, gy),
                (BWARP,),
                (
                    posterior_d,
                    self._c_neighbors_d,
                    self._c_valid_d,
                    det_values_d,
                    np.int32(n_lanes),
                    np.int32(m),
                    np.int32(n),
                    np.int32(self.dc_real),
                    residual_d,
                    unsat_d,
                ),
            )
            self._hard_decision(
                (n, gy),
                (BWARP,),
                (posterior_d, np.int32(n_lanes), np.int32(n), correction_d),
            )
            if self.latch_every:  # a latched lane returns its first
                rows = self._latch_rows
                self._latch_merge(
                    (-(-n // rows), gy),
                    (BWARP,),
                    (
                        bundle.latch_corr,
                        bundle.latched,
                        np.int32(n_lanes),
                        np.int32(n),
                        np.int32(rows),
                        correction_d,
                        residual_d,
                    ),
                )

        def solve(its: range | None = None) -> Callable[[], None]:
            return lambda: self._emit_one_bp_solve(bundle, n_lanes, its)

        if self.exit_every:  # the same launches, cut for the exit
            pieces = bp_schedule.exit_pieces(
                self.n_iters, self.segment_plan, self.exit_every
            )
            bundle.pieces = []
            for k, (its, replays) in enumerate(pieces):
                steps = [start, solve(its)] if k == 0 else [solve(its)]
                bundle.pieces.append((capture(*steps), replays, len(its)))
            bundle.finish = capture(finish)
        elif self.segment_plan is None:
            bundle.graph = capture(start, solve(), finish)
        else:  # the same launches, the repeated ones captured once
            (pre, _), (seg, R), (post, _) = bp_schedule.segment_runs(
                self.n_iters, self.segment_plan
            )
            bundle.segments = [
                (capture(start, solve(pre)), 1),
                (capture(solve(seg)), R),
                (capture(solve(post), finish), 1),
            ]
        return bundle

    def _launch_until_latched(
        self, bundle: _BPGraphBundle, n_real: int
    ) -> tuple[int, int, int]:
        """
        Launch the pieces in order until every lane has latched, then the final
        check; between pieces, move the lanes still open to a narrower bundle
        once they fit one (`compact`). A lane's arithmetic does not depend on
        its place or its bundle's width, so a move changes no output.

        Args:
            bundle: the call's bundle, its inputs written.
            n_real: the call's real lanes, the bundle's first ones.

        Returns:
            `(iterations run, lane-iterations run, of them real lanes')`.
            `bundle`'s residual and correction are every real lane's, whichever
            bundle ran its last iteration.

        """
        # an exiting bundle is captured in pieces, and exit_every needs the latch
        assert bundle.pieces is not None and bundle.latched is not None
        cur, live = bundle, n_real
        #: (the bundle left, the one moved to, its lanes' places in the one
        #: left, how many of them are real)
        moves: list[tuple[_BPGraphBundle, _BPGraphBundle, Any, int]] = []
        done = lanes = real = 0
        pieces = [(replays, its) for _, replays, its in bundle.pieces]
        for k, (replays, its) in enumerate(pieces):
            for _ in range(replays):
                assert cur.pieces is not None and cur.latched is not None
                cur.pieces[k][0].launch()
                done += its
                lanes += cur.n_lanes * its
                real += live * its
                if done >= self.n_iters:
                    continue
                # the padding lanes are copies of a real one: the real lanes
                # say whether every lane has latched
                still = np.flatnonzero(cp.asnumpy(cur.latched[:live]) == 0)
                if not still.size:
                    break
                width = self._narrower(cur.n_lanes, int(still.size))
                if width:
                    nxt = self._graph_cache.bundle(width)
                    order = np.full(width, still[0], dtype=np.int64)
                    order[: still.size] = still
                    order_d = cp.asarray(order)
                    self._move_lanes(cur, nxt, order_d)
                    cur.finish.launch()
                    moves.append((cur, nxt, order_d, int(still.size)))
                    cur, live = nxt, int(still.size)
            else:
                continue
            break
        cur.finish.launch()
        # each moved lane's result back to the place it left, innermost first
        for left, moved, order_d, count in reversed(moves):
            at = order_d[:count]
            left.correction[:, at] = moved.correction[:, :count]
            left.residual[at] = moved.residual[:count]
        return done, lanes, real

    def _narrower(self, n_lanes: int, n_open: int) -> int:
        """
        Choose the width the open lanes of a width-`n_lanes` bundle move to.

        Args:
            n_lanes: the bundle's width.
            n_open: its real lanes that have not latched, at least one.

        Returns:
            The least power of two that holds them, a warp at least; 0 when
            the stage moves no lanes or that is more than half `n_lanes`.

        """
        if not self.compact:
            return 0
        width = max(BWARP, 1 << (n_open - 1).bit_length())
        return width if 2 * width <= n_lanes else 0

    def _move_lanes(
        self, left: _BPGraphBundle, to: _BPGraphBundle, order_d: Any
    ) -> None:
        """
        Copy the state the remaining iterations read (detector values, prior,
        posterior, messages, the ladder's per-lane state) from `left`'s lanes
        `order_d` to `to`'s lanes, unlatched.

        Args:
            left: the bundle the lanes leave.
            to: the bundle they continue in; lane `i` is `left`'s
                `order_d[i]`.
            order_d: int64 `[to.n_lanes]` on the device.

        """
        assert to.latched is not None
        to.det_values[...] = left.det_values[:, order_d]
        to.prior[...] = left.prior[:, order_d]
        to.posterior[...] = left.posterior[:, order_d]
        to.c2v[...] = left.c2v[:, order_d]
        to.latched[...] = 0
        if self.blend_alpha > 0.0:  # the ladder's per-lane inputs and state
            old_wa, _ = self._sweeper.ensure_batch(left.n_lanes)
            new_wa, _ = self._sweeper.ensure_batch(to.n_lanes)
            if self._sweeper.n_wire:
                new_wa[...] = old_wa[:, order_d]
            self._sweeper.permute_patch_state(left.n_lanes, to.n_lanes, order_d)
