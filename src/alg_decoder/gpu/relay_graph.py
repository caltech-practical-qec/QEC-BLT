"""
The CUDA graphs a relay stage captures per batch width (`RelayGraphs`, mixed
into `GpuRelayBP`): a bundle's device buffers and its two graphs, leg 0 (cold,
from the channel prior, with gamma0) and leg N (warm, from the last leg's
posterior), each the leg's iterations, the residual and weight, and the
minimum-weight selection step.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

try:
    import cupy as cp
except ImportError:
    cp = None

from alg_decoder.gpu.kernels.common import BWARP, N_WARPS, capture, layer_ranges

if TYPE_CHECKING:
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu
    from alg_decoder.gpu.relay import RelayPhase

logger = logging.getLogger(__name__)

#: One captured iteration's check order on the device, its touched-variable
#: list on the device, and that list's int32 offsets per layer on the host
#: (`common.layer_touched_vars`).
CheckOrder = tuple[Any, Any, npt.NDArray[np.int32]]


@dataclass
class _RelayGraphBundle:
    """
    One batch width's persistent device buffers and its leg-0 and leg-N graphs.

    Buffers are lane-minor (column `b` is lane `b`) and, unless stated,
    float32 `[n_mech, n_lanes]`; the latch's are None unless `latch_every`.

    Attributes:
        leg0_graph: leg 0's graph.
        legN_graph: a disordered leg's graph.
        det_values: uint8 `[n_det, n_lanes]`, the detector values.
        prior_in: Lambda0, the prior the ladder rewrites; the bias is built from it.
        prior: the per-iteration bias Lambda(t), rebuilt by `memory_iter_init`.
        c2v: float32 `[nnz + 1, n_lanes]`, the check-to-variable messages.
        posterior: the current posterior.
        m_prev: M(t-1), warm-started across legs.
        residual: int32 `[n_lanes]`, each lane's unsatisfied checks.
        unsat: uint8 `[n_det, n_lanes]`, 1 where a check is unsatisfied.
        weight: float32 `[n_lanes]`, the leg's correction weight.
        best_post: the kept leg's posterior.
        best_res: int32 `[n_lanes]`, the kept leg's residual.
        best_weight: float32 `[n_lanes]`, the kept leg's weight.
        n_conv: int32 `[n_lanes]`, the converged legs so far.
        corr: uint8 `[n_mech, n_lanes]`, the kept leg's correction.
        found: uint8 `[n_lanes]`, nonzero once a lane has its quorum (frozen).
        current_post: the posterior the next leg warm-starts from.
        gamma: float32 `[n_mech]`, the leg's memory strengths.
        n_lanes: batch width.
        latched: int32 `[n_lanes]`, nonzero once a lane latched in this leg.
        latch_post: a latched lane's posterior.

    """

    leg0_graph: Any
    legN_graph: Any
    det_values: cp.ndarray
    prior_in: cp.ndarray
    prior: cp.ndarray
    c2v: cp.ndarray
    posterior: cp.ndarray
    m_prev: cp.ndarray
    residual: cp.ndarray
    unsat: cp.ndarray
    weight: cp.ndarray
    best_post: cp.ndarray
    best_res: cp.ndarray
    best_weight: cp.ndarray
    n_conv: cp.ndarray
    corr: cp.ndarray
    found: cp.ndarray
    current_post: cp.ndarray
    gamma: cp.ndarray
    n_lanes: int
    latched: cp.ndarray | None = None
    latch_post: cp.ndarray | None = None


class RelayGraphs:
    """
    A relay stage's graph capture, as a method over the state
    `GpuRelayBP.__init__` sets (declared below; device arrays and kernels are
    cupy objects).
    """

    m: int
    n: int
    E: int
    K: int
    dv_pad: int
    dc_real: int
    latch_every: int
    blend_alpha: float
    ladder_every: int
    phase: RelayPhase
    _sweeper: LadderSweepGpu | None
    _var_warps: int
    _alpha0: npt.NDArray[np.float32]
    _alphaN: npt.NDArray[np.float32]
    _orders0: list[CheckOrder]
    _ordersN: list[CheckOrder]
    _seq0: list[npt.NDArray[np.int64]] | None
    _seqN: list[npt.NDArray[np.int64]] | None
    _weight_llr_d: Any
    _quant_prior: Any
    _c2e_d: Any
    _c_neigh_padded_d: Any
    _c_degrees_d: Any
    _c_neighbors_d: Any
    _c_valid_d: Any
    _v2e_d: Any
    _resid: Any
    _weight: Any
    _sel_perb_init: Any
    _sel_perb_step: Any
    _sel_var_init: Any
    _sel_var_step: Any
    _lcompute: Any
    _lresync_sub: Any
    _mem_init: Any
    _latch_copy: Any
    _latch_rows: int
    _latch_flag: Any
    _latch_restore: Any
    _smem_check: Callable[[], int]

    def _build_bundle(self, n_lanes: int) -> _RelayGraphBundle:
        """
        Allocate width `n_lanes`'s buffers and capture its leg-0 and leg-N
        graphs.
        """
        t0 = time.time()
        # before capture: allocation inside it is illegal, and the graph records
        # the wire-activity buffers' addresses, which `set_active` copies into
        if self._sweeper is not None:
            self._sweeper.ensure_batch(n_lanes)
        m, n, E = self.m, self.n, self.E

        det_values_d = cp.zeros((m, n_lanes), dtype=cp.uint8)
        prior_in_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        prior_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        c2v_d = cp.zeros((E + 1, n_lanes), dtype=cp.float32)
        posterior_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        m_prev_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        residual_d = cp.zeros((n_lanes,), dtype=cp.int32)
        unsat_d = cp.zeros((m, n_lanes), dtype=cp.uint8)
        weight_d = cp.zeros((n_lanes,), dtype=cp.float32)
        best_post_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        best_res_d = cp.zeros((n_lanes,), dtype=cp.int32)
        best_weight_d = cp.zeros((n_lanes,), dtype=cp.float32)
        n_conv_d = cp.zeros((n_lanes,), dtype=cp.int32)
        corr_d = cp.zeros((n, n_lanes), dtype=cp.uint8)
        found_d = cp.zeros((n_lanes,), dtype=cp.uint8)
        current_post_d = cp.zeros((n, n_lanes), dtype=cp.float32)
        gamma_d = cp.zeros((n,), dtype=cp.float32)
        # cupy arrays with the latch on, None with it off
        latched_d: Any = None
        latch_post_d: Any = None
        if self.latch_every:
            latched_d = cp.zeros((n_lanes,), dtype=cp.int32)
            latch_post_d = cp.zeros((n, n_lanes), dtype=cp.float32)

        gy = (n_lanes + BWARP - 1) // BWARP
        check_block = (BWARP, N_WARPS)
        smem_check = self._smem_check()
        layers = layer_ranges(m, self.K)
        # a lane freezes once it has `quorum` converged legs
        quorum_nconv = np.int32(self.phase.quorum)

        pb_block = (64,)
        pb_grid = ((n_lanes + 63) // 64,)
        w_block = (256,)
        w_smem = 256 * 4

        rows = self._latch_rows if self.latch_every else 1
        latch_grid = (-(-n // rows), gy)
        latch_flag_grid = ((n_lanes + 255) // 256,)

        def _capture_quant_prior() -> None:
            # every live (non-frozen) prior to the message word, in place
            self._quant_prior(
                (-(-n // self._var_warps), gy),
                (BWARP, self._var_warps),
                (prior_in_d, np.int32(n_lanes), np.int32(n)),
            )

        def _capture_latch() -> None:
            # latch the lanes reproducing the detector values now, not latched yet
            residual_d.fill(0)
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
            self._latch_copy(
                latch_grid,
                (BWARP,),
                (
                    posterior_d,
                    residual_d,
                    latched_d,
                    np.int32(n_lanes),
                    np.int32(n),
                    np.int32(rows),
                    latch_post_d,
                ),
            )
            self._latch_flag(
                latch_flag_grid, (256,), (residual_d, latched_d, np.int32(n_lanes))
            )

        def _capture_bp_iters(
            alpha_np: npt.NDArray[np.float32],
            orders: list[CheckOrder],
            seqs: list[npt.NDArray[np.int64]] | None,
        ) -> None:
            c2v_d.fill(0)
            if self.latch_every:  # every leg starts unlatched
                latched_d.fill(0)
            n_iters = int(alpha_np.shape[0])
            for it in range(n_iters):
                a = float(alpha_np[it])
                order = orders[it % len(orders)]
                check_order_d, touched_d, offsets = order
                # a `layer_shuffle`: this iteration's sequence over the layers
                # of the one order; otherwise its own
                seq = None if seqs is None else seqs[it % len(seqs)]

                # the ladder writes prior_in, from which `memory_iter_init`
                # rebuilds prior
                if self.blend_alpha > 0.0 and it % self.ladder_every == 0:
                    # a live ladder: blend_alpha is 0 without a sweeper
                    assert self._sweeper is not None
                    # skips `found` lanes, not latched ones
                    self._sweeper.emit(prior_in_d, posterior_d, n_lanes, found_d)
                    if self._quant_prior is not None:  # what the sweep wrote
                        _capture_quant_prior()

                self._mem_init(
                    (-(-n // self._var_warps), gy),
                    (BWARP, self._var_warps),
                    (
                        prior_in_d,
                        m_prev_d,
                        gamma_d,
                        c2v_d,
                        self._v2e_d,
                        np.int32(n_lanes),
                        np.int32(n),
                        np.int32(E),
                        prior_d,
                        posterior_d,
                    ),
                )
                for k_pos in range(len(layers)):
                    k_layer = k_pos if seq is None else int(seq[k_pos])
                    ls, le = layers[k_layer]
                    self._lcompute(
                        (le - ls, gy),
                        check_block,
                        (
                            self._c2e_d,
                            self._c_neigh_padded_d,
                            check_order_d,
                            self._c_degrees_d,
                            det_values_d,
                            np.float32(a),
                            np.int32(n_lanes),
                            np.int32(m),
                            np.int32(n),
                            np.int32(E),
                            np.int32(ls),
                            posterior_d,
                            c2v_d,
                        ),
                        shared_mem=smem_check,
                    )
                    off0 = int(offsets[k_layer])
                    off1 = int(offsets[k_layer + 1])
                    n_layer = off1 - off0
                    if n_layer == 0:
                        continue
                    subset_view = touched_d[off0:off1]
                    w = self._var_warps
                    self._lresync_sub(
                        (-(-n_layer // w), gy),
                        (BWARP, w),
                        (
                            c2v_d,
                            self._v2e_d,
                            prior_d,
                            subset_view,
                            prior_in_d,
                            np.int32(n_lanes),
                            np.int32(n_layer),
                            np.int32(E),
                            np.int32(self.dv_pad),
                            posterior_d,
                        ),
                        shared_mem=self.dv_pad * 4 if w == 1 else 0,
                    )
                m_prev_d[...] = posterior_d
                if (
                    self.latch_every
                    and (it + 1) % self.latch_every == 0
                    and it + 1 < n_iters
                ):
                    _capture_latch()
            # a latched lane's posterior goes back to its first converged
            # one; its prior_in and patch state stay as the leg left them
            if self.latch_every:
                self._latch_restore(
                    latch_grid,
                    (BWARP,),
                    (
                        latch_post_d,
                        latched_d,
                        np.int32(n_lanes),
                        np.int32(n),
                        np.int32(rows),
                        posterior_d,
                    ),
                )

        def _capture_residual_weight() -> None:
            residual_d.fill(0)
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
            weight_d.fill(0)
            self._weight(
                (n_lanes,),
                w_block,
                (
                    posterior_d,
                    self._weight_llr_d,
                    np.int32(n),
                    np.int32(n_lanes),
                    weight_d,
                ),
                shared_mem=w_smem,
            )

        # The leg-0 graph: M_prev = Lambda0 (cold), gamma0.
        def leg0() -> None:
            if self._quant_prior is not None:  # the priors the decoder is given
                _capture_quant_prior()
            m_prev_d[...] = prior_in_d
            # Reset what a reused bundle holds from the previous call: zero
            # check evidence (posterior = prior_in, as in BP) and no lane frozen.
            posterior_d[...] = prior_in_d
            found_d.fill(0)
            _capture_bp_iters(self._alpha0, self._orders0, self._seq0)
            _capture_residual_weight()
            self._sel_var_init(
                (n, gy),
                (BWARP,),
                (
                    posterior_d,
                    np.int32(n),
                    np.int32(n_lanes),
                    best_post_d,
                    current_post_d,
                    corr_d,
                ),
            )
            self._sel_perb_init(
                pb_grid,
                pb_block,
                (
                    residual_d,
                    weight_d,
                    np.int32(n_lanes),
                    quorum_nconv,
                    best_res_d,
                    best_weight_d,
                    n_conv_d,
                    found_d,
                ),
            )

        graph0 = capture(leg0)

        # The leg-N graph: M_prev = current_post (warm-start).
        def legN() -> None:
            m_prev_d[...] = current_post_d
            _capture_bp_iters(self._alphaN, self._ordersN, self._seqN)
            _capture_residual_weight()
            self._sel_var_step(
                (n, gy),
                (BWARP,),
                (
                    posterior_d,
                    residual_d,
                    weight_d,
                    best_res_d,
                    best_weight_d,
                    n_conv_d,
                    found_d,
                    quorum_nconv,
                    np.int32(n),
                    np.int32(n_lanes),
                    best_post_d,
                    current_post_d,
                    corr_d,
                ),
            )
            self._sel_perb_step(
                pb_grid,
                pb_block,
                (
                    residual_d,
                    weight_d,
                    np.int32(n_lanes),
                    quorum_nconv,
                    best_res_d,
                    best_weight_d,
                    n_conv_d,
                    found_d,
                ),
            )

        graphN = capture(legN)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[relay timing] CUDA graph CAPTURE for B=%s: %.2fs (cache miss)",
                n_lanes,
                time.time() - t0,
            )

        return _RelayGraphBundle(
            leg0_graph=graph0,
            legN_graph=graphN,
            det_values=det_values_d,
            prior_in=prior_in_d,
            prior=prior_d,
            c2v=c2v_d,
            posterior=posterior_d,
            m_prev=m_prev_d,
            residual=residual_d,
            unsat=unsat_d,
            weight=weight_d,
            best_post=best_post_d,
            best_res=best_res_d,
            best_weight=best_weight_d,
            n_conv=n_conv_d,
            corr=corr_d,
            found=found_d,
            current_post=current_post_d,
            gamma=gamma_d,
            n_lanes=n_lanes,
            latched=latched_d,
            latch_post=latch_post_d,
        )
