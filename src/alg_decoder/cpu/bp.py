"""
The shared BP legs: the C-kernel calls every strategy makes, and the kernel
state they share.

`BPLegsMixin` and `relay.RelayMixin` are mixins so that a leg replaced on an
engine instance (as stubbed tests do with `_call_bp`) is the one the relays
call. Per-shot state (scratch buffers, graph view, work tally) is a
`LegContext` passed to every leg, since a CPU stage runs many shots
concurrently on one engine.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.cpu.kernels import alpha_schedule
from alg_decoder.cpu.kernels.checkserial_bp import (
    FLOAT_PTR,
    INT_PTR,
    UINT8_PTR,
    head_args,
    load_lib,
)
from alg_decoder.loss.masking import FROZEN_THR

from . import views

if TYPE_CHECKING:
    from alg_decoder.cpu.kernels.checkserial_bp import KernelGraph
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.flops import CostRecord
    from alg_decoder.loss.graph import FactorGraph

    from .engine import LossPolicy
    from .views import PackedLadder, View

#: One BP leg's outcome: `(converged, residual, llr)`, the posterior float32
#: `[n_mech]` in the full mechanism space.
LegResult = tuple[bool, int, npt.NDArray[np.float32]]

#: A non-finite prior's clamp (`finite_prior`): sigmoid(50) ~ 1e-22.
PRIOR_CLAMP = 50.0
#: The probabilities' clip before their log-odds (`priors_to_llr`): an exact 0
#: or 1 would be an infinite LLR.
PRIOR_EPS = 1e-12


def priors_to_llr(priors: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """
    Convert probabilities to channel LLRs `log((1 - p) / p)`.

    Args:
        priors: the probabilities, any shape; each is clipped to
            `[PRIOR_EPS, 1 - PRIOR_EPS]` first.

    Returns:
        float32 the LLRs, C-contiguous, in the shape of `priors`.

    """
    p = np.clip(np.asarray(priors, dtype=np.float64), PRIOR_EPS, 1.0 - PRIOR_EPS)
    return np.ascontiguousarray(np.log((1.0 - p) / p), dtype=np.float32)


def finite_prior(prior: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """
    Make a prior safe for the C kernel.

    A NaN or Inf prior is undefined behavior there; a gamma remix that
    overflows float32 can produce one.

    Args:
        prior: float32 `[n]` the channel LLRs of a leg.

    Returns:
        `prior` itself when finite; else a copy with its NaNs set to 0.0 (the
        max-entropy prior) and everything clamped to +-`PRIOR_CLAMP`.

    """
    if np.all(np.isfinite(prior)):
        return prior
    prior = np.where(np.isnan(prior), 0.0, prior).astype(prior.dtype)
    return np.ascontiguousarray(np.clip(prior, -PRIOR_CLAMP, PRIOR_CLAMP))


def check_kernel_graph(H: sp.csr_matrix) -> None:
    """
    Refuse a parity-check matrix the C kernels cannot decode.

    Args:
        H: `[n_det, n_mech]` the graph, CSR.

    Raises:
        ValueError: If a check's degree exceeds `MAX_CHECK_DEG` (the kernels
            would silently return an all-zero, unconverged decode), or the
            graph has 2**31 or more nonzeros (the kernels index edges in int32).

    """
    from alg_decoder.contract import MAX_CHECK_DEG

    deg = int(np.diff(H.indptr).max(initial=0))
    if deg > MAX_CHECK_DEG:
        raise ValueError(
            f"a check of degree {deg} is over the CPU kernels' MAX_DEG "
            f"({MAX_CHECK_DEG}): they would zero every decode"
        )
    if int(H.nnz) >= 2**31:
        raise ValueError(
            f"the graph has {int(H.nnz)} nonzeros; the CPU kernels index edges "
            "in int32 (at most 2**31 - 1): split the problem (e.g. into windows)"
        )


@dataclass
class LegContext:
    """
    What every leg of one shot shares: scratch buffers, graph view, work tally.

    Attributes:
        llr: float32 `[n_mech]` the posterior buffer.
        c2v: float32 `[nnz]` the check-to-variable message buffer.
        check_order: int32 `[n_det]` the check-order buffer.
        decoding: uint8 `[n_mech]` the hard-decision buffer.
        view: the shot's graph view (`views`); None: the full graph.
        cost: the shot's work tally; None: not billed.
        rungs: most live rungs any ladder leg of the shot swept.

    """

    llr: npt.NDArray[np.float32]
    c2v: npt.NDArray[np.float32]
    check_order: npt.NDArray[np.int32]
    decoding: npt.NDArray[np.uint8]
    view: View | None = None
    cost: CostRecord | None = None
    rungs: int = 0


class BPLegsMixin:
    """
    The single BP legs and the kernel state, mixed into `engine.CpuEngine`.

    The host sets `policy`, `_L` and `base_seed`, then calls `_init_engine`.

    Attributes:
        policy: the host's loss policy, read by the ladder legs.
        num_detectors: number of detectors of the graph, `n_det`.
        num_mech: number of mechanisms of the graph, `n_mech`.
        nnz: nonzeros of the graph.

    """

    policy: LossPolicy
    num_detectors: int
    num_mech: int
    nnz: int

    def _init_engine(
        self,
        H: sp.spmatrix | npt.ArrayLike,
        *,
        ladder_ctx: FactorGraph | DemContext | None = None,
    ) -> None:
        """
        Build the kernel-facing state: the library handle, H and its ctypes
        pointers, the packed factor graph (ladder policy) and the alpha cache.

        Args:
            H: `[n_det, n_mech]` the graph, sparse or dense.
            ladder_ctx: the DEM whose factor graph the ladder legs sweep and
                whose Pauli block the trimmed views keep: a `FactorGraph` or a
                `DemContext`; required under the ladder policy.

        Raises:
            ValueError: If the kernels cannot decode the graph; under the
                ladder policy, if `ladder_ctx` is missing or unsupported, or
                its factor graph's columns are not H's.

        """
        self._lib = load_lib()

        H = sp.csr_matrix(H if sp.issparse(H) else np.asarray(H, dtype=np.uint8))
        check_kernel_graph(H)
        self._H_csr = H
        self._H_csc = H.tocsc()
        self._H_T_csr = H.T.tocsr()
        self._ladder: PackedLadder | None = None
        self._n_P: int | None = None
        if self.policy.loss_mode == "ladder" and ladder_ctx is None:
            raise ValueError(
                "loss_mode='ladder' needs ladder_ctx= (the sweep runs the DEM's "
                "factor graph)"
            )
        if ladder_ctx is not None:
            self._n_P = int(H.shape[1] - ladder_ctx.cond_llr.shape[0])
            # only the ladder legs read the factor graph; the mask policy's
            # context may be one the sweep does not run
            if self.policy.loss_mode == "ladder":
                self._ladder = views.pack_ladder(ladder_ctx)
                n_col = self._ladder["graph"].num_mech
                if n_col != H.shape[1]:
                    # a mechanism on several nodes has one column per node in
                    # the graph's H, not the DEM's
                    raise ValueError(
                        f"the ladder's factor graph has {n_col} columns, H has "
                        f"{H.shape[1]}: build the engine on the graph's H "
                        "(`loss.graph.FactorGraph.H_csr`)"
                    )
        self.num_detectors, self.num_mech = H.shape
        self.nnz = int(H.nnz)

        self._indptr = np.ascontiguousarray(H.indptr, dtype=np.int32)
        self._indices = np.ascontiguousarray(H.indices, dtype=np.int32)
        self._indptr_p = self._indptr.ctypes.data_as(INT_PTR)
        self._indices_p = self._indices.ctypes.data_as(INT_PTR)

        self._alpha_cache: dict[tuple[int, float, float], npt.NDArray[np.float32]] = {}

    def _alpha_for(
        self, max_iter: int, alpha_max: float, tau: float
    ) -> npt.NDArray[np.float32]:
        """The `alpha_schedule` of these settings, cached per engine."""
        key = (int(max_iter), float(alpha_max), float(tau))
        a = self._alpha_cache.get(key)
        if a is None:
            a = np.ascontiguousarray(alpha_schedule(max_iter, alpha_max, tau))
            self._alpha_cache[key] = a
        return a

    def _det_values_of(self, pred: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Return `(H @ pred) % 2` as a flat uint8 `[n_det]` vector."""
        return (
            np.asarray((self._H_csr @ pred.astype(np.int32)) % 2)
            .ravel()
            .astype(np.uint8)
        )

    @staticmethod
    def _bill(
        legs: LegContext | None,
        iters: int,
        *,
        nnz: int,
        sweeps: int = 0,
        rungs: int = 0,
    ) -> None:
        """
        Record one BP leg's actual work on its shot's tally (`legs.cost`).

        Args:
            legs: the shot's leg context; None, or one without a tally: not
                billed.
            iters: iterations the kernel reports having run, not the cap.
            nnz: nonzeros of the graph the leg ran on (trimmed or full).
            sweeps: ladder sweeps the leg ran.
            rungs: live rungs of the graph the sweeps ran on.

        """
        c = None if legs is None else legs.cost
        if c is None:
            return
        c.legs += 1
        c.iters += iters
        c.nnz_iters += iters * int(nnz)
        c.sweeps += sweeps
        c.rung_sweeps += sweeps * int(rungs)
        if rungs:
            # live rungs vary per shot with the trim; the FLOP model needs the
            # count actually swept (`legs` is not None when it has a tally)
            cast(LegContext, legs).rungs = max(cast(LegContext, legs).rungs, rungs)

    def _new_buffers(self) -> LegContext:
        """Build a shot's `LegContext` with fresh buffers, no view and no tally."""
        return LegContext(
            llr=np.empty(self.num_mech, dtype=np.float32),
            c2v=np.empty(self.nnz, dtype=np.float32),
            check_order=np.empty(self.num_detectors, dtype=np.int32),
            decoding=np.empty(self.num_mech, dtype=np.uint8),
        )

    def _call_bp(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: LegContext,
    ) -> LegResult:
        """
        Dispatch one BP leg to its kernel.

        A shot with a view (`buffers.view`) decodes every leg on it: a ladder
        view on the ladder kernel, a trimmed one on the plain kernel.

        Args:
            det_values: uint8 `[n_det]` the shot's detector values.
            prior: float32 `[n_mech]` the leg's channel LLRs.
            iter_count: number of iterations to run at most.
            alpha: float32 `[iter_count]` the normalization schedule.
            seed: the leg's seed.
            buffers: the shot's leg context (its view, buffers and tally).

        Returns:
            `(converged, residual, llr)`, the posterior in full mechanism space.

        """
        view = buffers.view
        if view is None:
            return self._call_bp_checkserial(
                det_values, prior, iter_count, alpha, seed, buffers
            )
        if view["kind"] == "ladder":
            # a ladder view implies the ladder policy, which sets all three
            return self._call_ladder_bp(
                det_values,
                prior,
                iter_count,
                alpha,
                seed,
                view,
                blend_alpha=cast(float, self.policy.blend_alpha),
                ladder_every=cast(int, self.policy.ladder_every),
                loss_damping=cast(float, self.policy.loss_damping),
                legs=buffers,
            )
        conv, res, llr = self._call_bp_checkserial(
            det_values,
            views.trim(view, prior),
            iter_count,
            alpha,
            seed,
            buffers,
            graph=view,
        )
        return conv, res, views.untrim(view, llr, self.num_mech)

    def _call_bp_checkserial(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: LegContext,
        graph: View | None = None,
    ) -> LegResult:
        """
        Run the C kernel once.

        Args:
            det_values, iter_count, seed, buffers: as in `_call_bp`.
            prior: float32 `[n_mech]` the channel LLRs, or the view's width
                when `graph` is given; made finite first (`finite_prior`).
            alpha: float32 `[iter_count]` the normalization schedule.
            graph: a trimmed view to run on; None: the full graph.

        Returns:
            `(converged, residual, llr)`, the posterior a copy in the space of
            the graph run on.

        """
        prior = finite_prior(prior)
        g = self._graph_args(graph)
        nv, nnz = g[2], g[3]
        b = buffers
        out_iters = ctypes.c_int(0)
        out_conv = ctypes.c_int(0)
        out_res = ctypes.c_int(0)
        self._lib.checkserial_bp_decode_fast(
            *head_args(
                g,
                self.num_detectors,
                det_values,
                prior,
                iter_count,
                alpha,
                seed,
                b.llr,
                b.c2v,
                b.check_order,
            ),
            b.decoding.ctypes.data_as(UINT8_PTR),
            ctypes.byref(out_iters),
            ctypes.byref(out_conv),
            ctypes.byref(out_res),
        )
        self._bill(b, int(out_iters.value), nnz=nnz)
        return bool(out_conv.value), int(out_res.value), b.llr[:nv].copy()

    def _graph_args(self, graph: View | None) -> KernelGraph:
        """
        Return `(indptr, indices, n_mech, nnz)` for the C kernels: the full
        graph's, or a trimmed view's.
        """
        if graph is None:
            return self._indptr_p, self._indices_p, self.num_mech, self.nnz
        return graph["indptr_p"], graph["indices_p"], graph["n_mech"], graph["nnz"]

    def trim_view(
        self,
        channel_llr: npt.ArrayLike,
        *,
        thr: float = FROZEN_THR,
        always: bool = False,
    ) -> View | None:
        """
        Build the shot's trimmed graph (`views.trim_view`).

        Only with a ladder context: without a loss block a tiny prior is a
        real mechanism, not a masked one.

        Args:
            channel_llr: float32 `[n_mech]` the shot's channel LLRs.
            thr: the frozen test's threshold.
            always: build the view even when nothing is frozen.

        Returns:
            The view; None without a ladder context, or when nothing is frozen
            and not `always`.

        """
        if self._n_P is None:
            return None
        return views.trim_view(
            self._H_csc, self._n_P, channel_llr, thr=thr, always=always
        )

    def ladder_view(
        self, channel_llr: npt.ArrayLike, *, thr: float = FROZEN_THR
    ) -> View:
        """
        Build the shot's trimmed graph with the factor graph re-indexed into
        it (`views.ladder_view`).

        Args:
            channel_llr: float32 `[n_mech]` the shot's channel LLRs.
            thr: the frozen test's threshold.

        Returns:
            The view.

        Raises:
            ValueError: If the engine was built without a ladder context.

        """
        if self._ladder is None:
            raise ValueError("ladder_view requires ladder_ctx= at construction")
        return views.ladder_view(self._H_csc, self._ladder, channel_llr, thr=thr)

    def _call_ladder_bp(
        self,
        det_values: npt.NDArray[np.uint8],
        channel_llr: npt.ArrayLike,
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        view: View,
        *,
        blend_alpha: float = 1.0,
        ladder_every: int = 1,
        loss_damping: float = 1.0,
        gamma: npt.ArrayLike | None = None,
        m_init: npt.ArrayLike | None = None,
        legs: LegContext | None = None,
    ) -> LegResult:
        """
        Run BP once with the ladder sweep merged in, on a trimmed view.

        `gamma` adds per-iteration relay memory on the Pauli block only, since
        on the loss block it would count the ladder's prior change twice (the
        GPU relay applies it there too). Gamma all zeros matches the plain
        ladder entry bit for bit.

        Args:
            det_values, iter_count, alpha, seed: as in `_call_bp`.
            channel_llr: float32 `[n_mech]` the leg's channel LLRs, full graph.
            view: the shot's view, from `ladder_view`.
            blend_alpha: weight of the live loss estimate against the static
                prior; at 0 or below, the static prior and no sweep.
            ladder_every: a ladder sweep every this many iterations.
            loss_damping: the damping of the sweep's update.
            gamma: float32 `[n_mech]` relay memory gamma; None: plain ladder.
            m_init: float32 `[n_mech]` the relay memory's warm start; None: none.
            legs: the shot's leg context, billed; None: not billed.

        Returns:
            `(converged, residual, llr)`, the posterior in full mechanism space.

        """
        v = view
        nv = v["n_mech"]
        keep = v["keep"]
        cl = np.ascontiguousarray(np.asarray(channel_llr, dtype=np.float32)[keep])
        cl = finite_prior(cl)
        llr = np.zeros(nv, dtype=np.float32)
        c2v = np.zeros(v["nnz"], dtype=np.float32)
        order = np.zeros(self.num_detectors, dtype=np.int32)
        dec = np.zeros(nv, dtype=np.uint8)
        scratch = [np.empty(nv, dtype=np.float32) for _ in range(4)]
        sweep_scratch = views.sweep_scratch(v)
        out_iters, out_conv, out_res = (ctypes.c_int(0) for _ in range(3))
        head = head_args(
            self._graph_args(v),
            self.num_detectors,
            det_values,
            cl,
            iter_count,
            alpha,
            seed,
            llr,
            c2v,
            order,
        )
        lad = (
            v["n_P"],
            ctypes.addressof(v["graph"][0]),
            sweep_scratch.ctypes.data_as(FLOAT_PTR),
            v["all_mechs"].size,
            v["all_mechs"].ctypes.data_as(INT_PTR),
            v["all_llr"].ctypes.data_as(FLOAT_PTR),
            v["static_loss_prior"].ctypes.data_as(FLOAT_PTR),
            ctypes.c_float(float(blend_alpha)),
            int(ladder_every),
            ctypes.c_float(float(loss_damping)),
            # the shot's correlation patches (views.ladder_view), else NULL
            (ctypes.addressof(v["patch"][0]) if v["patch"] else None),
            scratch[0].ctypes.data_as(FLOAT_PTR),
            scratch[1].ctypes.data_as(FLOAT_PTR),
            scratch[2].ctypes.data_as(FLOAT_PTR),
            scratch[3].ctypes.data_as(FLOAT_PTR),
        )
        outs = (
            dec.ctypes.data_as(UINT8_PTR),
            ctypes.byref(out_iters),
            ctypes.byref(out_conv),
            ctypes.byref(out_res),
        )
        if gamma is None:
            self._lib.checkserial_ladder_decode(*head, *lad, *outs)
        else:
            nP = v["n_P"]
            # keep[:n_P] is the identity, so the Pauli block is the same in both
            # spaces. Loss mechanisms get gamma 0 (the ladder owns them), so the
            # kernel never reads m_init past nP.
            gam = np.zeros(nv, dtype=np.float32)
            gam[:nP] = np.asarray(gamma, dtype=np.float32)[:nP]
            mi = None
            if m_init is not None:
                mi = np.zeros(nv, dtype=np.float32)
                mi[:nP] = np.asarray(m_init, dtype=np.float32)[:nP]
            m_prev = np.empty(nv, dtype=np.float32)
            lambda_prev = np.empty(nv, dtype=np.float32)
            self._lib.checkserial_relay_mem_ladder_decode(
                *head,
                gam.ctypes.data_as(FLOAT_PTR),
                (mi.ctypes.data_as(FLOAT_PTR) if mi is not None else None),
                m_prev.ctypes.data_as(FLOAT_PTR),
                lambda_prev.ctypes.data_as(FLOAT_PTR),
                *lad,
                *outs,
            )
        # The C loop sweeps when `(it - 1) % ladder_every == 0`, so
        # ceil(iters / every) sweeps; none at blend_alpha <= 0 (a direct call
        # only: `LossPolicy` refuses it).
        n_it = int(out_iters.value)
        every = max(1, int(ladder_every))
        self._bill(
            legs,
            n_it,
            nnz=v["nnz"],
            sweeps=0 if blend_alpha <= 0.0 else -(-n_it // every),
            rungs=v["rungs"],
        )
        return (
            bool(out_conv.value),
            int(out_res.value),
            views.untrim(v, llr, self.num_mech),
        )

    def _call_relay_mem(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: LegContext,
        gamma: npt.NDArray[np.float32],
        m_init: npt.NDArray[np.float32] | None,
        ladder: bool,
    ) -> LegResult:
        """
        Run one leg of the C-level memory relay (`checkserial_relay_mem_decode`).

        The C kernel re-derives the bias from the running marginal every
        iteration, `Lambda(t) = (1 - gamma) * Lambda0 + gamma * M(t - 1)`, and
        warm-starts marginals across legs via `m_init` while messages reset.

        Dispatch mirrors `_call_bp`. With `ladder`, the leg runs the mem+ladder
        entry on the shot's view. Otherwise a shot with a view runs the plain
        relay on it with static loss priors, under either loss policy.

        Args:
            det_values, iter_count, alpha, seed, buffers: as in `_call_bp`.
            prior: float32 `[n_mech]` the relay's base channel LLRs, `Lambda0`.
            gamma: float32 `[n_mech]` the per-mechanism memory strength.
            m_init: float32 `[n_mech]` the marginals to warm-start from; None:
                none (the first leg).
            ladder: the strategy's `MemRelay.ladder` (implies the ladder
                policy).

        Returns:
            `(converged, residual, llr)`, the posterior in full mechanism space.

        """
        view = buffers.view
        if ladder and view is not None:
            # `MemRelay.ladder` implies the ladder policy, which sets all three
            return self._call_ladder_bp(
                det_values,
                prior,
                iter_count,
                alpha,
                seed,
                view,
                blend_alpha=cast(float, self.policy.blend_alpha),
                ladder_every=cast(int, self.policy.ladder_every),
                loss_damping=cast(float, self.policy.loss_damping),
                gamma=gamma,
                m_init=m_init,
                legs=buffers,
            )
        if view is None:
            return self._relay_mem_kernel(
                det_values, prior, iter_count, alpha, seed, buffers, gamma, m_init
            )
        conv, res, llr = self._relay_mem_kernel(
            det_values,
            views.trim(view, prior),
            iter_count,
            alpha,
            seed,
            buffers,
            views.trim(view, gamma),
            None if m_init is None else views.trim(view, m_init),
            graph=view,
        )
        return conv, res, views.untrim(view, llr, self.num_mech)

    def _relay_mem_kernel(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: LegContext,
        gamma: npt.NDArray[np.float32],
        m_init: npt.NDArray[np.float32] | None,
        graph: View | None = None,
    ) -> LegResult:
        """
        Run the C relay call on the full graph or a trimmed view (`graph`);
        the arrays are in that graph's mechanism space.
        """
        prior = finite_prior(prior)
        g = self._graph_args(graph)
        nv, nnz = g[2], g[3]
        b = buffers
        m_prev = np.empty(nv, dtype=np.float32)
        lambda_prev = np.empty(nv, dtype=np.float32)
        out_iters, out_conv, out_res = (ctypes.c_int(0) for _ in range(3))
        self._lib.checkserial_relay_mem_decode(
            *head_args(
                g,
                self.num_detectors,
                det_values,
                prior,
                iter_count,
                alpha,
                seed,
                b.llr,
                b.c2v,
                b.check_order,
            ),
            gamma.ctypes.data_as(FLOAT_PTR),
            (m_init.ctypes.data_as(FLOAT_PTR) if m_init is not None else None),
            m_prev.ctypes.data_as(FLOAT_PTR),
            lambda_prev.ctypes.data_as(FLOAT_PTR),
            b.decoding.ctypes.data_as(UINT8_PTR),
            ctypes.byref(out_iters),
            ctypes.byref(out_conv),
            ctypes.byref(out_res),
        )
        self._bill(b, int(out_iters.value), nnz=nnz)
        return bool(out_conv.value), int(out_res.value), b.llr[:nv].copy()
