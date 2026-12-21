"""
The relays: multi-leg BP, its two mechanisms, and coset-quorum acceptance.

A relay runs up to n BP legs on one shot, each seeded from the one before, and
stops at the first leg it accepts. Two mechanisms share one loop (`_relay`)
and one acceptance rule (`_accept_leg`):

- `_relay_bp` (remix): the prior is remixed toward the previous leg's
  posterior once per leg, in Python, with a random per-variable gamma;
- `_relay_bp_mem` (mem): the C kernel re-blends the bias toward the running
  marginal every iteration, and marginals warm-start across legs.

Acceptance is first-converged-leg-wins, or a coset quorum (`CosetTally`)
pooled across a strategy's variants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable

    import scipy.sparse as sp

    from .bp import LegContext, LegResult
    from .strategies import MemRelay

#: A relay's outcome: `(converged, correction, best_residual, best_llr)`, the
#: correction uint8 `[n_mech]` (None unless accepted) and `best_llr` float32
#: `[n_mech]` the IP's warm start (None when no leg qualified).
RelayResult = tuple[
    bool, npt.NDArray[np.uint8] | None, int, npt.NDArray[np.float32] | None
]
#: An accepted leg: `(correction, llr)`.
_Accepted = tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]


class CosetTally:
    """
    One strategy call's coset votes, pooled across its variants.

    A converged leg votes for its logical coset; the coset is accepted at
    `quorum` votes. With `distinct`, at `quorum` distinct voters instead, so
    one variant's warm-started legs cannot confirm their own coset.

    Attributes:
        quorum: votes (or distinct voters) a coset needs to be accepted.
        distinct: count distinct voters instead of votes.
        votes: coset key -> its votes: a count, or the set of voters with
            `distinct`.

    """

    def __init__(self, quorum: int, *, distinct: bool = False) -> None:
        """
        Start an empty tally.

        Args:
            quorum: votes (or distinct voters) a coset needs.
            distinct: count distinct voters instead of votes.

        """
        self.quorum, self.distinct = int(quorum), bool(distinct)
        self.votes: dict[bytes, Any] = {}

    def vote(self, key: bytes, voter: int | None = None) -> bool:
        """
        Record one converged leg's vote.

        Args:
            key: the leg's coset key (`RelayMixin._coset_key`).
            voter: the variant that cast it, counted under `distinct`.

        Returns:
            True once `key` has its quorum.

        """
        if self.distinct:
            self.votes.setdefault(key, set()).add(voter)
            n = len(self.votes[key])
        else:
            self.votes[key] = self.votes.get(key, 0) + 1
            n = self.votes[key]
        return n >= self.quorum


class RelayMixin:
    """
    The relay primitives, mixed into `engine.CpuEngine` beside
    `bp.BPLegsMixin`, whose members below they use.

    Attributes:
        num_detectors: number of detectors of the graph (`bp.BPLegsMixin`).
        num_mech: number of mechanisms of the graph (`bp.BPLegsMixin`).
        _H_T_csr: `[n_mech, n_det]` the transposed graph, CSR
            (`bp.BPLegsMixin`).
        _L: uint8 `[n_obs, n_mech]` the DEM observable matrix, CSR, or None
            (the host's; quorum and consensus need it).
        _call_bp: one BP leg (`bp.BPLegsMixin._call_bp`).
        _call_relay_mem: one mem relay leg (`bp.BPLegsMixin._call_relay_mem`).
        _alpha_for: the cached alpha schedule (`bp.BPLegsMixin._alpha_for`).
        _det_values_of: a correction's detector values
            (`bp.BPLegsMixin._det_values_of`).

    """

    num_detectors: int
    num_mech: int
    _H_T_csr: sp.csr_matrix
    _L: sp.csr_matrix | None
    _call_bp: Callable[
        [
            npt.NDArray[np.uint8],
            npt.NDArray[np.float32],
            int,
            npt.NDArray[np.float32],
            int,
            LegContext,
        ],
        LegResult,
    ]
    _call_relay_mem: Callable[
        [
            npt.NDArray[np.uint8],
            npt.NDArray[np.float32],
            int,
            npt.NDArray[np.float32],
            int,
            LegContext,
            npt.NDArray[np.float32],
            npt.NDArray[np.float32] | None,
            bool,
        ],
        LegResult,
    ]
    _alpha_for: Callable[[int, float, float], npt.NDArray[np.float32]]
    _det_values_of: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]]

    def _relay(
        self,
        n_legs: int,
        leg: Callable[[int, npt.NDArray[np.float32] | None], LegResult],
        *,
        tally: CosetTally | None,
        stop_nconv: int,
        voter: int | None,
        converged_hint: bool,
    ) -> RelayResult:
        """
        Run the relay loop: up to `n_legs` legs.

        A converged leg is offered to `tally` (`_accept_leg`); after
        `stop_nconv` converged legs that did not win, the call gives up so the
        next variant can contribute. Under quorum, legs that converged without
        agreeing report not converged, so the shot escalates.

        Args:
            n_legs: legs to run at most.
            leg: `leg(i, prev_llr) -> (conv, res, llr)`, `prev_llr` the previous
                leg's posterior, None for the first.
            tally: the strategy's coset tally; None: first-converged-leg-wins.
            stop_nconv: converged legs that did not win after which the call gives up.
            voter: this call's voter in a distinct tally.
            converged_hint: let converged-but-disputed legs' posteriors seed
                `best_llr` too (the remix relay does; the mem relay does not).

        Returns:
            `(converged, correction, best_residual, best_llr)`: `best_llr` (the
            IP's warm start) is the lowest-residual posterior among the
            non-converged legs, and with `converged_hint` the disputed ones.

        """
        best_res, best_llr = self.num_detectors + 1, None
        # coset -> the first leg of this call that reached it: the correction
        # returned on a quorum hit, whichever leg or variant completed it
        first_leg: dict[bytes, _Accepted] = {}
        n_conv = 0
        prev = None
        for i in range(n_legs):
            conv, res, llr = leg(i, prev)
            if conv:
                accepted = self._accept_leg(llr, tally, first_leg, voter)
                if accepted is not None:
                    return True, accepted[0], 0, accepted[1]
                n_conv += 1
                if n_conv >= stop_nconv:
                    break
            if (converged_hint or not conv) and res < best_res:
                best_res, best_llr = res, llr.copy()
            prev = llr.copy()
        return False, None, best_res, best_llr

    def _relay_bp(
        self,
        det_values: npt.NDArray[np.uint8],
        prior_scale: float,
        n_runs: int,
        iter_per_run: int,
        alpha: npt.NDArray[np.float32],
        seed_base: int,
        key: int,
        buffers: LegContext,
        channel_llr: npt.NDArray[np.float32],
        base_llr: npt.NDArray[np.float32] | None = None,
        tally: CosetTally | None = None,
        stop_nconv: int = 5,
        alpha_max: float | None = None,
        tau: float | None = None,
        voter: int | None = None,
    ) -> RelayResult:
        """
        Run the remix relay: each leg after the first remixes the prior with a
        per-variable gamma ~ U(0, 6) next to unsatisfied checks, U(0.5, 1.5)
        elsewhere.

        Args:
            det_values: uint8 `[n_det]` the shot's detector values.
            prior_scale: the factor on the channel LLRs, without `base_llr`.
            n_runs, iter_per_run: legs, and iterations per leg, at most.
            alpha: float32 `[iter_per_run]` the normalization schedule.
            seed_base, key: the variant's seed base; the shot's `engine.shot_key`.
            buffers: the shot's leg context.
            channel_llr: float32 `[n_mech]` the shot's channel LLRs.
            base_llr: float32 `[n_mech]` base prior; None: `channel_llr * prior_scale`.
            tally, stop_nconv, voter: as in `_relay`.
            alpha_max, tau: unused; accepted so the two relays are interchangeable.

        Returns:
            `(converged, correction, best_residual, best_llr)`, from `_relay`.

        """
        nv = self.num_mech
        H_T = self._H_T_csr
        scaled_llr = base_llr if base_llr is not None else channel_llr * prior_scale
        scaled_llr = np.ascontiguousarray(scaled_llr, dtype=np.float32)
        start_prior = scaled_llr.copy()
        rng = np.random.RandomState((seed_base + key * 31) & 0xFFFFFFFF)

        def leg(run: int, prev: npt.NDArray[np.float32] | None) -> LegResult:
            current_prior = start_prior if prev is None else prev
            seed = (seed_base + key * 100 + run * 17) & 0xFFFFFFFF
            if run == 0:
                run_prior = current_prior.copy()
            else:
                pred_dec = (current_prior < 0).astype(np.uint8)
                pred_det_values = self._det_values_of(pred_dec)
                unsat = (pred_det_values != det_values).astype(np.float32)
                near_unsat = np.asarray(H_T @ unsat).ravel()
                near_mask = near_unsat > 0.5
                gw = rng.uniform(0.0, 6.0, size=nv).astype(np.float32)
                gn = rng.uniform(0.5, 1.5, size=nv).astype(np.float32)
                gamma = np.where(near_mask, gw, gn)
                run_prior = np.ascontiguousarray(
                    scaled_llr + (current_prior - scaled_llr) * gamma,
                    dtype=np.float32,
                )
            return self._call_bp(
                det_values, run_prior, iter_per_run, alpha, seed, buffers
            )

        return self._relay(
            n_runs,
            leg,
            tally=tally,
            stop_nconv=stop_nconv,
            voter=voter,
            converged_hint=True,
        )

    def _relay_bp_mem(
        self,
        det_values: npt.NDArray[np.uint8],
        prior_scale: float,
        n_runs: int,
        iter_per_run: int,
        alpha: npt.NDArray[np.float32],
        seed_base: int,
        key: int,
        buffers: LegContext,
        channel_llr: npt.NDArray[np.float32],
        base_llr: npt.NDArray[np.float32] | None = None,
        tally: CosetTally | None = None,
        stop_nconv: int = 5,
        alpha_max: float | None = None,
        tau: float | None = None,
        voter: int | None = None,
        *,
        mem: MemRelay,
    ) -> RelayResult:
        """
        Run the mem relay: C-level per-iteration memory after a gamma0 warm-up leg.

        Same signature and acceptance as `_relay_bp`. Leg 0 is a warm-up at a
        constant `gamma0` for `gamma0_iters` iterations; later legs draw gamma ~
        U(center - width / 2, center + width / 2), possibly negative. The bias is
        re-blended toward the running marginal every iteration; marginals carry
        across legs, messages reset. The ladder sweep runs only with `mem.ladder`.

        Args:
            det_values, prior_scale, seed_base, key, buffers, channel_llr,
                base_llr (`Lambda0`), tally, stop_nconv, voter: as in `_relay_bp`.
            n_runs, iter_per_run: randomized legs after the warm-up, and
                iterations per randomized leg, at most.
            alpha: float32 `[iter_per_run]` the randomized legs' schedule.
            alpha_max, tau: the warm-up leg's schedule; required.
            mem: the calling strategy's mem relay settings.

        Returns:
            `(converged, correction, best_residual, best_llr)`, from `_relay`.

        Raises:
            TypeError: If `alpha_max` or `tau` is not given.

        """
        nv = self.num_mech
        lambda0 = base_llr if base_llr is not None else channel_llr * prior_scale
        lambda0 = np.ascontiguousarray(lambda0, dtype=np.float32)
        # no frozen-mechanism pin: frozen mechanisms are trimmed from the view

        rng = np.random.RandomState((seed_base + key * 31) & 0xFFFFFFFF)
        lo = mem.gamma_center - mem.gamma_width / 2.0
        hi = mem.gamma_center + mem.gamma_width / 2.0
        # the calling strategy's schedule, so two differently tuned P2 stages
        # each warm up on their own
        if alpha_max is None or tau is None:
            raise TypeError("_relay_bp_mem needs the calling block's alpha_max and tau")
        alpha0 = self._alpha_for(mem.gamma0_iters, alpha_max, tau)

        def leg(i: int, m_init: npt.NDArray[np.float32] | None) -> LegResult:
            if i == 0:
                gamma: npt.NDArray[np.float32] = np.full(nv, np.float32(mem.gamma0))
                iters, a = mem.gamma0_iters, alpha0
            else:
                gamma = rng.uniform(lo, hi, size=nv).astype(np.float32)
                iters, a = iter_per_run, alpha
            gamma = np.ascontiguousarray(gamma, dtype=np.float32)
            seed = (seed_base + key * 100 + i * 17) & 0xFFFFFFFF
            return self._call_relay_mem(
                det_values, lambda0, iters, a, seed, buffers, gamma, m_init, mem.ladder
            )

        return self._relay(
            n_runs + 1,
            leg,
            tally=tally,
            stop_nconv=stop_nconv,
            voter=voter,
            converged_hint=False,
        )

    def _accept_leg(
        self,
        llr: npt.NDArray[np.float32],
        tally: CosetTally | None,
        first_leg: dict[bytes, _Accepted],
        voter: int | None = None,
    ) -> _Accepted | None:
        """
        Decide whether to accept a just-converged relay leg.

        Shared by both relay mechanisms, so the acceptance rule and the
        mechanism stay independent settings.

        Args:
            llr: float32 `[n_mech]` the leg's posterior.
            tally: the strategy's coset tally; None is first-converged-leg-wins.
            first_leg: coset key -> the first leg of this call that reached
                it, updated in place.
            voter: this call's voter in a distinct tally.

        Returns:
            `(corr, llr)` to accept, or None to keep relaying.

        """
        corr = (llr < 0).astype(np.uint8)
        if tally is None:
            return corr, llr
        key = self._coset_key(corr)
        first_leg.setdefault(key, (corr, llr))
        return first_leg[key] if tally.vote(key, voter) else None

    def _coset_key(self, corr: npt.NDArray[np.uint8]) -> bytes:
        """
        Return the logical coset `(L @ corr) % 2` as bytes, the key legs vote on.

        Two corrections with the same key are the same logical answer.
        """
        # `engine.CpuEngine` refuses quorum or consensus without `_L`
        return (
            np.asarray(
                (cast("sp.csr_matrix", self._L) @ corr.astype(np.int64)) % 2,
                dtype=np.uint8,
            )
            .ravel()
            .tobytes()
        )


__all__ = ["CosetTally", "RelayMixin"]
