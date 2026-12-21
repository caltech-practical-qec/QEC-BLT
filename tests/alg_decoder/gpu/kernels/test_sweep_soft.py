"""
The soft-conditional merge's factors and kernels (`gpu/kernels/sweep_soft.py`,
`soft_merge: full`).

1. The factors, float64 against brute force: the soft conditional factor is the
   sum over e XOR p, and a merged plain member is the hard exclusion behind a
   binary symmetric channel (`bsc_llr`) in and out.
2. The kernels: the module's sections, the refusals, and the relay's rebatch
   under the soft kernels (cupy).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from cuda_ptx import entries, ptx

from alg_decoder.loss.masking import FROZEN_THR

# 1. The factors, float64.
# Transliterations of the kernels' device functions (soft messages, `bsc_llr`,
# `excl_messages`). LLRs are log(mu(+1) / mu(-1)), +1 = not fired.

#: A float or a float64 array: the factors' messages work elementwise.
Real = float | npt.NDArray[np.float64]


def _soft_mech(lam_X: Real, q: float, s: float) -> Real:
    qs = q * (1 - s) + (1 - q) * s
    llr: Real = np.logaddexp(np.log1p(-qs), np.log1p(-s) + lam_X) - np.logaddexp(
        np.log(qs), np.log(s) + lam_X
    )
    return llr


def _soft_var(lam_e: Real, q: float, s: float) -> Real:
    qs = q * (1 - s) + (1 - q) * s
    llr: Real = np.logaddexp(np.log1p(-s) + lam_e, np.log(s)) - np.logaddexp(
        np.log(qs), np.log1p(-qs) + lam_e
    )
    return llr


def _bsc_llr(lam: Real, s: Real) -> Real:
    llr: Real = np.logaddexp(np.log1p(-s) + lam, np.log(s)) - np.logaddexp(
        np.log(s) + lam, np.log1p(-s)
    )
    return llr


def _excl_messages(
    have_X: bool,
    lam_X: float,
    log_p: npt.NDArray[np.float64],
    lam_e: Real,
    log_p_empty: float,
) -> tuple[npt.NDArray[np.float64], float]:
    terms = log_p - lam_e
    base = np.logaddexp(lam_X, log_p_empty) if have_X else log_p_empty
    out = np.empty(len(log_p))
    for m in range(len(log_p)):
        others = np.logaddexp.reduce(np.delete(terms, m)) if len(log_p) > 1 else -np.inf
        out[m] = np.logaddexp(base, others) - log_p[m]
    to_X = -np.logaddexp(log_p_empty, np.logaddexp.reduce(terms))
    return out, to_X


def test_the_soft_common_factor_is_the_merge_with_the_transliterated_messages() -> None:
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(0.05, 0.95)
        s = np.exp(rng.uniform(np.log(1e-5), np.log(0.3)))
        # spins: +1 = not fired, -1 = fired. F_com(e, t): t = +1 forces e = +1.
        F = {(+1, +1): 1.0, (-1, +1): 0.0, (-1, -1): q, (+1, -1): 1 - q}
        P = {+1: 1 - s, -1: s}
        soft = {
            (ep, t): sum(
                F[(e, t)] * P[p] for e in (1, -1) for p in (1, -1) if e * p == ep
            )
            for ep in (1, -1)
            for t in (1, -1)
        }
        qs = q * (1 - s) + (1 - q) * s
        want = {(-1, -1): qs, (1, -1): 1 - qs, (-1, 1): s, (1, 1): 1 - s}
        for k in want:
            assert abs(soft[k] - want[k]) < 1e-15, k
        lam_t, lam_e = rng.normal(0, 4, 2)
        mu_t = {1: np.exp(lam_t), -1: 1.0}
        mu_e = {1: np.exp(lam_e), -1: 1.0}
        to_e = np.log(
            sum(soft[(1, t)] * mu_t[t] for t in (1, -1))
            / sum(soft[(-1, t)] * mu_t[t] for t in (1, -1))
        )
        to_t = np.log(
            sum(soft[(e, 1)] * mu_e[e] for e in (1, -1))
            / sum(soft[(e, -1)] * mu_e[e] for e in (1, -1))
        )
        worst = max(
            worst,
            abs(to_e - _soft_mech(lam_t, q, s)),
            abs(to_t - _soft_var(lam_e, q, s)),
        )
    assert worst < 1e-9, worst


def test_a_merged_exclusion_member_is_the_hard_factor_behind_a_channel() -> None:
    """
    Brute force over the merged variables against the kernel's composition.

    The composition is `bsc_llr` on a merged member's message in,
    `excl_messages`, and `bsc_llr` on its message out.
    """
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(1, 6))
        cond = bool(rng.random() < 0.5)
        p = rng.dirichlet(np.ones(n + 1))
        p_l, p_e = p[:n], p[n]
        s = np.where(
            rng.random(n) < 0.6, np.exp(rng.uniform(np.log(1e-4), np.log(0.4), n)), 0.0
        )
        lam = rng.normal(0, 3, n)  # into each merged variable e'
        lam_r = float(rng.normal(0, 3))  # into the conditioning rung
        confs = list(itertools.product((1, -1), repeat=n))
        rs = (1, -1) if cond else (-1,)

        # the factor over (r, e'), the dummies e summed out
        def F(r: int, ep: tuple[int, ...]) -> float:
            tot = 0.0
            for e in confs:
                fired = [k for k in range(n) if e[k] == -1]
                if r == 1:
                    w = 1.0 if not fired else 0.0
                else:
                    w = p_e if not fired else p_l[fired[0]] if len(fired) == 1 else 0.0
                if w:
                    tot += w * np.prod(
                        [s[k] if e[k] != ep[k] else 1 - s[k] for k in range(n)]
                    )
            return tot

        Fv = {(r, c): F(r, c) for r in rs for c in confs}

        def mu(k: int, v: int) -> float:
            return np.exp(lam[k]) if v == 1 else 1.0

        def mr(v: int) -> float:
            return (np.exp(lam_r) if v == 1 else 1.0) if cond else 1.0

        le = np.where(s > 0, _bsc_llr(lam, np.where(s > 0, s, 0.5)), lam)
        out, to_X = _excl_messages(cond, lam_r, np.log(p_l), le, np.log(p_e))
        got = np.where(s > 0, _bsc_llr(out, np.where(s > 0, s, 0.5)), out)
        for m in range(n):
            num, den = (
                sum(
                    Fv[(r, c)]
                    * mr(r)
                    * np.prod([mu(k, c[k]) for k in range(n) if k != m])
                    for r in rs
                    for c in confs
                    if c[m] == v
                )
                for v in (1, -1)
            )
            worst = max(worst, abs(got[m] - np.log(num / den)))
        if cond:
            z = {
                r: sum(
                    Fv[(r, c)] * np.prod([mu(k, c[k]) for k in range(n)]) for c in confs
                )
                for r in rs
            }
            worst = max(worst, abs(to_X - np.log(z[1] / z[-1])))
    assert worst < 1e-9, worst


def test_the_soft_section_compiles_only_when_on() -> None:
    """A sweep compiles the soft section's kernels if and only if it is on."""
    from alg_decoder.gpu.kernels.sources import SweepWidths, sweep_source

    widths = SweepWidths(24, 3, 16, 2)
    soft = entries(ptx(sweep_source(widths, ("soft",), frozen_thr=FROZEN_THR)))
    assert soft == {"chain_sweep_soft", "one_round_sweep_soft"}
    plain = entries(ptx(sweep_source(widths, frozen_thr=FROZEN_THR)))
    assert plain == {"chain_sweep", "one_round_sweep"}


# 2. The kernels in a tier (cupy).


@pytest.mark.gpu
def test_relay_rebatch_on_and_off_decode_alike_under_the_soft_kernels(
    cupy: Any,
) -> None:
    """
    The soft merge has no per-lane state, so a rebatch leaves every result as is.
    """
    from decode_contexts import r04_dem

    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks
    from alg_decoder.loss.soft_merge import FullMerge

    g = factor_graph(r04_dem())
    merge = FullMerge.of(g)
    rng = np.random.default_rng(6)
    meas_lost = rng.random((24, g.num_measurements)) < 0.02
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    prior, merges = merge.apply(llr)
    assert merges.sum() > 0
    # errors at a fifth of each shot's priors: most shots reach their quorum
    # in the first legs, so the relay rebatches while the others still decode
    # (a uniformly random syndrome never converges, and no lane would move)
    p = 0.2 / (1.0 + np.exp(np.clip(np.asarray(llr, dtype=np.float64), -30, 30)))
    err = (rng.random(p.shape) < p).astype(np.uint8)
    det_values = ((g.H_csr @ err.T).T % 2).astype(np.uint8)
    dc, dv = compute_degree_padding(g.H_csr)
    phase = RelayPhase("t", [(1.0, 0.0)], num_sets=4, leg_max_iter=20, gamma0_iters=10)
    outs: list[dict[str, Any]] = []
    for rebatch in (True, False):
        t2 = GpuRelayBP(
            g.H_csr, g.channel_llr_base, obs_matrix=g.L_csr, dc_pad=dc,
            dv_pad=dv, phase=phase, K=8, batch_size=32, rebatch=rebatch,
            rebatch_buckets=(8, 16), verbose=False, ladder_ctx=g, blend_alpha=1.0,
        )  # fmt: skip
        assert t2._sweeper is not None  # a ladder graph always has one
        t2._sweeper.enable_soft(merge.tables(g))
        outs.append(t2.run(det_values, prior, wire_active=wa))
        assert (t2.rebatch_events > 0) == rebatch  # else no lane moved
    for k in outs[0]:
        a, b = outs[0][k], outs[1][k]
        if isinstance(a, np.ndarray) and a.dtype != object:
            assert np.array_equal(a, b), k
    assert np.asarray(outs[0]["converged"]).any()


def test_soft_is_enabled_only_before_the_first_batch_at_blend_1_below_18() -> None:
    """
    With or without correlation patches.
    """
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu, SweepState

    sw = LadderSweepGpu.__new__(LadderSweepGpu)
    for patch in (None, SweepState()):
        sw._bufs, sw.blend_alpha, sw.max_out = {8: (None, None)}, 1.0, 17.0
        sw.frozen_thr = FROZEN_THR
        sw._mech = {} if patch is None else {"patch": patch}
        with pytest.raises(RuntimeError, match="after a batch"):
            sw.enable_soft({})
        sw._bufs, sw.blend_alpha = {}, 0.5
        with pytest.raises(ValueError, match="blend_alpha 1"):
            sw.enable_soft({})
        sw.blend_alpha, sw.max_out = 1.0, 20.0  # a live write at 20 would read frozen
        with pytest.raises(ValueError, match="max_out below FROZEN_THR"):
            sw.enable_soft({})
