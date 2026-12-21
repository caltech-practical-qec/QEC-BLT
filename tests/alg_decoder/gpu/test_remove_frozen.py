"""
`remove_frozen`: GPU T1/T2 take a frozen mechanism out of BP exactly.

A frozen mechanism pinned at PIN_INF is never a check minimum and always sign +,
so the decode cannot depend on where its column sits in H. The tests rewire the
mechanisms frozen in every shot onto other checks and require the same decode;
pinned at LLR_MAX (the knob off), the rewiring moves the posteriors.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph


@functools.lru_cache(maxsize=1)
def _ctx() -> FactorGraph:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _shots(
    ctx: FactorGraph, n_shots: int, seed: int, n_lost: int = 3, n_err: int = 4
) -> tuple[npt.NDArray[Any], ...]:
    """
    Masked per-shot priors and detector values of a few live (Pauli) errors.
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    chain_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(chain_meas, size=n_lost, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    err = np.zeros(cllr.shape, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(ctx.num_mech_pauli, size=n_err, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    return det_values, cllr, wa


def _rewired(
    H: sp.csr_matrix, cols: npt.NDArray[np.integer[Any]], seed: int
) -> sp.csr_matrix:
    """
    H with every one of `cols` moved onto a few random checks.

    Most checks lose all of theirs; spread over all checks, the LLR_MAX-pinned
    mechanisms would drag each minimum identically and the rewiring would not show.
    """
    rng = np.random.default_rng(seed)
    H = sp.csc_matrix(H, dtype=np.uint8, copy=True)
    deg = np.diff(H.indptr)[cols]
    pool = rng.choice(H.shape[0], size=int(deg.max()) + 8, replace=False)
    rows, cidx = [], []
    keep = np.ones(H.shape[1], dtype=bool)
    keep[cols] = False
    for c in cols:
        deg = H.indptr[c + 1] - H.indptr[c]
        rows.append(rng.choice(pool, size=deg, replace=False))
        cidx.append(np.full(deg, c))
    moved = sp.csc_matrix(
        (
            np.ones(sum(map(len, rows)), dtype=np.uint8),
            (np.concatenate(rows), np.concatenate(cidx)),
        ),
        shape=H.shape,
    )
    kept = H @ sp.diags(keep.astype(np.uint8), dtype=np.uint8)
    return (kept + moved).tocsr()


def _t1(
    H: sp.csr_matrix, ctx: FactorGraph, *, remove_frozen: bool, algorithm: str
) -> GpuBP:
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding

    dc, dv = compute_degree_padding(H)
    return GpuBP(
        H,
        ctx.channel_llr_base,
        dc_pad=dc,
        dv_pad=dv,
        K=16,
        n_iters=12,
        algorithm=algorithm,
        return_posterior=True,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
        remove_frozen=remove_frozen,
    )


def _t2(
    H: sp.csr_matrix, ctx: FactorGraph, *, remove_frozen: bool, n_shots: int
) -> GpuRelayBP:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    dc, dv = compute_degree_padding(H)
    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=4, quorum=1, leg_max_iter=8, gamma0_iters=8
    )
    return GpuRelayBP(
        H,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        dc_pad=dc,
        dv_pad=dv,
        phase=phase,
        K=8,
        batch_size=n_shots,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
        remove_frozen=remove_frozen,
    )


def _batch(n_shots: int = 8, seed: int = 0) -> tuple[Any, ...]:
    """
    Shots whose detector values also carry a few mechanisms frozen in every shot.

    Their checks then disagree with them, so an LLR_MAX-pinned mechanism sets minima.
    """
    ctx = _ctx()
    det_values, cllr, wa = _shots(ctx, n_shots, seed)
    everywhere = np.flatnonzero((cllr >= FROZEN_THR).all(axis=0))
    assert everywhere.size > 100, "too few mechanisms frozen in every shot"
    rng = np.random.default_rng(seed + 100)
    err = np.zeros(cllr.shape, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(everywhere, size=3, replace=False)] = 1
    det_values = (det_values + (ctx.H_csr @ err.T % 2).T) % 2
    return ctx, det_values.astype(np.uint8), cllr, wa, everywhere


@pytest.mark.parametrize("algorithm", ["min_sum", "hybrid"])
def test_bp_decode_ignores_where_frozen_columns_sit(cupy: Any, algorithm: str) -> None:
    ctx, det_values, cllr, wa, cols = _batch()
    H2 = _rewired(ctx.H_csr, cols, seed=1)
    live = np.ones(cllr.shape[1], dtype=bool)
    live[cols] = False

    outs = {}
    for rf in (True, False):
        for name, H in (("H", ctx.H_csr), ("H2", H2)):
            t1 = _t1(H, ctx, remove_frozen=rf, algorithm=algorithm)
            outs[rf, name] = t1.run(det_values, cllr, wire_active=wa)

    a, b = outs[True, "H"], outs[True, "H2"]
    assert np.array_equal(a["correction"], b["correction"])
    assert np.array_equal(a["converged"], b["converged"])
    pa, pb = a["posterior_llr"][:, live], b["posterior_llr"][:, live]
    if algorithm == "min_sum":
        assert np.array_equal(pa, pb)
    else:
        # Removal is exact here too (a pinned mechanism's g is 0), but the
        # rewiring changes check degrees and so the float grouping of the sum of
        # g across warps; the exclusion `total - g` amplifies that rounding in
        # near-saturated messages.
        assert np.max(np.abs(pa - pb)) < 0.5
    # pinned at 20 the mechanisms still drag the minima of the checks they sit on
    c, d = outs[False, "H"], outs[False, "H2"]
    assert not np.array_equal(c["posterior_llr"][:, live], d["posterior_llr"][:, live])


def test_relay_decode_ignores_where_frozen_columns_sit(cupy: Any) -> None:
    ctx, det_values, cllr, wa, cols = _batch(n_shots=8, seed=2)
    H2 = _rewired(ctx.H_csr, cols, seed=3)
    live = np.ones(cllr.shape[1], dtype=bool)
    live[cols] = False
    outs = {}
    for rf in (True, False):
        for name, H in (("H", ctx.H_csr), ("H2", H2)):
            t2 = _t2(H, ctx, remove_frozen=rf, n_shots=len(det_values))
            outs[rf, name] = t2.run(det_values, cllr, wire_active=wa)
    a, b = outs[True, "H"], outs[True, "H2"]
    assert a["converged"].any()
    assert np.array_equal(a["converged"], b["converged"])
    assert np.array_equal(a["correction"], b["correction"])
    assert np.array_equal(a["posterior_llr"][:, live], b["posterior_llr"][:, live])
    # pinned at LLR_MAX the mechanisms still drag the minima of their checks
    c, d = outs[False, "H"], outs[False, "H2"]
    assert not np.array_equal(c["posterior_llr"][:, live], d["posterior_llr"][:, live])


def test_frozen_columns_read_llr_max_and_never_flip(cupy: Any) -> None:
    """
    Removed mechanisms never enter a correction and report LLR_MAX, not PIN_INF.

    The detector values are made from frozen mechanisms, so they push on them.
    """
    from alg_decoder.gpu.kernels.common import LLR_MAX

    ctx = _ctx()
    n_shots = 8
    _syn, cllr, wa = _shots(ctx, n_shots, seed=4)
    rng = np.random.default_rng(5)
    frozen = cllr >= FROZEN_THR
    err = np.zeros(cllr.shape, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(np.flatnonzero(frozen[b]), size=4, replace=False)] = 1
        err[b, rng.choice(ctx.num_mech_pauli, size=2, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)

    t1 = _t1(ctx.H_csr, ctx, remove_frozen=True, algorithm="hybrid")
    out = t1.run(det_values, cllr, wire_active=wa)
    assert np.all(out["posterior_llr"][frozen] == LLR_MAX)
    assert not out["correction"][frozen].any()

    t2 = _t2(ctx.H_csr, ctx, remove_frozen=True, n_shots=n_shots)
    out = t2.run(det_values, cllr, wire_active=wa)
    assert np.all(out["posterior_llr"][frozen] == LLR_MAX)
    assert not out["correction"][frozen].any()
