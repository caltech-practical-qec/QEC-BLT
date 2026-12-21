"""
The C-level memory relay and its plain-BP equivalence.

The plain and relay entry points share one implementation (`gamma == NULL` is
plain BP), so the relay must not move plain BP; and `relay_kind` `mem` and
`remix` must decode differently.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.cpu.bp import LegContext
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.cpu.strategies import P2QuorumRelay
    from alg_decoder.loss.graph import FactorGraph


def _code(seed: int = 1, n_c: int = 48, n_v: int = 80, density: float = 0.07) -> Any:
    """A random DEM check matrix (CSR), no check empty."""
    rng = np.random.default_rng(seed)
    H = (rng.random((n_c, n_v)) < density).astype(np.uint8)
    H[H.sum(axis=1) == 0, 0] = 1  # no empty checks
    return sp.csr_matrix(H)


H = _code()
PRIORS = np.full(H.shape[1], 5e-3)
L = sp.csr_matrix((np.arange(H.shape[1]) < 4).astype(np.uint8)[None, :])


def _det_values(n: int = 24, p: float = 0.03, seed: int = 7) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    err = (rng.random((n, H.shape[1])) < p).astype(np.uint8)
    return cast("npt.NDArray[np.uint8]", ((err @ H.toarray().T) % 2).astype(np.uint8))


def _buffers(dec: CpuEngine) -> LegContext:
    """A shot's leg context on the full graph, its scratch zeroed."""
    from alg_decoder.cpu.bp import LegContext

    return LegContext(
        np.zeros(dec.num_mech, dtype=np.float32),
        np.zeros(dec.nnz, dtype=np.float32),
        np.zeros(dec.num_detectors, dtype=np.int32),
        np.zeros(dec.num_mech, dtype=np.uint8),
    )


def test_relay_leg_runs_and_reports_sanely() -> None:
    dec = engine(H, PRIORS)
    det_values = _det_values(1)[0]
    gamma = np.full(dec.num_mech, np.float32(0.1))
    alpha = dec._alpha_for(40, 0.99, 5.0)
    conv, res, llr = dec._call_relay_mem(
        det_values,
        dec.test_channel_llr.astype(np.float32),
        40,
        alpha,
        3,
        _buffers(dec),
        gamma,
        None,
        False,
    )
    assert isinstance(conv, bool)
    assert 0 <= res <= dec.num_detectors
    assert llr.shape == (dec.num_mech,) and np.all(np.isfinite(llr))


def test_warm_start_changes_the_leg() -> None:
    """`m_init` reaches the kernel."""
    dec = engine(H, PRIORS)
    det_values = _det_values(1)[0]
    gamma = np.full(dec.num_mech, np.float32(0.5))
    alpha = dec._alpha_for(20, 0.99, 5.0)
    prior = dec.test_channel_llr.astype(np.float32)
    _, _, cold = dec._call_relay_mem(
        det_values, prior, 20, alpha, 3, _buffers(dec), gamma, None, False
    )
    warm_init = np.full(dec.num_mech, -3.0, dtype=np.float32)
    _, _, warm = dec._call_relay_mem(
        det_values, prior, 20, alpha, 3, _buffers(dec), gamma, warm_init, False
    )
    assert not np.allclose(cold, warm)


def test_gamma_zero_reproduces_plain_bp() -> None:
    """
    gamma=0 makes Lambda(t) = Lambda0 for all t, i.e. plain BP.

    Equal to float tolerance, not bitwise: -ffast-math may reassociate
    `llr += lam - lambda_prev`, which is not a no-op in float32.
    """
    dec = engine(H, PRIORS)
    det_values = _det_values(1)[0]
    alpha = dec._alpha_for(30, 0.99, 5.0)
    prior = dec.test_channel_llr.astype(np.float32)
    plain = dec._call_bp(det_values, prior, 30, alpha, 5, _buffers(dec))
    relayed = dec._call_relay_mem(
        det_values,
        prior,
        30,
        alpha,
        5,
        _buffers(dec),
        np.zeros(dec.num_mech, dtype=np.float32),
        None,
        False,
    )
    assert plain[0] == relayed[0] and plain[1] == relayed[1]
    np.testing.assert_allclose(plain[2], relayed[2], rtol=1e-5, atol=1e-4)


def _p2(dec: CpuEngine) -> P2QuorumRelay:
    from alg_decoder.cpu.strategies import P2QuorumRelay

    return next(r for r in dec._stack if isinstance(r, P2QuorumRelay))


def test_mem_and_remix_are_different_algorithms() -> None:
    """
    Compared at the relay level: on this easy code every shot converges at
    tier 0, so a full decode never reaches tier 2.
    """
    dec_remix = engine(H, PRIORS, {"phase2_relay_kind": "remix"})
    dec_mem = engine(H, PRIORS, {"phase2_relay_kind": "mem"})
    # the runner picks _relay_bp or _relay_bp_mem at run time
    assert _p2(dec_remix).relay_kind == "remix"
    assert _p2(dec_mem).relay_kind == "mem"

    det_values = _det_values(1)[0]
    alpha = dec_mem._alpha_for(40, 0.99, 5.0)
    args = (det_values, 1.0, 6, 40, alpha, 17, 0)
    cl = dec_remix.test_channel_llr.astype(np.float32)
    _, _, _, llr_remix = dec_remix._relay_bp(*args, _buffers(dec_remix), cl)
    p2 = _p2(dec_mem)
    _, _, _, llr_mem = dec_mem._relay_bp_mem(
        *args, _buffers(dec_mem), cl, alpha_max=p2.alpha_max, tau=p2.tau, mem=p2.mem
    )
    if llr_remix is None or llr_mem is None:
        pytest.skip("both relays converged; no posterior to compare")
    assert not np.allclose(llr_remix, llr_mem), (
        "the two mechanisms produced the same posterior; check that "
        "relay_kind actually selects a different leg function"
    )


def test_mem_decodes_correctly_on_easy_shots() -> None:
    """The mem relay decodes weight-1 errors correctly."""
    mem = engine(H, PRIORS, {"phase2_relay_kind": "mem"})
    rng = np.random.default_rng(3)
    err = np.zeros((16, H.shape[1]), dtype=np.uint8)
    for i in range(16):  # weight-1 errors: trivially decodable
        err[i, rng.integers(H.shape[1])] = 1
    det_values = ((err @ H.toarray().T) % 2).astype(np.uint8)
    r = decode_batch(mem, det_values, n_threads=2)
    pred, conv = r.preds, r.converged
    assert conv.all(), "weight-1 errors must all converge"
    resid = (pred @ H.toarray().T) % 2
    np.testing.assert_array_equal(
        resid, det_values, err_msg="detector values not reproduced"
    )


def test_a_frozen_column_never_reaches_the_mem_relay(
    dem_graph: FactorGraph, lossy_llr: Callable[..., npt.NDArray[np.float32]]
) -> None:
    """
    A loss mechanism the shot's masking froze is not in its graph: every mem
    leg decodes the shot's trimmed view, so warm starts cannot drag it off,
    and its posterior reads back as a confident "no error" (BIG_LLR).
    """
    from alg_decoder.loss.masking import BIG_LLR, llr_to_priors

    ctx = dem_graph
    dec = engine(
        ctx.H_csr,
        llr_to_priors(ctx.channel_llr_base),
        {"phase2_relay_kind": "mem"},
        L=ctx.L_csr,
        ladder_ctx=ctx,
    )
    cl = lossy_llr(ctx, dtype=np.float32)
    frozen = cl >= FROZEN_THR
    assert frozen.any() and not frozen.all()
    legs = dec._new_buffers()
    legs.view = dec.trim_view(cl)
    assert legs.view["n_mech"] == int((~frozen).sum()), "the view drops them"
    err = np.zeros(cl.size, dtype=np.uint8)
    err[np.random.default_rng(5).choice(ctx.num_mech_pauli, 4, replace=False)] = 1
    det_values = np.ascontiguousarray(ctx.H_csr @ err % 2, dtype=np.uint8)
    p2 = _p2(dec)
    conv, corr, _res, llr = dec._relay_bp_mem(
        det_values,
        1.0,
        3,
        20,
        dec._alpha_for(20, 0.99, 5.0),
        11,
        0,
        legs,
        channel_llr=cl,
        alpha_max=p2.alpha_max,
        tau=p2.tau,
        mem=p2.mem,
    )
    assert llr is not None
    assert np.all(llr[frozen] == np.float32(BIG_LLR))
    if conv:
        assert not corr[frozen].any(), "a correction never has a frozen mechanism"


@pytest.mark.parametrize("kind", ["remix", "mem"])
def test_quorum_composes_with_both_mechanisms(kind: str) -> None:
    """Acceptance and mechanism are orthogonal knobs; both combinations run."""
    dec = engine(H, PRIORS, {"phase2_relay_kind": kind, "phase2_quorum": 3}, L=L)
    pred = decode_batch(dec, _det_values(8), n_threads=2).preds
    assert pred.shape == (8, H.shape[1])


def test_bad_mechanism_name_raises() -> None:
    with pytest.raises(ValueError, match="relay_kind must be"):
        engine(H, PRIORS, {"phase2_relay_kind": "nope"})
