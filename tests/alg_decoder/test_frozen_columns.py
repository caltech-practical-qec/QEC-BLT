"""
A frozen mechanism (a loss mechanism whose measurement reported no loss for this
shot) can never be activated.

The masking parks it at BIG_LLR (20), and no tier perturbation moves it:
- CPU: every leg of a shot with frozen mechanisms runs on the shot's trimmed
  graph, which omits them.
- GPU T1/T2: a prior >= FROZEN_THR (compiled as BIG_LLR_THR_C) pins the
  posterior at +20; T2 perturbs active mechanisms only.
- IP: p == 0 pins the variable to 0.
- The decoder refuses a context whose real prior would read as frozen
  (`masking.check_priors`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import local_configs
import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

from alg_decoder.contract import LADDER_MAX_OUT
from alg_decoder.gpu.relay_chunks import perturbed_prior_in
from alg_decoder.loss.masking import (
    FROZEN_THR,
    check_priors,
    ip_priors,
    llr_to_priors,
)

if TYPE_CHECKING:
    from alg_decoder.cpu.bp import BPLegsMixin
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.loss.graph import FactorGraph

#: what `_r04_stack` records of each kernel call: its graph (None: the full
#: graph) and its prior's width, per wrapper ("bp", "mem")
_Seen = dict[str, list[tuple[dict[str, Any] | None, int]]]

FROZEN_LLR = np.float32(20.0)


def _llr_with_frozen(
    n: int = 40, n_frozen: int = 10, seed: int = 0
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    llr = rng.uniform(3.0, 9.0, size=n).astype(np.float32)
    llr[-n_frozen:] = FROZEN_LLR
    return llr


@functools.lru_cache(maxsize=1)
def _r04_ctx() -> FactorGraph:
    """
    The r04 DEM's factor graph, built once per session: it is read-only
    everywhere it is used.
    """
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _r04_shots(
    ctx: FactorGraph, n_shots: int, seed: int, n_lost: int = 3
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    np.random.Generator,
]:
    """
    Per-shot masked priors for `n_shots` shots, each with `n_lost` lost chain
    wire measurements, as the GPU tiers hand the CPU stack: `(channel_llr, active,
    wire_active, rng)`.
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    lad_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(lad_meas, size=n_lost, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    active = cllr < FROZEN_THR
    return cllr, active, wa, rng


# The decoder: a context's real priors never read as frozen.


def test_a_prior_that_would_read_as_frozen_is_refused() -> None:
    def ctx(pauli: list[float], cond: list[float]) -> SimpleNamespace:
        # a stand-in with only the fields `check_priors` reads; the loss
        # mechanisms' base LLRs are BIG_LLR, which is not a real prior
        return SimpleNamespace(
            num_mech_pauli=len(pauli),
            channel_llr_base=np.array(pauli + [20.0] * len(cond), np.float32),
            cond_llr=np.array(cond, np.float32),
        )

    check_priors(ctx([3.0, -17.9], [5.0, -17.9]))
    check_priors(ctx([3.0], []))  # a lossless context
    for bad in (ctx([3.0, 18.0], [5.0]), ctx([3.0, -18.0], [5.0])):
        with pytest.raises(ValueError, match="Pauli"):
            check_priors(bad)
    for bad in (ctx([3.0], [18.0]), ctx([3.0], [-18.0])):
        with pytest.raises(ValueError, match="cond_llr"):
            check_priors(bad)


def test_the_decoder_refuses_a_context_whose_prior_would_read_as_frozen() -> None:
    import dataclasses

    from alg_decoder.decoder import Decoder
    from alg_decoder.dem_tools.map_to_context import lossless_context

    rng = np.random.default_rng(1)
    H = sp.csr_matrix((rng.random((12, 30)) < 0.2).astype(np.uint8))
    L = sp.csr_matrix((rng.random((1, 30)) < 0.3).astype(np.uint8))
    ctx = lossless_context(H, L, np.full(30, 1e-2))
    cfg = local_configs.named("lossfree_items_2026_10_q3")
    Decoder(cfg, ctx)
    llr = np.array(ctx.pauli_llr, np.float32)
    llr[4] = FROZEN_THR
    with pytest.raises(ValueError, match="would read it as a frozen mechanism"):
        Decoder(cfg, dataclasses.replace(ctx, pauli_llr=llr))


# CPU: the trimmed view.

#: Starved tiers so shots escalate through all five, and every perturbation
#: kind is on: scale != 1 and noise > 0 at tier 0, 2, 3, 4.
STARVED: dict[str, Any] = {
    "phase0_variants": [("std", 1.0, 0.0, 0), ("hot", 0.6, 0.3, 1000)],
    "phase0_iters": 2,
    "phase1_priors": [1.0, 0.7],
    "phase1_runs": 1,
    "phase1_iters": 2,
    "phase2_variants": [(0.8, 0.0), (1.0, 0.3)],
    "phase2_runs": 1,
    "phase2_iters": 2,
    "phase3_single_variants": [("a", 0.6, 2, 0.3, 0.99)],
    "phase3_n_seeds": 1,
    "phase3_relay": [("r", 0.7, 0.3, 1, 2, 0.99)],
}


def _r04_stack(
    monkeypatch: pytest.MonkeyPatch,
    tiers: dict[str, Any],
    seen: _Seen,
    n_shots: int = 2,
    seed: int = 3,
) -> tuple[
    CpuEngine,
    FactorGraph,
    npt.NDArray[np.uint8],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    """
    A CpuEngine with loss handling on the r04 DEM whose two C-kernel wrappers
    record the graph of every call, patched on the CLASS, so a full-graph leg
    is recorded (graph=None) rather than missed.
    """
    from alg_decoder.cpu.bp import BPLegsMixin

    for name, key in (("_call_bp_checkserial", "bp"), ("_relay_mem_kernel", "mem")):
        orig = getattr(BPLegsMixin, name)

        def rec(
            self: BPLegsMixin,
            det_values: npt.NDArray[np.uint8],
            prior: npt.NDArray[np.float32],
            *a: Any,
            graph: dict[str, Any] | None = None,
            _o: Callable[..., Any] = orig,
            _k: str = key,
            **k: Any,
        ) -> Any:
            seen[_k].append((graph, prior.size))
            return _o(self, det_values, prior, *a, graph=graph, **k)

        monkeypatch.setattr(BPLegsMixin, name, rec)
    ctx = _r04_ctx()
    cllr, active, _wa, rng = _r04_shots(ctx, n_shots=n_shots, seed=seed)
    det_values = rng.integers(0, 2, size=(n_shots, ctx.H_csr.shape[0])).astype(np.uint8)
    pri = llr_to_priors(cllr)
    dec = engine(ctx.H_csr, pri[0], tiers, L=ctx.L_csr, ladder_ctx=ctx)
    return dec, ctx, det_values, pri, active


def test_trim_view_is_only_for_decoders_with_a_ladder_context() -> None:
    ctx = _r04_ctx()
    cllr, active, *_ = _r04_shots(ctx, n_shots=1, seed=0)
    dec = engine(ctx.H_csr, llr_to_priors(cllr)[0], ladder_ctx=ctx)
    view = dec.trim_view(cllr[0])
    assert np.array_equal(view["keep"], np.flatnonzero(active[0]))
    # Without a ladder context a tiny prior is a real mechanism, not a masked
    # one: the engine keeps the full graph.
    plain = engine(ctx.H_csr, llr_to_priors(cllr)[0])
    assert plain.trim_view(cllr[0]) is None


@pytest.mark.parametrize(
    "mode,relay_kind", [("mask", "mem"), ("mask", "remix"), ("ladder", "mem")]
)
def test_no_cpu_kernel_call_sees_a_frozen_column(
    monkeypatch: pytest.MonkeyPatch, mode: str, relay_kind: str
) -> None:
    """
    In mask mode (every tier) and in ladder mode (the tier-2 mem relay
    included), no CPU kernel call sees a frozen column.
    """
    seen: _Seen = {"bp": [], "mem": []}
    tiers = {**STARVED, "loss_mode": mode, "phase2_relay_kind": relay_kind}
    if relay_kind == "mem":  # only the mem relay has a warm-up leg
        tiers["phase2_gamma0_iters"] = 2
    dec, ctx, det_values, pri, active = _r04_stack(monkeypatch, tiers, seen)
    r = decode_batch(dec, det_values, n_threads=1, per_shot_priors=pri)
    preds, methods = r.preds, r.methods
    calls = seen["bp"] + seen["mem"]
    if mode == "ladder":  # its other tiers run the ladder kernel, not these two
        calls = seen["mem"]
    assert calls and (bool(seen["mem"]) == (relay_kind == "mem"))
    for graph, width in calls:
        assert graph is not None, "a CPU leg decoded the FULL graph"
        assert width == graph["n_mech"] < ctx.num_mech
    assert not (preds.astype(bool) & ~active).any()
    assert "fail" in set(methods), set(methods)  # every tier ran


# GPU T2: the host-side prior build.


def _nB(llr: npt.NDArray[np.float32], n_shots: int = 3) -> npt.NDArray[np.float32]:
    return np.ascontiguousarray(np.tile(llr[:, None], (1, n_shots)))


def test_relay_prior_identity_entry_is_untouched() -> None:
    x = _nB(_llr_with_frozen())
    assert perturbed_prior_in(x, 1.0, 0.0, seeds=[1, 2, 3]) is x


@pytest.mark.parametrize("scale,noise", [(0.7, 0.0), (1.0, 0.2), (0.5, 0.4)])
def test_relay_prior_keeps_frozen_at_or_above_threshold(
    scale: float, noise: float
) -> None:
    x = _nB(_llr_with_frozen())
    fz = x >= FROZEN_THR
    out = perturbed_prior_in(x, scale, noise, seeds=[11, 12, 13])
    # Frozen: the masking's value, so the kernels' pin still fires.
    assert np.array_equal(out[fz], x[fz])
    # Active: never pushed into frozen territory.
    assert np.all(out[~fz] <= LADDER_MAX_OUT) and np.all(out[~fz] < FROZEN_THR)
    if noise == 0.0:
        assert np.allclose(out[~fz], x[~fz] * scale)
    else:
        assert not np.array_equal(out[:, 0], out[:, 1])  # one draw per lane


def test_relay_prior_clamps_a_scaled_up_active_column() -> None:
    x = _nB(np.array([16.0, 20.0], dtype=np.float32), n_shots=1)
    out = perturbed_prior_in(x, 1.2, 0.0, seeds=[0])
    assert out[0, 0] == np.float32(LADDER_MAX_OUT) and out[1, 0] == 20.0


# IP.


def test_ip_priors_zeroes_exactly_the_frozen_columns() -> None:
    llr = _llr_with_frozen()
    p = ip_priors(llr)
    fz = llr >= FROZEN_THR
    assert np.all(p[fz] == 0.0)
    assert np.array_equal(p[~fz], llr_to_priors(llr)[~fz])


def _ip_case() -> tuple[Any, npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    # Mechanism 0 alone explains detector values 111 at weight 20 (the frozen
    # value); mechanisms 1-3 explain them at 3 x 9.2 = 27.6. A pure min-weight
    # solve takes mechanism 0, which did not happen.
    H = sp.csr_matrix(
        np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.uint8)
    )
    det_values = np.array([[1, 1, 1]], dtype=np.uint8)
    llr = np.array([20.0, 9.2, 9.2, 9.2], dtype=np.float32)
    return H, det_values, llr


def test_ip_uses_a_merely_expensive_frozen_column() -> None:
    pytest.importorskip("gurobipy")
    from alg_decoder.ip import ip_rescue

    H, det_values, llr = _ip_case()
    corr, ok = ip_rescue(
        H, det_values, llr_to_priors(llr)[None], time_limit=30, progress_every=10**9
    )
    assert ok[0] and corr[0].tolist() == [1, 0, 0, 0]  # why the forbid exists


def test_ip_never_uses_a_forbidden_column() -> None:
    pytest.importorskip("gurobipy")
    from alg_decoder.ip import ip_rescue

    H, det_values, llr = _ip_case()
    hint = [np.array([1, 0, 0, 0], dtype=np.uint8)]  # a hint that uses it
    corr, ok = ip_rescue(
        H,
        det_values,
        ip_priors(llr)[None],
        hints=hint,
        time_limit=30,
        progress_every=10**9,
    )
    assert ok[0] and corr[0].tolist() == [0, 1, 1, 1]


def test_ip_reports_failure_rather_than_use_a_forbidden_column() -> None:
    pytest.importorskip("gurobipy")
    from alg_decoder.ip import ip_rescue

    H = sp.csr_matrix(np.array([[1, 0], [1, 1]], dtype=np.uint8))
    det_values = np.array(
        [[1, 0]], dtype=np.uint8
    )  # needs mechanism 0, which is forbidden
    llr = np.array([20.0, 9.2], dtype=np.float32)
    corr, ok = ip_rescue(
        H, det_values, ip_priors(llr)[None], time_limit=30, progress_every=10**9
    )
    assert not ok[0] and not corr[0].any()


# GPU T1: the hard freeze.


def test_freeze_constants_agree_across_tiers() -> None:
    from alg_decoder.gpu import bp, relay
    from alg_decoder.gpu.kernels import sources
    from alg_decoder.loss.masking import BIG_LLR

    # both decoders compile the threshold from its one definition (the
    # masking's): their engines pass it to the sources, which define it
    assert bp.FROZEN_THR == relay.FROZEN_THR == FROZEN_THR < BIG_LLR
    define = f"#define BIG_LLR_THR_C {float(FROZEN_THR)!r}f\n"
    bp_src = sources.bp_source(8, 4, frozen_thr=FROZEN_THR, remove_frozen=False)
    relay_src = sources.relay_source(
        8, 4, frozen_thr=FROZEN_THR, var_warps=1, remove_frozen=False
    )
    assert define in bp_src and define in relay_src
    assert bp.LADDER_MAX_OUT == relay.LADDER_MAX_OUT < FROZEN_THR
    assert bp.LLR_MAX == relay.LLR_MAX == BIG_LLR


def test_bp_frozen_columns_cannot_flip(cupy: ModuleType) -> None:
    """
    Detector values are MADE from impossible mechanisms, so check evidence
    pushes on the mechanisms the pin protects. A T1 that priced them at LLR 20
    would let that evidence through.
    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding

    ctx = _r04_ctx()
    n_shots = 8
    cllr, active, wa, rng = _r04_shots(ctx, n_shots=n_shots, seed=1)
    frozen = cllr >= FROZEN_THR
    err = np.zeros_like(frozen, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(np.flatnonzero(frozen[b]), size=4, replace=False)] = 1
        err[b, rng.choice(ctx.num_mech_pauli, size=2, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)

    dc, dv = compute_degree_padding(ctx.H_csr)
    t1 = GpuBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        dc_pad=dc,
        dv_pad=dv,
        K=16,
        return_posterior=True,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
    )
    assert t1._sweeper.max_out == LADDER_MAX_OUT
    out = t1.run(det_values, cllr, wire_active=wa)
    post = out["posterior_llr"]
    assert np.all(post[frozen] == FROZEN_LLR), "a frozen mechanism moved"
    assert not out["correction"][frozen].any()
