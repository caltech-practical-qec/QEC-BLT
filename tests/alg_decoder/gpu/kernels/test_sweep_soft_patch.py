"""
The soft-conditional merge with correlation patches: both sections of
`cuda/sweep.cuh` in one module, the soft arguments before the patch ones.

Checks the composed module's kernels and argument order (no GPU), and T1 and T2
on the Steane memory's correlated DEM under `soft_merge: full`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from cuda_ptx import entries, ptx

from alg_decoder.loss.loss_model import LossModel
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.decoder import CascadeResult

CORRELATION = LossModel(correlation_patches=True)


# 1. The source (no GPU).


def test_the_composed_module_has_each_kernel_once() -> None:
    """
    With both mechanisms on, the module's kernels are the composed sweep's
    two and the patches' own; no plain or single-mechanism kernel.
    """
    from alg_decoder.gpu.kernels.sources import (
        SweepWidths,
        sweep_kernel_names,
        sweep_source,
    )

    both = ("soft", "patch")
    for widths in (SweepWidths(38, 3, 16, 1), SweepWidths(64, 3, 32, 4)):
        got = entries(ptx(sweep_source(widths, both, frozen_thr=FROZEN_THR)))
        assert got == {*sweep_kernel_names(both), "patch_msgs", "patch_mark"}


def test_the_patch_arguments_follow_the_soft_ones() -> None:
    """
    Both kernels take the soft section's arguments, then the patch section's,
    the order in which `LadderSweepGpu.emit` appends them.
    """
    from alg_decoder.gpu.kernels.sources import SWEEP_MECHANISMS, load

    assert tuple(SWEEP_MECHANISMS) == ("soft", "patch")
    src = load("sweep")
    for kernel in ("CHAIN_SWEEP(", "ONE_ROUND_SWEEP("):
        sig = src[src.index(f"__global__ void {kernel}") :]
        sig = sig[: sig.index(") {")]
        assert sig.index("#if SWEEP_SOFT") < sig.index("#if SWEEP_PATCH"), kernel


# 2. T1 and T2 under the full merge on a correlated DEM (cupy).


def _graph() -> Any:
    from decode_contexts import steane_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(steane_dem(), CORRELATION)


def _shots(
    g: Any, n_shots: int, seed: int, *, n_wire: int = 6, n_pair: int = 6
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.uint8], npt.NDArray[Any], Any]:
    """
    Shots that lose `n_wire` random wires and both wires of `n_pair` pairs
    (so pairs are active), errors drawn from their own priors.
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, g.num_measurements), dtype=bool)
    for b in range(n_shots):
        meas_lost[b, rng.choice(g.wire_meas, size=n_wire, replace=False)] = True
        k = rng.choice(g.corr.num_pairs, size=n_pair, replace=False)
        meas_lost[b, g.wire_meas[g.corr.wire[k]].ravel()] = True
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    p = 1.0 / (1.0 + np.exp(np.asarray(llr, dtype=np.float64)))
    err = (rng.random(p.shape) < p).astype(np.uint8)
    det_values = (g.H_csr @ err.T % 2).T.astype(np.uint8)
    return meas_lost, det_values, llr, wa


def _active(g: Any, wa: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    return np.asarray(wa[g.corr.wire[:, 0]] & wa[g.corr.wire[:, 1]])


def _merges(result: CascadeResult) -> int:
    n = 0
    for s in result.stats:
        for dev in (getattr(s, "work", None) or {}).values():
            for w in dev.values() if isinstance(dev, dict) else ():
                n += int(w.get("merges", 0)) if isinstance(w, dict) else 0
    return n


@pytest.mark.slow
@pytest.mark.gpu
def test_bp_and_t2_decode_a_correlated_dem_under_the_full_merge(cupy: Any) -> None:
    """
    Production's GPU stages with `soft_merge: full` on shots with active pairs.

    Both accept, every accepted correction reproduces its detector values, and
    no merged (frozen) Pauli is ever in one.
    """
    from decode_contexts import steane_dem
    from legacy_specs import config_of, production

    from alg_decoder.decoder import Decoder
    from alg_decoder.loss.soft_merge import FullMerge

    stages = [
        {**s, "knobs": {**s["knobs"], "soft_merge": "full"}}
        for s in production({"n_iters": 30})
        if s["kind"].startswith("gpu_")
    ]
    cfg = config_of(stages, blend_alpha=1.0, loss_model={"correlation_patches": True})
    dec = Decoder(cfg, steane_dem())
    g = dec.graph
    assert g is not None
    meas_lost, det_values, llr, wa = _shots(g, 48, seed=7)
    assert _active(g, wa).any(axis=0).all()
    res = dec.decode(det_values, meas_lost, project=False).result
    tier = np.asarray(res.accept_tier)
    ok = tier != "none"
    assert (tier == "T1").any() and (tier == "T2").any(), np.unique(tier)
    corr = np.asarray(res.corrections).astype(np.uint8)
    assert np.array_equal((g.H_csr @ corr[ok].T % 2).T, det_values[ok])
    merged = (FullMerge.of(g).apply(llr)[0] >= FROZEN_THR) & (llr < FROZEN_THR)
    assert merged.any() and not corr[merged].any()
    assert _merges(res) > 0


@pytest.mark.slow
@pytest.mark.gpu
def test_relay_rebatch_carries_the_patch_state_under_the_soft_kernels(
    cupy: Any,
) -> None:
    """
    T2 on a correlated graph with the composed kernels: rebatch on and off
    decode identically (the patch state moves with its lanes; the soft merge
    has none to move).
    """
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase
    from alg_decoder.loss.soft_merge import FullMerge

    g = _graph()
    # lighter losses: lanes converge at different legs, so the batch rebatches
    _lost, det_values, llr, wa = _shots(g, 24, seed=1, n_wire=3, n_pair=3)
    merge = FullMerge.of(g)
    prior, merges = merge.apply(llr)
    assert merges.sum() > 0 and _active(g, wa).any(axis=0).all()
    dc, dv = compute_degree_padding(g.H_csr)
    phase = RelayPhase("t", [(1.0, 0.0)], num_sets=4, leg_max_iter=60, gamma0_iters=10)
    outs: list[dict[str, Any]] = []
    for rebatch in (True, False):
        t2 = GpuRelayBP(
            g.H_csr, g.channel_llr_base, obs_matrix=g.L_csr, dc_pad=dc,
            dv_pad=dv, phase=phase, K=8, batch_size=32, rebatch=rebatch,
            rebatch_buckets=(8, 16), verbose=False, ladder_ctx=g, blend_alpha=1.0,
        )  # fmt: skip
        sw = t2._sweeper
        assert sw is not None  # a ladder graph always has one
        sw.enable_soft(merge.tables(g))
        assert sw.mechanisms == ("soft", "patch")
        # (old n_shots, new n_shots) of each rebatch's patch-state permutation
        carried: list[tuple[int, int]] = []

        def permute(
            old: int,
            new: int,
            order: Any,
            f: Callable[[int, int, Any], None] = sw.permute_patch_state,
            seen: list[tuple[int, int]] = carried,
        ) -> None:
            seen.append((old, new))
            f(old, new, order)

        # a spy on the instance, over the method mypy reads as fixed
        sw.permute_patch_state = permute  # type: ignore[method-assign,assignment]
        outs.append(t2.run(det_values, prior, wire_active=wa))
        assert bool(carried) == rebatch, carried
    n = 0
    for k in outs[0]:
        a, b = outs[0][k], outs[1][k]
        if isinstance(a, np.ndarray) and a.dtype != object:
            assert np.array_equal(a, b), k
            n += 1
    assert n and np.asarray(outs[0]["converged"]).any()
