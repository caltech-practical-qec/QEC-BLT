"""
The GPU tiers' correlation patches (`gpu/kernels/sweep_patch.py`): the patched
module's kernels, T2's rebatch carrying the patch state, and T1 and T2 decoding
a correlated DEM end to end.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from cuda_ptx import entries, ptx

from alg_decoder.loss.loss_model import LossModel
from alg_decoder.loss.masking import FROZEN_THR

CORRELATION = LossModel(correlation_patches=True)


def test_the_patched_module_has_the_patch_kernels() -> None:
    from alg_decoder.gpu.kernels.sources import SweepWidths, sweep_source

    src = sweep_source(SweepWidths(38, 3, 16, 1), ("patch",), frozen_thr=FROZEN_THR)
    assert entries(ptx(src)) == {
        "chain_sweep_patched",
        "one_round_sweep_patched",
        "patch_msgs",
        "patch_mark",
    }


def _graph() -> Any:
    """The Steane memory's factor graph, every pair on its locations."""
    from decode_contexts import steane_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(steane_dem(), CORRELATION)


def _patched_shots(
    g: Any, n_shots: int, seed: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[Any], npt.NDArray[Any]]:
    """
    Shots whose lost wires share correlated gates (their pairs are active),
    with errors drawn from their priors (most converge, some stay live).
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = rng.random((n_shots, g.num_measurements)) < 0.01
    for b in range(n_shots):
        k = rng.choice(g.corr.num_pairs, size=6, replace=False)
        meas_lost[b, g.wire_meas[g.corr.wire[k]].ravel()] = True
    cllr, wa = loss_masks(g, meas_lost, blend_alpha=0.0)
    # errors at 0.35 times each shot's priors: most shots reach their quorum
    # in the first legs, so the relay rebatches while the others still decode
    # (a uniformly random syndrome never converges, and no lane would move)
    p = 0.35 / (1.0 + np.exp(np.clip(np.asarray(cllr, dtype=np.float64), -30, 30)))
    err = (rng.random(p.shape) < p).astype(np.uint8)
    det_values = ((g.H_csr @ err.T).T % 2).astype(np.uint8)
    return det_values, cllr, wa


@pytest.mark.slow
def test_relay_rebatch_carries_the_patch_state(cupy: Any) -> None:
    """
    T2 on a correlated graph decodes identically with rebatch on and off.

    A rebatch that left the patch state behind would hand lanes another shot's
    messages.
    """
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    g = _graph()
    dc, dv = compute_degree_padding(g.H_csr)
    phase = RelayPhase("t", [(1.0, 0.0)], num_sets=4, leg_max_iter=20, gamma0_iters=10)
    det_values, cllr, wa = _patched_shots(g, 24, seed=1)
    active = wa[g.corr.wire[:, 0]] & wa[g.corr.wire[:, 1]]
    assert active.any(axis=0).all(), "a shot with no active pair"
    outs: list[dict[str, Any]] = []
    for rebatch in (True, False):
        t2 = GpuRelayBP(
            g.H_csr, g.channel_llr_base, obs_matrix=g.L_csr, dc_pad=dc,
            dv_pad=dv, phase=phase, K=8, batch_size=32, rebatch=rebatch,
            rebatch_buckets=(8, 16), verbose=False, ladder_ctx=g, blend_alpha=1.0,
        )  # fmt: skip
        assert t2._sweeper is not None and t2._sweeper.mechanisms == ("patch",)
        outs.append(t2.run(det_values, cllr, wire_active=wa))
        assert (t2.rebatch_events > 0) == rebatch  # else nothing was carried
    for k in outs[0]:
        a, b = outs[0][k], outs[1][k]
        if isinstance(a, np.ndarray) and a.dtype != object:
            assert np.array_equal(a, b), k
    assert np.asarray(outs[0]["converged"]).any()


@pytest.mark.slow
def test_the_gpu_stages_decode_a_correlated_dem(cupy: Any) -> None:
    """
    T1 then T2 through the production stage builder on a correlated DEM's
    `DemContext`, on shots with active pairs: it decodes.
    """
    from decode_contexts import steane_dem
    from legacy_specs import config_of, production

    from alg_decoder.decoder import Decoder

    stages = [s for s in production({"n_iters": 10}) if s["kind"].startswith("gpu_")]
    cfg = config_of(stages, blend_alpha=1.0, loss_model={"correlation_patches": True})
    dec = Decoder(cfg, steane_dem())
    assert dec.graph is not None and dec.graph.corr is not None
    rng = np.random.default_rng(2)
    meas_lost = rng.random((16, dec.graph.num_measurements)) < 0.01
    det = np.zeros((16, dec.graph.H_csr.shape[0]), dtype=np.uint8)  # trivial values
    out = dec.decode(det, meas_lost, project=False)
    assert not np.asarray(out.result.corrections).any()
