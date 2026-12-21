"""
The full-shot projection (`ShotBatch.project`): a full-shot decode
(`decoder.Decoder.decode(project=True)`, what `AlgFullShotDecoder` runs) takes
its accepts as observables computed on the device, and predicts what the same
decoder keeping its corrections predicts.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from legacy_specs import config_of

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

CASCADE = [
    {"kind": "gpu_bp", "name": "T1A", "knobs": {"iters": 8, "chunk_size": 24}},
    {
        "kind": "gpu_bp",
        "name": "T1B",
        "knobs": {"iters": 12, "latch_every": 1, "prior_scale": 0.9, "chunk_size": 8},
    },
    {"kind": "gpu_relay", "name": "T2", "knobs": {"num_sets": 8, "leg_max_iter": 60}},
]


def test_projected_predictions_are_the_corrections_predictions(
    cupy: ModuleType, dem_ctx: DemContext, dem_graph: FactorGraph
) -> None:
    from alg_decoder.decoder import Decoder
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(20261101)
    n_shots = 60
    meas_lost = np.zeros((n_shots, dem_ctx.num_measurements), dtype=bool)
    lad = np.unique(dem_graph.wire_meas[dem_graph.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(lad, size=3, replace=False)] = True
    llr = loss_masks(dem_graph, meas_lost, blend_alpha=0.0)[0]
    p = np.clip(1.6 / (1.0 + np.exp(llr)), 0.0, 0.5)
    err = (rng.random(p.shape, dtype=np.float32) < p).astype(np.uint8)
    det = ((dem_ctx.H_csr @ err.T).T % 2).astype(np.uint8)
    cfg = config_of(CASCADE, blend_alpha=1.0)
    want = Decoder(cfg, dem_ctx).decode(det, meas_lost, project=False)
    got = Decoder(cfg, dem_ctx).decode(det, meas_lost, project=True)
    np.testing.assert_array_equal(got.obs, want.obs)
    np.testing.assert_array_equal(got.result.failed, want.result.failed)
    np.testing.assert_array_equal(got.result.accept_tier, want.result.accept_tier)
    # not vacuous: both T1s and the relay accepted, and some observable flipped
    assert {"T1A", "T1B", "T2"} <= set(map(str, want.result.accept_tier))
    assert want.obs.any()
    res = got.result
    # every stage projects, the relay too: no accepted shot keeps a correction
    accepted = np.isin(res.accept_tier.astype(str), ["T1A", "T1B", "T2"])
    assert set(res.obs) == set(np.flatnonzero(accepted))
