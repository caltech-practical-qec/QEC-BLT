"""
BP's `run(checkpoints=True)`, the opt-in hook of the BP comparison job.

The hook leaves the run's own result unchanged, and the checkpoint at iteration
N equals the run of N iterations, latched and not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]
    #: `(ctx, blend_alpha, det_values, run kwargs)`.
    Setting = tuple[FactorGraph, float, npt.NDArray[np.uint8], dict[str, Any]]

#: Plain BP as the comparison job runs it, shorter.
BP_KNOBS = {
    "iters": 20,
    "algorithm": "min_sum",
    "alpha_max": 1.0,
    "latch_every": 5,
    "exit_every": 5,
}


@pytest.fixture(scope="module", params=["ladder off", "ladder on"])
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """`(ctx, blend_alpha, det_values, run kwargs)` with the ladder off or on."""
    if request.param == "ladder off":
        rng = np.random.default_rng(20261118)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((256, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    det_values, llr, wa = loss_shots(dem_graph, 256, 20261118)
    return dem_graph, 1.0, det_values, {"channel_llr": llr, "wire_active": wa}


def _tier(ctx: FactorGraph, kind: str, blend_alpha: float, **knobs: Any) -> Any:
    from legacy_specs import tier_of

    return tier_of(ctx, kind, knobs, blend_alpha=blend_alpha)


def test_bp_checkpoints_are_the_shorter_runs(cupy: Any, setting: Setting) -> None:
    ctx, blend, det_values, kw = setting
    bp = _tier(ctx, "gpu_bp", blend, **BP_KNOBS)
    plain = bp.run(det_values, project_obs=True, **kw)
    got = bp.run(det_values, project_obs=True, checkpoints=True, **kw)

    # the run's own result is unchanged
    for key in ("converged", "best_residual", "obs"):
        np.testing.assert_array_equal(got[key], plain[key], err_msg=key)
    checkpoints = got["checkpoints"]
    assert [c["iters"] for c in checkpoints] == [5, 10, 15, 20]
    # not vacuous: some shots converge by the end, not all at the first check
    assert 0 < checkpoints[-1]["latched_converged"].sum() < len(det_values)
    assert checkpoints[0]["latched_converged"].sum() < len(det_values)

    for c in checkpoints:
        n = c["iters"]
        latched = _tier(ctx, "gpu_bp", blend, **{**BP_KNOBS, "iters": n}).run(
            det_values, project_obs=True, **kw
        )
        np.testing.assert_array_equal(c["latched_converged"], latched["converged"])
        np.testing.assert_array_equal(c["latched_obs"], latched["obs"])
        unlatched_knobs = {**BP_KNOBS, "iters": n, "latch_every": 0, "exit_every": 0}
        snapshot = _tier(ctx, "gpu_bp", blend, **unlatched_knobs).run(
            det_values, project_obs=True, **kw
        )
        np.testing.assert_array_equal(c["snapshot_converged"], snapshot["converged"])
        np.testing.assert_array_equal(c["snapshot_obs"], snapshot["obs"])


def test_checkpoints_need_the_pieces(cupy: Any, dem_graph: FactorGraph) -> None:
    bp = _tier(dem_graph, "gpu_bp", 0.0, iters=20, latch_every=5)
    det_values = np.zeros((4, dem_graph.H_csr.shape[0]), dtype=np.uint8)
    with pytest.raises(ValueError, match="checkpoints"):
        bp.run(det_values, checkpoints=True)
