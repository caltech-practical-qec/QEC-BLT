"""
T1's segment replay (`graph_segment`), checked bit for bit against the single
graph.

A bundle captures the head, one S-iteration segment, and the tail, and replays
the segment R times, so every run returns what the one-graph run returns, with
the ladder off, on with per-shot loss, and on with correlation patches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]
    #: `(ctx, blend_alpha, det_values, run kwargs)`.
    Setting = tuple[FactorGraph, float, npt.NDArray[np.uint8], dict[str, Any]]


@pytest.fixture(
    scope="module",
    params=["ladder off", "ladder on", pytest.param("patches", marks=pytest.mark.slow)],
)
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """`(ctx, blend_alpha, det_values, run kwargs)` of the given setting."""
    if request.param == "ladder off":
        rng = np.random.default_rng(20261017)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((512, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    ctx = (
        dem_graph
        if request.param == "ladder on"
        else request.getfixturevalue("patched_ctx")
    )
    det_values, llr, wa = loss_shots(ctx, 512, 20261017)
    return (
        ctx,
        1.0,
        det_values,
        {"channel_llr": llr, "wire_active": wa},
    )


def _t1(ctx: FactorGraph, blend_alpha: float, **knobs: Any) -> GpuBP:
    from legacy_specs import tier_of

    t1: GpuBP = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend_alpha)
    t1.return_posterior = True
    return t1


@pytest.mark.parametrize(
    "knobs",
    [
        {"iters": 300, "latch_every": 1, "graph_segment": 20},
        {"iters": 300, "latch_every": 0, "graph_segment": 25},
        {"iters": 240, "latch_every": 3, "graph_segment": 21},
        {"iters": 300, "latch_every": 1, "alpha_tau": 8.0, "graph_segment": 30},
        {"iters": 300, "latch_every": 1, "check_order": -1, "graph_segment": 20},
    ],
    ids=["latched", "unlatched", "latch3", "tau8", "reversed"],
)
def test_a_segmented_run_is_the_single_graph_bit_for_bit(
    cupy: Any, setting: Setting, knobs: dict[str, Any]
) -> None:
    ctx, blend, det_values, kw = setting
    one = _t1(ctx, blend, **{**knobs, "graph_segment": 0})
    seg = _t1(ctx, blend, **knobs)
    assert one.segment_plan is None and seg.segment_plan is not None
    assert seg.captured_iters < seg.n_iters
    want = one.run(det_values, **kw)
    # not vacuous: some lanes converge and some do not
    assert 0 < want["converged"].sum() < len(det_values)
    for _ in range(2):  # and again on the cached bundle
        got = seg.run(det_values, **kw)
        (bundle,) = seg._graph_cache.values()
        assert bundle.graph is None and bundle.segments is not None
        assert len(bundle.segments) == 3
        for k in ("converged", "correction", "best_residual", "posterior_llr"):
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)
        assert got["n_iters_used"] == want["n_iters_used"]


def test_a_long_t1_caches_by_its_captured_iterations(
    cupy: Any, dem_graph: FactorGraph
) -> None:
    """
    A 2000-iteration T1 replaying a segment of 50 captures under 250 iterations.
    """
    t1 = _t1(dem_graph, 0.0, iters=2000, latch_every=1, graph_segment=50)
    assert t1.segment_plan is not None
    t0, S, R = t1.segment_plan
    assert t1.captured_iters == 2000 - (R - 1) * S < 250
