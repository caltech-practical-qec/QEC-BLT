"""
T2's per-leg latch (`latch_every`), checked against unlatched runs.

With no relay legs (`num_sets` 0) and quorum 1, T2 is leg 0 alone, so a latched
leg of n iterations converges exactly on the union of the unlatched legs of k,
2k, ..., n iterations, with the correction of the first that converged. Checked
with the ladder off, on, and with correlation patches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]
    #: `(ctx, blend_alpha, det_values, run kwargs)`.
    Setting = tuple[FactorGraph, float, npt.NDArray[np.uint8], dict[str, Any]]


def _t2(
    ctx: FactorGraph,
    iters: int,
    latch_every: int = 0,
    blend_alpha: float = 0.0,
    **knobs: Any,
) -> GpuRelayBP:
    from legacy_specs import tier_of

    knobs = {
        "num_sets": 0,
        "quorum": 1,
        "gamma0_iters": iters,
        "latch_every": latch_every,
        **knobs,
    }
    t2: GpuRelayBP = tier_of(ctx, "gpu_relay", knobs, blend_alpha=blend_alpha)
    return t2


@pytest.fixture(
    scope="module",
    params=["ladder off", "ladder on", pytest.param("patches", marks=pytest.mark.slow)],
)
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """`(ctx, blend_alpha, det_values, run kwargs)` of the given setting."""
    if request.param == "ladder off":
        rng = np.random.default_rng(20261003)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((512, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    ctx = (
        dem_graph
        if request.param == "ladder on"
        else request.getfixturevalue("patched_ctx")
    )
    det_values, llr, wa = loss_shots(ctx, 512, 20261007)
    return (
        ctx,
        1.0,
        det_values,
        {"channel_llr": llr, "wire_active": wa},
    )


def test_off_builds_no_latch(cupy: Any, dem_graph: FactorGraph) -> None:
    t2 = _t2(dem_graph, 4)
    assert t2.latch_every == 0 and not hasattr(t2, "_latch_mod")
    t2.run(np.zeros((8, t2.m), np.uint8))
    for bundle in t2._graph_cache.values():
        assert bundle.latched is None and bundle.latch_post is None


def test_a_latched_leg_is_the_union_of_the_shorter_legs_first_wins(
    cupy: Any, setting: Setting
) -> None:
    ctx, blend, det_values, kw = setting
    stops = (6, 12, 18)
    off = {k: _t2(ctx, k, blend_alpha=blend).run(det_values, **kw) for k in stops}
    on = _t2(ctx, 18, latch_every=6, blend_alpha=blend).run(det_values, **kw)

    conv = np.stack([off[k]["converged"] for k in stops])
    union = np.asarray(conv.any(axis=0))
    assert union.any() and not union.all()
    np.testing.assert_array_equal(on["converged"], union)
    first = np.argmax(conv, axis=0)
    want = np.stack([off[k]["correction"] for k in stops])[first, np.arange(first.size)]
    np.testing.assert_array_equal(on["correction"][union], want[union])


@pytest.mark.parametrize("rows", [1, 7, 1 << 20])
def test_the_relay_s_latch_copies_the_same_at_any_block_size(
    cupy: Any, setting: Setting, rows: int
) -> None:
    """
    `common.LATCH_ROWS` is a launch layout: the legs return the same at any
    number of mechanisms per block.
    """
    ctx, blend, det_values, kw = setting
    knobs = {"num_sets": 4, "quorum": 2, "leg_max_iter": 10}
    want = _t2(ctx, 12, latch_every=1, blend_alpha=blend, **knobs).run(det_values, **kw)
    t2 = _t2(ctx, 12, latch_every=1, blend_alpha=blend, **knobs)
    t2._latch_rows = rows  # before the first call builds a bundle
    got = t2.run(det_values, **kw)
    assert 0 < want["converged"].sum() < len(det_values)
    for k in sorted(want):
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)


def test_relay_legs_latched_accept_only_satisfying_corrections(
    cupy: Any, setting: Setting
) -> None:
    ctx, blend, det_values, kw = setting
    out = _t2(
        ctx,
        30,
        latch_every=1,
        blend_alpha=blend,
        num_sets=8,
        quorum=2,
        leg_max_iter=20,
    ).run(det_values, **kw)
    conv = out["converged"]
    assert conv.any()
    s = (ctx.H_csr @ out["correction"][conv].T).T % 2
    np.testing.assert_array_equal(s, det_values[conv])
