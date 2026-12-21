"""
T1's early exit (`exit_every`) and lane move, checked bit for bit against the
single graph: stopping once every lane of the call has latched, or moving the
open lanes to a narrower bundle, returns what the full run returns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.bp_graph import _BPGraphBundle
    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]
    #: `(ctx, blend_alpha, det_values, run kwargs)`.
    Setting = tuple[FactorGraph, float, npt.NDArray[np.uint8], dict[str, Any]]

KEYS = ("converged", "correction", "best_residual")


@pytest.fixture(scope="module", params=["ladder off", "ladder on"])
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """`(ctx, blend_alpha, det_values, run kwargs)` with the ladder off or on."""
    if request.param == "ladder off":
        rng = np.random.default_rng(20261029)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((256, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    det_values, llr, wa = loss_shots(dem_graph, 256, 20261029)
    return (
        dem_graph,
        1.0,
        det_values,
        {"channel_llr": llr, "wire_active": wa},
    )


def _t1(ctx: FactorGraph, blend_alpha: float, **knobs: Any) -> GpuBP:
    from legacy_specs import tier_of

    t1: GpuBP = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend_alpha)
    return t1


def _shot(kw: dict[str, Any], i: int) -> dict[str, Any]:
    """
    Shot `i`'s run kwargs: per-shot priors are `[n_shots, n]`, activity
    `[n_*, n_shots]`.
    """
    return {
        k: (v[i : i + 1] if k == "channel_llr" else v[:, i : i + 1])
        for k, v in kw.items()
    }


@pytest.mark.parametrize(
    "knobs",
    [
        {"iters": 100, "latch_every": 1, "exit_every": 10},
        {"iters": 100, "latch_every": 1, "alpha_max": 1.0, "exit_every": 10},
        {"iters": 300, "latch_every": 1, "graph_segment": 20, "exit_every": 10},
        {"iters": 120, "latch_every": 3, "exit_every": 9},
    ],
    ids=["latched", "ramp-to-1", "segmented", "latch3"],
)
def test_an_exiting_run_is_the_single_graph_bit_for_bit(
    cupy: Any, setting: Setting, knobs: dict[str, Any]
) -> None:
    ctx, blend, det_values, kw = setting
    one = _t1(ctx, blend, **{**knobs, "exit_every": 0})
    ex = _t1(ctx, blend, **knobs)
    want = one.run(det_values, **kw)
    # not vacuous: some lanes converge and some do not
    assert 0 < want["converged"].sum() < len(det_values)
    got = ex.run(det_values, **kw)
    for k in KEYS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    wide = _pieces(ex._graph_cache[len(det_values)])
    used = []
    for i in range(32):
        got = ex.run(det_values[i : i + 1], **_shot(kw, i))
        for k in KEYS:
            np.testing.assert_array_equal(got[k][0], want[k][i], err_msg=f"{k} {i}")
        used.append(got["n_iters_used"])
        if not want["converged"][i]:
            assert used[-1] == ex.n_iters
    assert min(used) < ex.n_iters  # a shot that latched early stopped early
    # every width checks every exit_every
    assert max(wide) == ex.exit_every
    assert max(_pieces(ex._graph_cache[1])) == ex.exit_every


@pytest.mark.parametrize(
    ("knobs", "pad_to"),
    [
        ({"iters": 100, "latch_every": 1, "exit_every": 10}, 0),
        ({"iters": 100, "latch_every": 1, "exit_every": 5, "remove_frozen": True}, 64),
        ({"iters": 300, "latch_every": 1, "graph_segment": 20, "exit_every": 10}, 0),
        ({"iters": 120, "latch_every": 3, "exit_every": 9}, 96),
    ],
    ids=["whole", "padded-64", "segmented", "latch3-padded-96"],
)
def test_open_lanes_move_to_a_narrower_bundle_bit_for_bit(
    cupy: Any, setting: Setting, knobs: dict[str, Any], pad_to: int
) -> None:
    """
    Open lanes moved to narrower bundles return what they return left in place.

    The run stops at the same iteration, and the work tally shows the lanes that
    left; on whole batches and on short calls padded to a stage's width.
    """
    from legacy_specs import tier_of

    ctx, blend, det_values, kw = setting
    stay = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend, pad_to=pad_to)
    move = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend, pad_to=pad_to)
    assert stay.compact and move.compact
    stay.compact = False
    calls = [(0, 256)] if not pad_to else [(0, 50), (50, 55), (55, 119), (119, 256)]
    converged = 0
    for lo, hi in calls:
        rows = {
            k: (v[lo:hi] if k == "channel_llr" else v[:, lo:hi]) for k, v in kw.items()
        }
        want = stay.run(det_values[lo:hi], **rows)
        got = move.run(det_values[lo:hi], **rows)
        for k in KEYS:
            np.testing.assert_array_equal(got[k], want[k], err_msg=f"{k} {lo}")
        assert got["n_iters_used"] == want["n_iters_used"]
        converged += int(want["converged"].sum())
    # not vacuous: some lanes converge and some do not, and lanes did move
    assert 0 < converged < len(det_values)
    assert move.cost_lane_iters < stay.cost_lane_iters
    assert move.cost_real_lane_iters < stay.cost_real_lane_iters
    assert move.cost_shots == stay.cost_shots == len(det_values)
    narrow = {w for w in move._graph_cache if w not in stay._graph_cache}
    assert narrow and all(w >= 32 and not w & (w - 1) for w in narrow)


def test_lanes_move_twice_from_a_call_that_is_no_whole_number_of_warps(
    cupy: Any, setting: Setting
) -> None:
    """
    An unpadded call of 200 lanes moves its open lanes twice, results unchanged.
    """
    from legacy_specs import tier_of

    ctx, blend, det_values, kw = setting
    knobs = {"iters": 100, "latch_every": 1, "exit_every": 2}
    stay = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend)
    move = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend)
    stay.compact = False
    rows = {k: (v[:200] if k == "channel_llr" else v[:, :200]) for k, v in kw.items()}
    want = stay.run(det_values[:200], **rows)
    got = move.run(det_values[:200], **rows)
    assert 0 < want["converged"].sum() < 200
    for k in KEYS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    assert got["n_iters_used"] == want["n_iters_used"]
    narrow = sorted(w for w in move._graph_cache if w not in stay._graph_cache)
    assert narrow == [32, 64]
    assert all(w >= 32 and not w & (w - 1) for w in narrow)


def test_lanes_move_with_their_correlation_patches(
    cupy: Any, patched_ctx: FactorGraph, loss_shots: LossShots
) -> None:
    """
    On a graph with correlated pairs, the per-lane patch state moves with its lanes.
    """
    from legacy_specs import tier_of

    # lighter shots than the factory's default, so that most lanes latch
    det_values, llr, wa = loss_shots(
        patched_ctx, 160, 20261119, scale=0.25, n_lad=2, n_patch=4
    )
    knobs = {"iters": 60, "latch_every": 1, "exit_every": 5, "remove_frozen": True}
    stay = tier_of(patched_ctx, "gpu_bp", knobs, blend_alpha=1.0)
    move = tier_of(patched_ctx, "gpu_bp", knobs, blend_alpha=1.0)
    stay.compact = False
    want = stay.run(det_values, channel_llr=llr, wire_active=wa)
    got = move.run(det_values, channel_llr=llr, wire_active=wa)
    assert 0 < want["converged"].sum() < len(det_values)
    for k in KEYS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    assert got["n_iters_used"] == want["n_iters_used"]
    assert move.cost_lane_iters < stay.cost_lane_iters


def test_a_stage_past_the_one_width_bound_moves_no_lanes(
    cupy: Any, dem_graph: FactorGraph
) -> None:
    """
    A stage whose captured graphs are large keeps one width and moves no lanes;
    nothing moves without the early exit.
    """
    from legacy_specs import tier_of

    long = {"iters": 1000, "k": 200, "latch_every": 1, "exit_every": 10}
    assert not tier_of(dem_graph, "gpu_bp", long, blend_alpha=0.0).compact
    plain = {"iters": 60, "latch_every": 1}
    assert not tier_of(dem_graph, "gpu_bp", plain, blend_alpha=0.0).compact


def _pieces(bundle: _BPGraphBundle) -> list[int]:
    """
    The iteration counts of a bundle's exit pieces (segment replays aside).
    """
    assert bundle.pieces is not None
    return [its for _, replays, its in bundle.pieces if replays == 1]


def test_lanes_move_by_the_card_s_memory_unless_the_switch_says(
    cupy: Any, dem_graph: FactorGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The lane move defaults by card memory; `QEC_BP_LANE_MOVE` or `compact` overrides.
    """
    from legacy_specs import tier_of

    from alg_decoder.gpu.bp import LANE_MOVE_MEMORY, lane_move

    knobs = {"iters": 100, "latch_every": 1, "exit_every": 10}
    assert lane_move() and tier_of(dem_graph, "gpu_bp", knobs, blend_alpha=0.0).compact
    monkeypatch.setenv("QEC_BP_LANE_MOVE", "0")
    assert not lane_move(80 * 2**30)
    assert not tier_of(dem_graph, "gpu_bp", knobs, blend_alpha=0.0).compact
    monkeypatch.setenv("QEC_BP_LANE_MOVE", "yes")
    with pytest.raises(ValueError, match="QEC_BP_LANE_MOVE must be 0 or 1"):
        lane_move()
    monkeypatch.delenv("QEC_BP_LANE_MOVE")
    assert LANE_MOVE_MEMORY == 40 * 2**30
    assert not lane_move(11 * 2**30) and not lane_move(LANE_MOVE_MEMORY - 1)
    assert lane_move(LANE_MOVE_MEMORY) and lane_move(46 * 2**30)
    here = int(cupy.cuda.Device().mem_info[1])
    tier = tier_of(dem_graph, "gpu_bp", knobs, blend_alpha=0.0)
    assert tier.compact == lane_move() == (here >= LANE_MOVE_MEMORY)


def test_an_unlatched_exit_is_refused(dem_graph: FactorGraph, cupy: Any) -> None:
    with pytest.raises(ValueError, match="latched BP stage"):
        _t1(dem_graph, 0.0, iters=50, latch_every=0, exit_every=10)
    with pytest.raises(ValueError, match="multiple of latch_every"):
        _t1(dem_graph, 0.0, iters=50, latch_every=3, exit_every=10)
