"""
T1's latch (`latch_every`), checked bit for bit against unlatched runs, and the
latched stops (`LatchStops`).

T1's alpha ramp depends on the iteration index only, so a run of n iterations
latched every k converges exactly on the union of the unlatched runs stopped at
k, 2k, ..., n, with the correction of the first that converged (otherwise the
last one's). Checked with the ladder off, on with per-shot loss, and with
correlation patches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.stage import GpuStage
    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]
    #: `(ctx, blend_alpha, det_values, run kwargs)`.
    Setting = tuple[FactorGraph, float, npt.NDArray[np.uint8], dict[str, Any]]


def _t1(
    ctx: FactorGraph, n_iters: int, latch_every: int = 0, blend_alpha: float = 0.0
) -> GpuBP:
    from legacy_specs import tier_of

    t1: GpuBP = tier_of(
        ctx,
        "gpu_bp",
        {"iters": n_iters, "latch_every": latch_every},
        blend_alpha=blend_alpha,
    )
    return t1


@pytest.fixture(
    scope="module",
    params=["ladder off", "ladder on", pytest.param("patches", marks=pytest.mark.slow)],
)
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """
    `(ctx, blend_alpha, det_values, run kwargs)`.

    Ladder off: errors drawn at twice the context's priors, so a few lanes
    converge and then drift off. Otherwise: shots with loss (`loss_shots`), on
    the same DEM with the ladder on, or on the correlated-loss context.
    """
    if request.param == "ladder off":
        rng = np.random.default_rng(20261002)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((1024, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    ctx = (
        dem_graph
        if request.param == "ladder on"
        else request.getfixturevalue("patched_ctx")
    )
    det_values, llr, wa = loss_shots(ctx, 1024, 20261006)
    return (
        ctx,
        1.0,
        det_values,
        {"channel_llr": llr, "wire_active": wa},
    )


def _head(setting: Setting, n: int) -> Setting:
    """`setting` cut to its first `n` shots."""
    ctx, blend, det_values, kw = setting
    cut = {
        "channel_llr": lambda a: a[:n],
        "wire_active": lambda a: a[:, :n],
    }
    return ctx, blend, det_values[:n], {k: cut[k](v) for k, v in kw.items()}


def test_off_builds_no_latch(cupy: Any, dem_graph: FactorGraph) -> None:
    t1 = _t1(dem_graph, 4)
    assert t1.latch_every == 0 and not hasattr(t1, "_latch_mod")
    t1.run(np.zeros((8, t1.m), np.uint8))
    (bundle,) = t1._graph_cache.values()
    assert bundle.latched is None and bundle.latch_corr is None


def test_a_latched_run_is_the_union_of_the_shorter_runs_first_wins(
    cupy: Any, setting: Setting
) -> None:
    ctx, blend, det_values, kw = setting
    stops = (4, 8, 12)
    off = {k: _t1(ctx, k, blend_alpha=blend).run(det_values, **kw) for k in stops}
    on = _t1(ctx, 12, latch_every=4, blend_alpha=blend).run(det_values, **kw)

    conv = np.stack([off[k]["converged"] for k in stops])  # [stops, n_shots]
    union = np.asarray(conv.any(axis=0))
    # not vacuous: some lane converges early and then drifts off
    assert (union & ~off[12]["converged"]).any()
    assert conv.any(axis=0).sum() < len(det_values)  # and some never converge
    np.testing.assert_array_equal(on["converged"], union)

    first = np.argmax(conv, axis=0)  # the first stop that converged
    want = np.where(
        union[:, None],
        np.stack([off[k]["correction"] for k in stops])[first, np.arange(first.size)],
        off[12]["correction"],
    )
    np.testing.assert_array_equal(on["correction"], want)
    np.testing.assert_array_equal(on["best_residual"] == 0, union)


@pytest.mark.parametrize("rows", [1, 7, 1 << 20])
def test_the_latch_copies_the_same_at_any_block_size(
    cupy: Any, setting: Setting, rows: int
) -> None:
    """
    `common.LATCH_ROWS` is a launch layout: any number of mechanisms per block
    returns what the default returns.
    """
    from legacy_specs import tier_of

    ctx, blend, det_values, kw = setting
    knobs = {"iters": 12, "latch_every": 1, "exit_every": 4}
    want = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend).run(det_values, **kw)
    t1 = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend)
    t1._latch_rows = rows  # before the first call builds a bundle
    got = t1.run(det_values, **kw)
    assert 0 < want["converged"].sum() < len(det_values)
    for k in ("converged", "correction", "best_residual"):
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)


@pytest.mark.parametrize("warps", [0, 1, 3, 32])
def test_the_re_sync_is_the_same_at_any_block_layout(
    cupy: Any, setting: Setting, warps: int
) -> None:
    """
    The variable re-sync's block layout (0: one variable a block, else warps a
    block) returns what the card's default returns, bit for bit.
    """
    from legacy_specs import tier_of

    ctx, blend, det_values, kw = setting
    knobs = {"iters": 12, "latch_every": 1, "exit_every": 4}
    want = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend).run(det_values, **kw)
    t1 = tier_of(ctx, "gpu_bp", knobs, blend_alpha=blend)
    t1._resync_warps = warps  # before the first call builds a bundle
    got = t1.run(det_values, **kw)
    assert 0 < want["converged"].sum() < len(det_values)
    for k in ("converged", "correction", "best_residual"):
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)


def test_a_longer_latched_run_extends_a_shorter_one(
    cupy: Any, setting: Setting
) -> None:
    """
    A short latched run's accepts, with their corrections, are a subset of a long one's.
    """
    ctx, blend, det_values, kw = setting
    short = _t1(ctx, 8, latch_every=1, blend_alpha=blend).run(det_values, **kw)
    long = _t1(ctx, 16, latch_every=1, blend_alpha=blend).run(det_values, **kw)
    s = short["converged"]
    assert s.any() and np.all(long["converged"][s])
    np.testing.assert_array_equal(long["correction"][s], short["correction"][s])


def _stage(ctx: FactorGraph, knobs: dict[str, Any], blend_alpha: float) -> GpuStage:
    from legacy_specs import built_stage_of

    stage: GpuStage = built_stage_of(
        ctx, {"kind": "gpu_bp", "name": "t1", "knobs": knobs}, blend_alpha=blend_alpha
    )
    return stage


@pytest.mark.parametrize("chunk, piece", [(256, None), (64, None), (64, 48)])
def test_stops_decode_exactly_as_the_full_latched_run(
    cupy: Any, setting: Setting, chunk: int, piece: int | None
) -> None:
    """
    A stage with `stops` decodes as the full latched run, bit for bit.

    The first stop runs in the stage's chunks, the later stops on the call's
    leftovers in pieces, each padded with repeats of a real lane.
    """
    from alg_decoder.gpu.stage import LatchStops
    from alg_decoder.stages.gpu import STOPS_CALL

    ctx, blend, det_values, kw = _head(setting, 256)  # every stop holds buffers
    knobs: dict[str, Any] = {"iters": 16, "latch_every": 1, "chunk_size": chunk}
    full = _stage(ctx, knobs, blend).decoder
    stopped_knobs = {**knobs, "stops": [4, 8]}
    if piece:
        stopped_knobs["stop_piece"] = piece
    stage = _stage(ctx, stopped_knobs, blend)
    stopped = stage.decoder
    assert isinstance(stopped, LatchStops) and len(stopped.tiers) == 3
    assert stopped.piece == (piece or max(32, chunk // 8))
    a, b = full.run(det_values, **kw), stopped.run(det_values, **kw)
    for k in ("converged", "correction", "best_residual"):
        np.testing.assert_array_equal(a[k], b[k])
    assert a["converged"].any() and not a["converged"].all()
    # every run padded to its width; the real lanes shrink stop by stop
    assert stopped.cost_shots == len(det_values)
    assert 0 < stopped.cost_real_lane_iters < stopped.cost_lane_iters
    # the pipeline hands a stopped stage the whole call
    assert stage.chunk_size == STOPS_CALL


@pytest.mark.parametrize("wrap", ["cost_veto", "pauli_jitter"])
def test_stops_keep_the_veto_and_the_jitter(
    cupy: Any, setting: Setting, wrap: str
) -> None:
    """
    `cost_veto` and `pauli_jitter` wrap the stopped run, not the raw tiers.
    """
    ctx, blend, det_values, kw = _head(setting, 256)
    if "channel_llr" not in kw:
        pytest.skip("the veto and the jitter read the per-shot priors")
    knobs: dict[str, Any] = {"iters": 16, "latch_every": 1, "chunk_size": 64}
    plain = _stage(ctx, knobs, blend).decoder.run(det_values, **kw)
    if wrap == "cost_veto":  # at the median accepted cost: vetoes about half
        corr = np.asarray(plain["correction"], dtype=bool)
        cost = np.where(corr, np.abs(kw["channel_llr"]), 0.0).sum(axis=1)
        knobs["cost_veto"] = float(np.median(cost[plain["converged"]]))
    else:
        knobs["pauli_jitter"] = 0.2
    full = _stage(ctx, knobs, blend).decoder
    stopped = _stage(ctx, {**knobs, "stops": [4, 8]}, blend).decoder
    a, b = full.run(det_values, **kw), stopped.run(det_values, **kw)
    for k in ("converged", "correction"):
        np.testing.assert_array_equal(a[k], b[k])
    assert a["converged"].any()
    assert not np.array_equal(a["converged"], plain["converged"])  # it acted


@pytest.mark.parametrize(
    "knobs, match",
    [
        ({"iters": 16, "stops": [4]}, "latched"),
        ({"iters": 16, "latch_every": 1, "stops": [8, 4]}, "increasing"),
        ({"iters": 16, "latch_every": 1, "stops": [16]}, "increasing"),
        ({"iters": 16, "latch_every": 4, "stops": [6]}, "multiple"),
        ({"iters": 16, "latch_every": 1, "stop_piece": 64}, "sizes the runs"),
    ],
)
def test_stops_that_would_change_the_decode_are_refused(
    knobs: dict[str, Any], match: str
) -> None:
    from legacy_specs import stage_of

    with pytest.raises(ValueError, match=match):
        stage_of({"kind": "gpu_bp", "name": "t1", "knobs": knobs})
