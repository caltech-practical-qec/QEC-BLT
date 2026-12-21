"""
T1's fixed widths (`pad_to`, `pad_small`) and device-side outputs, checked bit
for bit against the plain run: a padded call returns what the unpadded call
returns and counts only its real lanes, and a projecting run returns the
observables of the plain run's correction.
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

KEYS = ("converged", "correction", "best_residual")


@pytest.fixture(scope="module", params=["ladder off", "ladder on"])
def setting(
    request: pytest.FixtureRequest, dem_graph: FactorGraph, loss_shots: LossShots
) -> Setting:
    """`(ctx, blend_alpha, det_values, run kwargs)` with the ladder off or on."""
    if request.param == "ladder off":
        rng = np.random.default_rng(20261101)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((40, p.size)) < p).astype(np.uint8)
        return dem_graph, 0.0, ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    det_values, llr, wa = loss_shots(dem_graph, 40, 20261101)
    return (
        dem_graph,
        1.0,
        det_values,
        {"channel_llr": llr, "wire_active": wa},
    )


def _t1(
    ctx: FactorGraph,
    blend_alpha: float,
    pad_to: int = 0,
    pad_small: int = 0,
    **knobs: Any,
) -> GpuBP:
    from legacy_specs import tier_of

    t1: GpuBP = tier_of(
        ctx,
        "gpu_bp",
        knobs,
        blend_alpha=blend_alpha,
        pad_to=pad_to,
        pad_small=pad_small,
    )
    return t1


def _rows(kw: dict[str, Any], lo: int, hi: int) -> dict[str, Any]:
    """
    The run kwargs of shots `range(lo, hi)`: per-shot priors are `[n_shots, n]`,
    activity `[n_*, n_shots]`.
    """
    return {k: (v[lo:hi] if k == "channel_llr" else v[:, lo:hi]) for k, v in kw.items()}


@pytest.mark.parametrize(
    "knobs",
    [
        {"iters": 60},
        {"iters": 100, "latch_every": 1, "exit_every": 10},
    ],
    ids=["plain", "latched-exit"],
)
def test_a_padded_call_is_the_unpadded_one_bit_for_bit(
    cupy: Any, setting: Setting, knobs: dict[str, Any]
) -> None:
    ctx, blend, det_values, kw = setting
    plain = _t1(ctx, blend, **knobs)
    padded = _t1(ctx, blend, pad_to=32, **knobs)
    want = plain.run(det_values, **kw)
    # not vacuous: some lanes converge and some do not
    assert 0 < want["converged"].sum() < len(det_values)
    for lo, hi in ((0, 5), (5, 6), (6, 37), (37, 40)):
        got = padded.run(det_values[lo:hi], **_rows(kw, lo, hi))
        for k in KEYS:
            np.testing.assert_array_equal(got[k], want[k][lo:hi], err_msg=f"{k} {lo}")
        assert got["correction"].flags.c_contiguous
    # 5, 1, 31 and 3 lanes all ran at 32
    assert set(padded._graph_cache) == {32}
    assert padded.cost_shots == len(det_values)
    assert padded.cost_real_lane_iters < padded.cost_lane_iters


def test_a_correction_kept_on_the_card_is_the_downloaded_one(
    cupy: Any, setting: Setting
) -> None:
    # `device_correction` returns the correction as a C-contiguous cupy uint8
    # array, padded or not, empty or not; every other output unchanged
    ctx, blend, det_values, kw = setting
    padded = _t1(ctx, blend, pad_to=32, iters=60)
    for lo, hi in ((0, 5), (5, 40), (0, 0)):
        rows = _rows(kw, lo, hi)
        want = padded.run(det_values[lo:hi], **rows)
        got = padded.run(det_values[lo:hi], device_correction=True, **rows)
        corr = got["correction"]
        assert isinstance(corr, cupy.ndarray) and corr.flags.c_contiguous
        assert corr.dtype == cupy.uint8 and corr.shape == want["correction"].shape
        np.testing.assert_array_equal(cupy.asnumpy(corr), want["correction"])
        for k in ("converged", "best_residual"):
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    with pytest.raises(ValueError, match="device_correction"):
        padded.run(det_values[:2], device_correction=True, project_obs=True)


def test_a_widened_t1_runs_a_small_call_at_the_tuned_width(
    cupy: Any, setting: Setting
) -> None:
    # a stage widened on a large card (stages.gpu.t1_chunk_scale) keeps the
    # tuned width for calls no wider than it: two widths, results unchanged
    ctx, blend, det_values, kw = setting
    plain = _t1(ctx, blend, iters=60)
    two = _t1(ctx, blend, pad_to=32, pad_small=8, iters=60)
    want = plain.run(det_values, **kw)
    for lo, hi in ((0, 5), (5, 13), (13, 40)):  # 5 and 8 lanes at 8, 27 at 32
        got = two.run(det_values[lo:hi], **_rows(kw, lo, hi))
        for k in KEYS:
            np.testing.assert_array_equal(got[k], want[k][lo:hi], err_msg=f"{k} {lo}")
    assert set(two._graph_cache) == {8, 32}


def test_one_shot_runs_at_the_small_width_and_each_width_is_captured_once(
    cupy: Any, setting: Setting
) -> None:
    # a one-shot call pads like any small call: a stage that runs one shot,
    # `pad_small` and `pad_to` keeps two graphs, and reuses them
    ctx, blend, det_values, kw = setting
    two = _t1(ctx, blend, pad_to=32, pad_small=8, iters=20)
    calls = [(0, 1), (1, 6), (6, 30), (30, 31), (31, 36), (8, 40)]
    first = {c: two.run(det_values[c[0] : c[1]], **_rows(kw, *c)) for c in calls}
    cached = {b: id(v) for b, v in two._graph_cache.items()}
    assert set(cached) == {8, 32}
    for lo, hi in calls:
        again = two.run(det_values[lo:hi], **_rows(kw, lo, hi))
        for k in KEYS:
            np.testing.assert_array_equal(again[k], first[lo, hi][k], err_msg=k)
    assert {b: id(v) for b, v in two._graph_cache.items()} == cached
    assert set(two._sweeper._bufs) == set(cached)


def test_the_chunk_scale_follows_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    from alg_decoder.stages.gpu import T1_WIDE_MEMORY, T1_WIDE_SCALE, t1_chunk_scale

    monkeypatch.delenv("QEC_T1_CHUNK_SCALE", raising=False)
    assert t1_chunk_scale(11 * 2**30) == 1
    assert t1_chunk_scale(T1_WIDE_MEMORY) == T1_WIDE_SCALE
    assert t1_chunk_scale(80 * 2**30) == T1_WIDE_SCALE
    monkeypatch.setenv("QEC_T1_CHUNK_SCALE", "2")
    assert t1_chunk_scale(11 * 2**30) == 2
    monkeypatch.setenv("QEC_T1_CHUNK_SCALE", "0")
    with pytest.raises(ValueError, match="QEC_T1_CHUNK_SCALE"):
        t1_chunk_scale()


def test_a_widened_stage_pads_small_calls_to_its_tuned_width(
    cupy: Any, dem_graph: FactorGraph
) -> None:
    from legacy_specs import built_stage_of

    knobs = {"iters": 20, "chunk_size": 24}
    spec = {"kind": "gpu_bp", "name": "w", "knobs": {**knobs, "chunk_scale": 4}}
    stage = built_stage_of(dem_graph, spec, blend_alpha=0.0)
    assert stage.chunk_size == 96
    assert (stage.decoder.pad_to, stage.decoder.pad_small) == (96, 24)
    stage = built_stage_of(dem_graph, {**spec, "knobs": knobs}, blend_alpha=0.0)
    assert stage.chunk_size == 24
    assert (stage.decoder.pad_to, stage.decoder.pad_small) == (24, 0)


def test_only_a_full_shot_decoder_widens_its_t1s(
    cupy: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a window decoder builds T1s per kind; widened, a large plan does not fit a card
    import sys
    from pathlib import Path

    from legacy_specs import config_of

    from alg_decoder.full_shot import AlgFullShotDecoder
    from alg_decoder.window import AlgWindowDecoder, WindowConfig

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from problems import full_shot_context, steane_window_context

    monkeypatch.setenv("QEC_T1_CHUNK_SCALE", "2")
    cascade = [
        {"kind": "gpu_bp", "name": "w", "knobs": {"iters": 20, "chunk_size": 24}}
    ]
    cfg = config_of(cascade)
    whole = AlgFullShotDecoder(cfg, full_shot_context("steane", rounds=10, period=2))
    whole.load()
    assert whole._loaded().stages[0].chunk_size == 48
    windowed = AlgWindowDecoder(WindowConfig(cfg, 1, 1), steane_window_context(12))
    windowed.load()
    kinds = windowed._decoders.values()
    assert kinds and {d.stages[0].chunk_size for d in kinds} == {24}
    whole.unload()
    windowed.unload()


def test_a_projecting_run_returns_the_corrections_observables(
    cupy: Any, setting: Setting
) -> None:
    from alg_decoder.protocol import to_obs

    ctx, blend, det_values, kw = setting
    t1 = _t1(ctx, blend, pad_to=16, iters=60)
    want = t1.run(det_values, **kw)
    got = t1.run(det_values, **kw, project_obs=True)
    assert got["correction"] is None
    np.testing.assert_array_equal(got["converged"], want["converged"])
    np.testing.assert_array_equal(got["obs"], to_obs(ctx.L_csr, want["correction"]))
    assert want["correction"].any() and got["obs"].any()  # not vacuous
    short = t1.run(det_values[:3], **_rows(kw, 0, 3), project_obs=True)  # padded
    np.testing.assert_array_equal(short["obs"], got["obs"][:3])


def test_projection_needs_the_observables(cupy: Any, dem_graph: FactorGraph) -> None:
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding

    dc, dv = compute_degree_padding(dem_graph.H_csr)
    t1 = GpuBP(
        dem_graph.H_csr,
        dem_graph.channel_llr_base,
        dc_pad=dc,
        dv_pad=dv,
        n_iters=5,
        verbose=False,
        ladder_ctx=dem_graph,
        blend_alpha=0.0,
    )
    det_values = np.zeros((2, dem_graph.H_csr.shape[0]), dtype=np.uint8)
    with pytest.raises(ValueError, match="obs_matrix"):
        t1.run(det_values, project_obs=True)


def test_a_call_of_no_shots_returns_empty_outputs(cupy: Any, setting: Setting) -> None:
    """
    No shot, no lane: nothing is captured or run, and the outputs have no rows.
    """
    ctx, blend, det_values, kw = setting
    t1 = _t1(ctx, blend, iters=4)
    out = t1.run(det_values[:0], **_rows(kw, 0, 0))
    assert out["converged"].shape == (0,) and out["best_residual"].shape == (0,)
    assert out["correction"].shape == (0, ctx.num_mech)
    assert t1.cost_shots == 0 and t1.cost_lane_iters == 0
