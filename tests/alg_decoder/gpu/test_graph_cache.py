"""
The ladder T1/T2 CUDA-graph caches stay bounded when the batch width varies.

Both cache one bundle (buffers and captured graph) per batch width. T1 keeps an
LRU; T2 pads a call to a standing width (`batch_size` or a rebatch bucket) and
keeps at most one other. Eviction and reuse are invisible: a width decoded again
gives the same answer, and the sweeper's activity-mask buffers (which a captured
graph reads by address) live as long as the bundle using them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]

#: The gross r12 one-bit memory without pair loss (the caches, not the noise,
#: are tested; `decode_contexts.memory_dem`).
NOISE = {"p_loss_single": 1e-3, "loss_two_corr": 0.0}
WIDTHS = (5, 7, 5, 9, 7)


def _ctx() -> FactorGraph:
    from decode_contexts import memory_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(memory_dem(12, **NOISE))


def _batches(ctx: FactorGraph) -> dict[int, npt.NDArray[np.uint8]]:
    """
    Detector values of errors drawn from the channel prior, one fixed batch per
    width.
    """
    rng = np.random.default_rng(7)
    p = 1.0 / (1.0 + np.exp(np.asarray(ctx.channel_llr_base, dtype=np.float64)))
    H = ctx.H_csr
    out = {}
    for w in sorted(set(WIDTHS)):
        e = (rng.random((w, H.shape[1])) < p).astype(np.uint8)
        out[w] = np.asarray((H @ e.T).T % 2, dtype=np.uint8)
    return out


def _masks(ctx: FactorGraph, w: int) -> npt.NDArray[np.uint8]:
    """Every wire of `ctx`'s factor graph lost on each of `w` shots."""
    return np.ones((ctx.num_wires, w), dtype=np.uint8)


def _check_sweeper(dec: GpuBP | GpuRelayBP) -> None:
    assert dec._sweeper is not None
    assert set(dec._sweeper._bufs) == set(dec._graph_cache)


@pytest.mark.gpu
@pytest.mark.slow
def test_bp_cache_is_lru_bounded_and_eviction_is_invisible(cupy: Any) -> None:
    from alg_decoder.gpu.bp import (
        _GRAPH_CACHE_MAX,
        GpuBP,
        compute_degree_padding,
    )

    ctx = _ctx()
    dc, dv = compute_degree_padding(ctx.H_csr)
    t1 = GpuBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        dc_pad=dc,
        dv_pad=dv,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
    )
    det_values = _batches(ctx)
    first: dict[int, dict[str, Any]] = {}
    for w in WIDTHS:
        wa = _masks(ctx, w)
        r = t1.run(det_values[w], wire_active=wa)
        assert len(t1._graph_cache) <= _GRAPH_CACHE_MAX
        assert next(reversed(t1._graph_cache)) == w  # most recently used last
        _check_sweeper(t1)
        if w in first:
            np.testing.assert_array_equal(r["correction"], first[w]["correction"])
            np.testing.assert_array_equal(r["converged"], first[w]["converged"])
        else:
            first[w] = r
    # 5 -> 7 -> 5 (hit) -> 9 evicts 7 -> 7 rebuilt: the rebuild path ran
    assert list(t1._graph_cache) == [9, 7]


@pytest.mark.gpu
@pytest.mark.slow
def test_relay_caches_only_standing_widths_and_a_hit_is_invisible(cupy: Any) -> None:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP

    ctx = _ctx()
    dc, dv = compute_degree_padding(ctx.H_csr)
    t2 = GpuRelayBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        dc_pad=dc,
        dv_pad=dv,
        batch_size=16,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
    )
    standing = {t2.batch_size, *t2.rebatch_buckets}
    det_values = _batches(ctx)
    wa = _masks(ctx, 16)
    t2.run(np.concatenate([det_values[9], det_values[7]]), wire_active=wa)
    assert 16 in t2._graph_cache
    first: dict[int, dict[str, Any]] = {}
    for w in WIDTHS:
        wa = _masks(ctx, w)
        r = t2.run(det_values[w], wire_active=wa)
        # each odd width pads to a bucket: no bundle beside the standing ones
        assert set(t2._graph_cache) <= standing, set(t2._graph_cache)
        assert 16 in t2._graph_cache
        _check_sweeper(t2)
        if w in first:
            for k in ("correction", "converged", "best_weight"):
                np.testing.assert_array_equal(r[k], first[w][k])
        else:
            first[w] = r
    # The guard behind the padding: a non-standing width keeps at most one
    # bundle beside the standing ones, and its sweeper buffers go with it.
    t2._get_bundle(5)
    t2._get_bundle(7)
    assert set(t2._graph_cache) - standing == {7}
    _check_sweeper(t2)


def _two_batches(ctx: FactorGraph, w: int = 8) -> list[npt.NDArray[np.uint8]]:
    """
    X at the channel prior and Y noisier, so Y leaves very different state.
    """
    rng = np.random.default_rng(11)
    p = 1.0 / (1.0 + np.exp(np.asarray(ctx.channel_llr_base, dtype=np.float64)))
    H = ctx.H_csr
    out = []
    for scale in (1.0, 3.0):
        e = (rng.random((w, H.shape[1])) < np.minimum(p * scale, 0.5)).astype(np.uint8)
        out.append(np.asarray((H @ e.T).T % 2, dtype=np.uint8))
    return out


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("tier", ["t1", "t2"])
def test_a_reused_bundle_decodes_as_if_fresh(tier: str, cupy: Any) -> None:
    """
    Decoding X, then Y, then X on the same cached bundle gives X's first answer.

    The first ladder sweep must see zero check evidence (posterior = prior), as
    the CPU kernel does, never the previous call's posterior or frozen lanes.
    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP

    ctx = _ctx()
    dc, dv = compute_degree_padding(ctx.H_csr)
    common: dict[str, Any] = dict(
        dc_pad=dc, dv_pad=dv, verbose=False, ladder_ctx=ctx, blend_alpha=1.0
    )
    dec: GpuBP | GpuRelayBP
    keys: tuple[str, ...]
    if tier == "t1":
        dec = GpuBP(ctx.H_csr, ctx.channel_llr_base, **common)
        keys = ("correction", "converged", "best_residual")
    else:
        dec = GpuRelayBP(
            ctx.H_csr,
            ctx.channel_llr_base,
            obs_matrix=ctx.L_csr,
            batch_size=16,
            **common,
        )
        keys = ("correction", "converged", "posterior_llr", "best_weight", "n_conv")
    x, y = _two_batches(ctx)
    wa = _masks(ctx, x.shape[0])
    first = dec.run(x, wire_active=wa)
    dec.run(y, wire_active=wa)
    assert len(dec._graph_cache) == 1  # one width: the third call is a cache HIT
    again = dec.run(x, wire_active=wa)
    for k in keys:
        np.testing.assert_array_equal(again[k], first[k], err_msg=k)


#: (tier kind, knobs, context): the knobs that keep state in a bundle or its
#: captured graph: the latch buffers, the reshuffled check orders, the frozen
#: pins, the patch messages, each alone, then together with patches.
LOSS_KNOBS: list[tuple[str, dict[str, Any], str]] = [
    ("gpu_bp", {"iters": 40, "latch_every": 10}, "dem_graph"),
    ("gpu_bp", {"iters": 40, "remove_frozen": True}, "dem_graph"),
    ("gpu_relay", {"latch_every": 10}, "dem_graph"),
    ("gpu_relay", {"reshuffle": 7}, "dem_graph"),
    ("gpu_relay", {"remove_frozen": True}, "dem_graph"),
    ("gpu_bp", {"iters": 40, "latch_every": 10, "remove_frozen": True}, "patched_ctx"),
    (
        "gpu_relay",
        {"latch_every": 10, "reshuffle": 7, "remove_frozen": True},
        "patched_ctx",
    ),
    # the soft merge's kernels (static tables; the merged Paulis frozen per shot)
    ("gpu_bp", {"iters": 40, "latch_every": 10, "soft_merge": "full"}, "dem_graph"),
    ("gpu_relay", {"latch_every": 10, "soft_merge": "full"}, "dem_graph"),
    # a colored cut shuffled within its layers (the relay stages' layer shuffle),
    # alone, then with the relay stages' other knobs on a patched graph
    ("gpu_relay", {"check_order": -2, "reshuffle": 7}, "dem_graph"),
    (
        "gpu_relay",
        {
            "check_order": -2,
            "reshuffle": 7,
            "latch_every": 1,
            "remove_frozen": True,
            "soft_merge": "full",
        },
        "patched_ctx",
    ),
]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "kind,knobs,ctx_name", LOSS_KNOBS, ids=[f"{k}-{c}-{v}" for k, v, c in LOSS_KNOBS]
)
def test_a_reused_bundle_decodes_as_if_fresh_with_the_loss_knobs(
    kind: str,
    knobs: dict[str, Any],
    ctx_name: str,
    request: pytest.FixtureRequest,
    loss_shots: LossShots,
    cupy: Any,
) -> None:
    """
    X, then Y, then X on one cached bundle gives X's first answer, per knob set.

    Y loses other ladders (and patch wires) and is noisier, so state left over
    from it would show.
    """
    from legacy_specs import tier_of

    from alg_decoder.gpu.stage import SoftMerge
    from alg_decoder.loss.graph import graph_of

    ctx = request.getfixturevalue(ctx_name)
    graph = graph_of(ctx)
    merge = SoftMerge.merge_of(graph, knobs.get("soft_merge"), 1.0)
    soft = merge.tables(graph) if merge is not None else None
    dec: GpuBP | GpuRelayBP = tier_of(ctx, kind, knobs, blend_alpha=1.0, soft=soft)
    syn_x, llr_x, wa_x = loss_shots(ctx, 64, 20261021)
    # Y noisy enough to leave unconverged lanes: the state a leak would carry
    syn_y, llr_y, wa_y = loss_shots(ctx, 64, 20261022, scale=4.0, n_lad=6, n_patch=12)
    if merge is not None:  # the stage hands its tier the merged priors
        (llr_x, n_x), (llr_y, _) = merge.apply(llr_x), merge.apply(llr_y)
        assert n_x.any()

    def run(
        det_values: npt.NDArray[np.uint8],
        llr: npt.NDArray[np.float32],
        wa: npt.NDArray[np.bool_],
    ) -> dict[str, Any]:
        return dec.run(det_values, channel_llr=llr, wire_active=wa)

    first = run(syn_x, llr_x, wa_x)
    y = run(syn_y, llr_y, wa_y)
    assert not np.asarray(y["converged"]).all()
    # T2's rebatch walks the buckets, so a call may hold several widths; the
    # third call must build none (every bundle it uses is a cache HIT)
    cached = {b: id(v) for b, v in dec._graph_cache.items()}
    again = run(syn_x, llr_x, wa_x)
    assert {b: id(v) for b, v in dec._graph_cache.items()} == cached
    arrays = [k for k, v in first.items() if isinstance(v, np.ndarray)]
    assert "correction" in arrays and "converged" in arrays
    for k in arrays:
        np.testing.assert_array_equal(again[k], first[k], err_msg=k)


def test_a_cache_that_holds_no_other_width_builds_without_evicting() -> None:
    from alg_decoder.gpu.kernels.common import GraphBundleCache

    dropped: list[int] = []
    cache: GraphBundleCache[str] = GraphBundleCache(
        lambda n: f"bundle{n}",
        keep=lambda n: n == 4,
        others=lambda: 0,
        drop=dropped.append,
    )
    assert cache.bundle(8) == "bundle8"  # nothing to evict yet
    assert cache.bundle(16) == "bundle16"  # evicts 8
    assert dropped == [8] and list(cache) == [16]
