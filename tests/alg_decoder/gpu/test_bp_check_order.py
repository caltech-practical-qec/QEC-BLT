"""
T1's check order (`check_order`).

The check kernel reads only `posterior` and writes its own check's c2v, so the
order within a layer is moot (at K = 1 every order decodes bit for bit alike);
across layers it is a different schedule.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.loss.graph import FactorGraph


def _t1(ctx: FactorGraph, **knobs: Any) -> GpuBP:
    from legacy_specs import tier_of

    t1: GpuBP = tier_of(ctx, "gpu_bp", knobs, blend_alpha=0.0)
    return t1


@pytest.fixture(scope="module")
def det_values(dem_graph: FactorGraph) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(7)
    llr = dem_graph.channel_llr_base.astype(np.float64)
    p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
    err = (rng.random((256, p.size)) < p).astype(np.uint8)
    det: npt.NDArray[np.uint8] = ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8)
    return det


def test_identity_is_upstreams_order(cupy: Any, dem_graph: FactorGraph) -> None:
    from alg_decoder.gpu.kernels.common import layer_touched_vars

    t1 = _t1(dem_graph, iters=2)
    assert t1.check_order == 0
    assert np.array_equal(t1.check_order_d.get(), np.arange(t1.m))
    flat, offsets = layer_touched_vars(dem_graph.H_csr, t1.K)
    assert np.array_equal(t1.touched_flat_d.get(), flat)
    assert np.array_equal(t1.touched_offsets, offsets)


@pytest.mark.parametrize("order", [-1, 3])
def test_order_is_moot_within_a_layer(
    cupy: Any,
    dem_graph: FactorGraph,
    det_values: npt.NDArray[np.uint8],
    order: int,
) -> None:
    base = _t1(dem_graph, iters=12, k=1).run(det_values)
    other = _t1(dem_graph, iters=12, k=1, check_order=order).run(det_values)
    assert np.array_equal(base["converged"], other["converged"])
    assert np.array_equal(base["correction"], other["correction"])


@pytest.mark.parametrize("order", [-1, 3])
def test_another_order_is_another_valid_schedule(
    cupy: Any,
    dem_graph: FactorGraph,
    det_values: npt.NDArray[np.uint8],
    order: int,
) -> None:
    base = _t1(dem_graph, iters=12).run(det_values)
    t1 = _t1(dem_graph, iters=12, check_order=order)
    perm = t1.check_order_d.get()
    assert sorted(perm.tolist()) == list(range(t1.m))  # a permutation
    out = t1.run(det_values)
    conv = out["converged"]
    assert conv.any()
    # what it accepts satisfies the detector values
    s = (dem_graph.H_csr @ out["correction"][conv].T).T % 2
    assert np.array_equal(s, det_values[conv])
    # and it is a different trajectory
    assert not np.array_equal(out["correction"], base["correction"])


def _bp(ctx: FactorGraph, k: int, check_order: int = 0) -> GpuBP:
    """
    Plain BP, 12 iterations latched every 4: built directly, since a BP stage
    refuses a colored cut (`stages.gpu`).
    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding

    dc_pad, dv_pad = compute_degree_padding(ctx.H_csr)
    return GpuBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        dc_pad=dc_pad,
        dv_pad=dv_pad,
        algorithm="min_sum",
        n_iters=12,
        K=k,
        latch_every=4,
        remove_frozen=True,
        obs_matrix=ctx.L_csr,
        ladder_ctx=ctx,
        blend_alpha=0.0,
        check_order=check_order,
        verbose=False,
    )


@pytest.mark.parametrize("seed", [0, 3])
def test_a_colored_order_is_the_relays_colored_cut(
    cupy: Any, dem_graph: FactorGraph, seed: int
) -> None:
    from alg_decoder.gpu.kernels.common import (
        COLORED,
        colored_check_order,
        layer_touched_vars,
    )

    k = 6
    bp = _bp(dem_graph, k, COLORED - seed)
    order = colored_check_order(dem_graph.H_csr, k, seed)
    assert np.array_equal(bp.check_order_d.get(), order)
    flat, offsets = layer_touched_vars(dem_graph.H_csr, k, order)
    assert np.array_equal(bp.touched_flat_d.get(), flat)
    assert np.array_equal(bp.touched_offsets, offsets)


def test_a_colored_cut_is_moot_on_one_layer(
    cupy: Any, dem_graph: FactorGraph, det_values: npt.NDArray[np.uint8]
) -> None:
    base = _bp(dem_graph, 1).run(det_values)
    colored = _bp(dem_graph, 1, -2).run(det_values)
    assert np.array_equal(base["converged"], colored["converged"])
    assert np.array_equal(base["correction"], colored["correction"])


def test_a_colored_cut_is_another_valid_schedule(
    cupy: Any, dem_graph: FactorGraph, det_values: npt.NDArray[np.uint8]
) -> None:
    k = 6
    base = _bp(dem_graph, k).run(det_values)
    out = _bp(dem_graph, k, -2).run(det_values)
    conv = out["converged"]
    assert conv.any()
    # what it accepts satisfies the detector values
    s = (dem_graph.H_csr @ out["correction"][conv].T).T % 2
    assert np.array_equal(s, det_values[conv])
    # and it is a different trajectory
    assert not np.array_equal(out["correction"], base["correction"])
