"""
Suite-wide test setup and shared fixtures.

- Tests name the committed DEM fixtures by repo-relative paths
  (`tests/data/dems/...`), so the session runs from the repository root.
- Every test that takes the `cupy` fixture is marked `gpu`.
- Device memory is released after each such test and after each module: captured
  CUDA graphs and cupy's cached blocks otherwise accumulate across the suite and
  exhaust or fragment the card.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from gpu_gate import require_cupy

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

ROOT = Path(__file__).resolve().parents[1]
#: `loss_shots`' `(det_values, channel_llr, wire_active)`
LossShots = tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.float32],
    npt.NDArray[np.bool_],
]


def pytest_configure(config: pytest.Config) -> None:
    """
    Run the session from the repository root.

    Args:
        config: The session's pytest config (unused).

    """
    # before collection, so module-level paths resolve too
    os.chdir(ROOT)
    # test the lane-move path a large card takes (`gpu.bp.lane_move` skips it
    # below 40 GiB) on any card
    os.environ.setdefault("QEC_BP_LANE_MOVE", "1")


@pytest.fixture(autouse=True, scope="module")
def _free_cupy_pools() -> Iterator[None]:
    yield
    # a no-op without a device
    from alg_decoder.device import free_device_memory

    free_device_memory()


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """
    Mark `gpu` every test that takes the `cupy` fixture.

    Args:
        config: The session's pytest config (unused).
        items: The collected tests.

    """
    for item in items:
        if "cupy" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gpu)


# The `cupy` fixture uses `gpu_gate.require_cupy` rather than
# `pytest.importorskip("cupy")`, which would also skip on a host with a GPU and a
# broken environment and so hide failures.


@pytest.fixture(scope="session")
def dem_ctx() -> DemContext:
    """
    Give the `DemContext` of the r04 one-bit DEM fixture (`decode_contexts.r04_dem`).

    Session-scoped and shared by many tests: do not change it.

    Returns:
        The r04 `DemContext`.

    """
    from decode_contexts import r04_dem

    return r04_dem()


@pytest.fixture(scope="session")
def dem_graph(dem_ctx: DemContext) -> FactorGraph:
    """
    Give `dem_ctx`'s factor graph under the default loss model.

    Returns:
        The r04 factor graph.

    """
    from alg_decoder.loss.graph import factor_graph

    return factor_graph(dem_ctx)


@pytest.fixture
def lossy_llr() -> Callable[..., npt.NDArray[Any]]:
    """
    Give a factory of one shot's channel LLRs with loss, built by `loss_masks`.

    The layout is the one the stages hand over on escalation: cond_llr on the
    mechanisms the shot's losses activate, BIG_LLR elsewhere. Lost measurements
    are taken from the chain wires (`FactorGraph.chain_wires`) so that chains are
    live; arbitrary measurements mostly belong to one-round wires.

    Returns:
        `make(ctx, n_meas=3, dtype=np.float64)`: the channel LLRs, `dtype`
        `[n_mech]`, of one shot that lost the first `n_meas` chain wire
        measurements of `ctx` (a `DemContext` under the default loss model,
        or a factor graph).

    """

    def make(
        ctx: DemContext | FactorGraph,
        n_meas: int = 3,
        dtype: npt.DTypeLike = np.float64,
    ) -> npt.NDArray[Any]:
        from alg_decoder.loss.graph import graph_of
        from alg_decoder.loss.masking import loss_masks

        g = graph_of(ctx)
        meas_lost = np.zeros((1, g.num_measurements), dtype=bool)
        chain_meas = np.unique(g.wire_meas[g.chain_wires])
        meas_lost[0, chain_meas[:n_meas]] = True
        channel_llr, *_ = loss_masks(g, meas_lost, blend_alpha=0.0)
        return np.ascontiguousarray(channel_llr[0], dtype=dtype)

    return make


@pytest.fixture(scope="session")
def patched_ctx() -> FactorGraph:
    """
    Give the small Steane memory's factor graph with correlated pairs.

    Built under the full loss model (`decode_contexts.steane_graph(FULL)`);
    session-scoped.

    Returns:
        The Steane memory's factor graph with its correlated pairs.

    """
    from decode_contexts import FULL, steane_graph

    return steane_graph(FULL)


@pytest.fixture(scope="session")
def loss_shots() -> Callable[..., LossShots]:
    """
    Give a factory of `n_shots` shots with loss, as the GPU tiers get them.

    Each shot loses `n_lad` chain wire measurements and, on a graph with
    correlated pairs, the wires of `n_patch` pairs. Errors are drawn from each
    shot's own priors scaled by `scale`.

    Returns:
        `make(ctx, n_shots, seed, *, scale=1.0, n_lad=3, n_patch=6)`:
        `(det_values, channel_llr, wire_active)`, uint8 `[n_shots,
        n_det]`, float32 `[n_shots, n_mech]` and bool `[n_wire, n_shots]`
        (`loss.masking.loss_masks`), for `ctx` a `DemContext` (under the
        default loss model) or a factor graph.

    """

    def make(
        ctx: DemContext | FactorGraph,
        n_shots: int,
        seed: int,
        *,
        scale: float = 1.0,
        n_lad: int = 3,
        n_patch: int = 6,
    ) -> LossShots:
        from alg_decoder.loss.graph import graph_of
        from alg_decoder.loss.masking import loss_masks

        g = graph_of(ctx)
        rng = np.random.default_rng(seed)
        meas_lost = np.zeros((n_shots, g.num_measurements), dtype=bool)
        lad = np.unique(g.wire_meas[g.chain_wires])
        for b in range(n_shots):
            meas_lost[b, rng.choice(lad, size=n_lad, replace=False)] = True
            if g.corr is not None:
                k = rng.choice(g.corr.num_pairs, size=n_patch, replace=False)
                meas_lost[b, g.wire_meas[g.corr.wire[k]].ravel()] = True
        channel_llr, wire_active = loss_masks(g, meas_lost, blend_alpha=0.0)
        llr = np.asarray(channel_llr, dtype=np.float32)
        p = np.clip(scale / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random(p.shape, dtype=np.float32) < p).astype(np.uint8)
        det_values = ((g.H_csr @ err.T).T % 2).astype(np.uint8)
        return det_values, channel_llr, wire_active

    return make


@pytest.fixture
def cupy() -> Iterator[ModuleType]:
    """
    Give cupy, or skip or fail per `require_cupy`, and release device memory after.

    Yields:
        The cupy module.

    """
    yield require_cupy()
    from alg_decoder.device import free_device_memory

    free_device_memory()
