"""
Shared small circuits and built maps for the `dem_tools` step tests, and
the Knill r24 DEM the window-kind tests plan.
"""

from __future__ import annotations

import pytest
import stim
from small_loss_circuits import steane_memory

from alg_decoder.dem_tools import build_map
from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


@pytest.fixture(scope="session")
def steane_corr() -> stim.Circuit:
    return steane_memory(rounds=3, p3=5e-4)


@pytest.fixture(scope="session")
def steane_map(steane_corr: stim.Circuit) -> DemMap:
    return build_map(steane_corr, n_workers=1)


@pytest.fixture(scope="session")
def knill_r24() -> str:
    """
    The DEM directory of gross144 r24 with Knill teleportation every 4
    rounds (`window_layouts.loss_point`): committed under `tests/data/dems`,
    where `window_layouts.dem_dir` finds it.
    """
    from window_layouts import dem_dir, loss_point

    return dem_dir(loss_point(24, gadget="knill"))
