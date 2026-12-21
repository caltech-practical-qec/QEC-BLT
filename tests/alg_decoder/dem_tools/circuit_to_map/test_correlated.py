"""`correlated`: each `II_ERROR` pair sits at its atoms' slot right before it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from alg_decoder.dem_tools.circuit_to_map.circuit import pair_sites, read

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def test_pairs_name_the_slot_before_them(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    m = steane_map
    sites = pair_sites(read(steane_corr))
    assert len(sites) == len(m.corr_loc) > 0
    for (a, b, layer, _), (la, lb) in zip(sites, m.corr_loc):
        for q, li in ((a, la), (b, lb)):
            k = np.flatnonzero(
                (m.locations.target_qubit == q) & (m.locations.target_layer == layer)
            )
            assert m.locations.target_loc[k[0]] == li


def test_a_pair_on_an_unheralded_atom_is_refused_with_the_reason() -> None:
    """
    Atom 1 is never measured after the gate: its loss there has no
    location, so the pair cannot be placed.
    """
    import pytest
    import stim

    from alg_decoder.dem_tools.circuit_to_map.circuit import (
        ContextBuildError,
        read,
    )
    from alg_decoder.dem_tools.circuit_to_map.correlated import correlated
    from alg_decoder.dem_tools.circuit_to_map.locations import locations

    c = read(stim.Circuit("R 0 1\nCX 0 1\nI_ERROR(0.1) 0 1\nII_ERROR(0.1) 0 1\nM 0"))
    with pytest.raises(ContextBuildError, match=r"atom\(s\) \[1\] are never measured"):
        correlated(c, locations(c))
