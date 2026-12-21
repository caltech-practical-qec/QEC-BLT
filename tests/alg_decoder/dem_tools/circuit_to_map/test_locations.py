"""
`locations`: slots merge into locations between barriers, never across an
`II_ERROR`.
"""

from __future__ import annotations

import numpy as np
import stim

from alg_decoder.dem_tools.circuit_to_map.locations import Locations, locations

CIRCUIT = stim.Circuit(
    "R 0 1\nI_ERROR(0.1) 0 1\nH 0\nI_ERROR(0.2) 0\n"  # one cell on 0
    "CX 0 1\nI_ERROR(0.3) 0 1\nII_ERROR(0.05) 0 1\n"  # the gate's own cell
    "I_ERROR(0.4) 0 1\nH 0\nI_ERROR(0.5) 0\nM 0 1"  # after the barrier
).flattened()


def _slot(loc: Locations, q: int, layer: int) -> int:
    k = np.flatnonzero((loc.target_qubit == q) & (loc.target_layer == layer))
    return int(loc.target_loc[k[0]])


def test_merge_rule_and_the_ii_barrier() -> None:
    loc = locations(CIRCUIT, commute=True)
    assert (loc.loc_qubit == 0).sum() == 3
    assert _slot(loc, 0, 0) == _slot(loc, 0, 1)  # merged through the H
    assert _slot(loc, 0, 3) != _slot(loc, 0, 2)  # the II_ERROR closes the cell
    no_ii = stim.Circuit(str(CIRCUIT).replace("II_ERROR(0.05) 0 1\n", ""))
    loc2 = locations(no_ii.flattened(), commute=True)
    assert _slot(loc2, 0, 3) == _slot(loc2, 0, 2)


def test_uncommuted_every_slot_is_a_location() -> None:
    loc = locations(CIRCUIT, commute=False)
    assert len(loc.loc_meas) == len(loc.target_loc) == 8
    assert (loc.target_rank == 0).all()
    # expansion order: measurement, then time
    assert (np.diff(loc.loc_meas) >= 0).all()


def test_unheralded_slots_are_counted_and_flagged_when_a_gate_follows() -> None:
    """
    A loss with no later measurement of its atom is not modeled.

    One whose atom a later two-qubit gate uses is counted apart, with a warning.
    """
    import warnings

    from alg_decoder.dem_tools.circuit_to_map.circuit import read
    from alg_decoder.dem_tools.circuit_to_map.locations import locations

    idle = stim.Circuit("R 0 1\nCX 0 1\nM 1\nI_ERROR(0.1) 0 1\nM 0")
    locs = locations(read(idle))
    assert locs.num_unheralded == 1 and locs.num_unheralded_affecting == 0
    used = stim.Circuit("R 0 1 2\nI_ERROR(0.1) 2\nCX 2 0\nM 0 1\nDETECTOR rec[-2]")
    locs = locations(read(used))
    assert locs.num_unheralded == 1 and locs.num_unheralded_affecting == 1

    from alg_decoder.dem_tools import build_map

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = build_map(used, n_workers=1)
    assert any("unheralded" in str(w.message) for w in caught)
    assert m.locations.num_unheralded_affecting == 1
    assert m.context().num_unheralded_loss == 1
