"""
A noiseless `MPP` (`circuit.NOISELESS_MEASURE`), an ideal check at either end
of a circuit: it keeps stim's measurement indices and heralds no loss, a noisy
one is refused, and the map is what stim compiles, slot by slot.
"""

from __future__ import annotations

import pytest
import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import ContextBuildError, check, read
from alg_decoder.dem_tools.circuit_to_map.locations import locations

#: `test_splice.MPP_CIRCUIT`: MPP (2 products), M 3, MPP (2), M 0 1 2.
CIRCUIT = stim.Circuit(
    """
    MPP Z0*Z1 Z1*Z2
    TICK
    R 3
    I_ERROR(0.01) 0 1 2 3
    CX 0 3 1 3
    I_ERROR(0.01) 0 1 3
    M(0.01) 3
    DETECTOR rec[-1] rec[-3]
    TICK
    MPP Z0*Z1 Z1*Z2
    DETECTOR rec[-2] rec[-5]
    DETECTOR rec[-1] rec[-4]
    TICK
    M 0 1 2
    OBSERVABLE_INCLUDE(0) rec[-3]
    """
)


def test_an_mpp_takes_its_places_in_the_record_and_heralds_nothing() -> None:
    flat = read(CIRCUIT)
    check(flat)
    locs = locations(flat)
    assert locs.num_measurements == CIRCUIT.num_measurements == 8
    assert locs.meas_qubit.tolist() == [-1, -1, 3, -1, -1, 0, 1, 2]
    assert set(locs.loc_meas.tolist()) == {2, 5, 6, 7}
    assert (locs.target_loc >= 0).all()


def test_a_noisy_mpp_is_refused() -> None:
    noisy = stim.Circuit(str(CIRCUIT).replace("MPP Z0*Z1", "MPP(0.01) Z0*Z1", 1))
    with pytest.raises(ContextBuildError, match="must be noiseless"):
        check(read(noisy))


def test_the_map_is_what_stim_compiles() -> None:
    from alg_decoder.dem_tools import build_map, cross_check_stim

    m = build_map(CIRCUIT, n_workers=1)
    ctx = m.context()
    assert ctx.num_measurements == 8
    slots = range(len(m.locations.target_loc))
    assert cross_check_stim(m, ctx, CIRCUIT, slots=slots) == 0


def test_an_observable_over_two_includes_is_refused() -> None:
    """
    The splice makes each OBSERVABLE_INCLUDE its own detector, one per
    observable: an observable written over two would be read as two.
    """
    split = CIRCUIT + stim.Circuit("OBSERVABLE_INCLUDE(0) rec[-2]")
    with pytest.raises(ContextBuildError, match=r"observables \[0\]"):
        check(read(split))
