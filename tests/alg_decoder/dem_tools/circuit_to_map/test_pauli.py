"""`circuit_to_map.pauli`: the Pauli map's mechanisms are stim's DEM's signatures."""

from __future__ import annotations

from typing import TYPE_CHECKING

from alg_decoder.dem_tools.circuit_to_map.circuit import read

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def _stim_sigs(flat: stim.Circuit) -> set[tuple[tuple[int, ...], tuple[int, ...]]]:
    dem = flat.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    out: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for e in dem.flattened():
        if e.type == "error":
            t = e.targets_copy()
            d = tuple(sorted(x.val for x in t if x.is_relative_detector_id()))
            o = tuple(sorted(x.val for x in t if x.is_logical_observable_id()))
            out.add((d, o))
    return out


def test_mechanisms_are_stims_signatures(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    m = steane_map
    H, L = m.pauli.H_P.tocsc(), m.pauli.L_P.tocsc()
    ours = {
        (
            tuple(H.indices[H.indptr[j] : H.indptr[j + 1]]),
            tuple(L.indices[L.indptr[j] : L.indptr[j + 1]]),
        )
        for j in range(H.shape[1])
    }
    assert ours == _stim_sigs(read(steane_corr))
    # every component lands on at most one mechanism
    assert (m.pauli.A.sum(axis=0) <= 1).all() and m.pauli.A.shape[1] == len(
        m.pauli.comp_mech
    )


def test_the_flip_channels_are_the_measurements_check_accepts() -> None:
    """`pauli.MEAS_FLIP` restates `circuit.MEASURE` (it cannot import it)."""
    from alg_decoder.dem_tools.circuit_to_map import circuit, pauli

    assert pauli.MEAS_FLIP == set(circuit.MEASURE)
