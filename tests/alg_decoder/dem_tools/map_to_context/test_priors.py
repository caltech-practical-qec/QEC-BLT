"""
`map_to_context.priors`: the exact Pauli map reproduces stim's DEM; location
priors are first-loss probabilities of merged cells.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import read, read_noise
from alg_decoder.dem_tools.circuit_to_map.locations import locations
from alg_decoder.dem_tools.circuit_to_map.pauli import pauli_map
from alg_decoder.dem_tools.map_to_context.priors import (
    location_priors,
    pauli_priors,
)

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap


def _assert_priors_are_stims(pauli: PauliMap, p_pauli: Any, flat: stim.Circuit) -> None:
    """
    Every Pauli mechanism's prior is the probability stim's DEM of `flat`
    gives its signature (its errors on that signature XORed).
    """
    p = pauli_priors(pauli, p_pauli)
    dem = flat.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    ref: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for e in dem.flattened():
        if e.type == "error":
            t = e.targets_copy()
            s = (
                tuple(sorted(x.val for x in t if x.is_relative_detector_id())),
                tuple(sorted(x.val for x in t if x.is_logical_observable_id())),
            )
            q = e.args_copy()[0]
            ref[s] = ref.get(s, 0.0) * (1 - q) + q * (1 - ref.get(s, 0.0))
    H, L = pauli.H_P.tocsc(), pauli.L_P.tocsc()
    assert H.shape[1] == len(ref)
    for j in range(H.shape[1]):
        s = (
            tuple(H.indices[H.indptr[j] : H.indptr[j + 1]]),
            tuple(L.indices[L.indptr[j] : L.indptr[j + 1]]),
        )
        assert np.float32(p[j]) == np.float32(ref[s]), s


def test_pauli_priors_are_stims(steane_corr: stim.Circuit, steane_map: DemMap) -> None:
    _assert_priors_are_stims(
        steane_map.pauli, steane_map.noise.p_pauli, read(steane_corr)
    )


def test_pauli_channel_priors_are_stims() -> None:
    """
    PAULI_CHANNEL_1 and PAULI_CHANNEL_2 priors match stim on two Bell pairs.

    Each 1-qubit component is its own mechanism; the two PAULI_CHANNEL_2s share
    mechanisms on the first pair.
    """
    pc2 = ", ".join(f"{0.004 * (k + 1):g}" for k in range(15))
    pc2_rev = ", ".join(f"{0.003 * (15 - k):g}" for k in range(15))
    flat = read(
        stim.Circuit(
            "R 0 1 2 3\nH 0 2\nCX 0 1 2 3\n"
            "PAULI_CHANNEL_1(0.05, 0.1, 0.02) 0\n"
            f"PAULI_CHANNEL_2({pc2}) 0 1\nPAULI_CHANNEL_2({pc2_rev}) 1 2\n"
            "CX 0 1 2 3\nH 0 2\nM 0 1 2 3\n"
            "DETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
        )
    )
    _assert_priors_are_stims(pauli_map(flat), read_noise(flat).p_pauli, flat)


def test_location_priors_merge_rule() -> None:
    flat = stim.Circuit(
        "R 0 1\nI_ERROR(0.1) 0 1\nH 0\nI_ERROR(0.2) 0\n"
        "CX 0 1\nI_ERROR(0.3) 0 1\nII_ERROR(0.05) 0 1\n"
        "I_ERROR(0.4) 0 1\nH 0\nI_ERROR(0.5) 0\nM 0 1"
    ).flattened()
    m = locations(flat)
    h, pri, _ = location_priors(m, read_noise(flat)[1])
    q0 = m.loc_qubit == 0
    np.testing.assert_allclose(h[q0], [1 - 0.9 * 0.8, 0.3, 1 - 0.6 * 0.5])
    np.testing.assert_allclose(pri[q0], [0.28, 0.72 * 0.3, 0.72 * 0.7 * 0.7], rtol=1e-6)


def test_loss_mech_kinds_are_read_off_the_edges() -> None:
    """
    Gauge if every edge is 1/2, baseline if every edge is 1, else standard
    (a mechanism with mixed edges is standard).
    """
    import scipy.sparse as sp

    from alg_decoder.dem_tools.context import (
        KIND_BASELINE,
        KIND_GAUGE,
        KIND_STANDARD,
    )
    from alg_decoder.dem_tools.map_to_context.priors import loss_mech_kinds

    # a stand-in with only the fields `loss_mech_kinds` reads
    m: Any = SimpleNamespace(
        H_loss=sp.csc_matrix((1, 5), dtype=np.uint8),
        mech_of_edge=np.array([0, 0, 1, 2, 3, 3]),
        edge_probs=np.array([0.5, 0.5, 1.0, 0.3, 0.5, 1.0]),
    )
    assert loss_mech_kinds(m).tolist() == [
        KIND_GAUGE,
        KIND_BASELINE,
        KIND_STANDARD,
        KIND_STANDARD,
        KIND_STANDARD,  # no edge
    ]


def test_a_component_above_one_half_is_refused(steane_map: DemMap) -> None:
    """
    Components XOR as log(1 - 2q), so q > 1/2 (NaN) is refused; 1/2 is fine.
    """
    import pytest

    from alg_decoder.dem_tools.circuit_to_map.pauli import KIND_CODES

    m = steane_map
    kinds = np.repeat(m.pauli.ch_kind, np.diff(m.pauli.ch_comp_ptr))
    one = int(np.flatnonzero(kinds == KIND_CODES.index("one"))[0])
    p = m.noise.p_pauli.copy()
    p[one] = 0.5
    assert np.isfinite(pauli_priors(m.pauli, p)).all()
    p[one] = 0.7
    with pytest.raises(ValueError, match=f"Pauli component {one} .* > 1/2"):
        pauli_priors(m.pauli, p)


def test_the_anticommutation_matrix() -> None:
    from alg_decoder.dem_tools.map_to_context.priors import _anticommute

    assert (
        _anticommute("X", "Z") and _anticommute("Y", "Z") and not _anticommute("X", "X")
    )
    assert not _anticommute("XZ", "ZX") and _anticommute("XI", "ZI")
    assert not _anticommute("IX", "ZI")
