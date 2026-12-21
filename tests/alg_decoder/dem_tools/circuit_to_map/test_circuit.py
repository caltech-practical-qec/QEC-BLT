"""`circuit_to_map.circuit`: reading, checking and hashing a circuit."""

from __future__ import annotations

import pytest
import stim

from alg_decoder.dem_tools.circuit_to_map import circuit as C


def test_refusals() -> None:
    with pytest.raises(C.ContextBuildError, match="II_ERROR pairs"):
        C.check(stim.Circuit("R 0 1\nCX 0 1\nII_ERROR(0.1) 0 1\nM 0 1"))
    with pytest.raises(C.ContextBuildError, match="bare R"):
        C.check(stim.Circuit("R 0\nI_ERROR(0.1) 0\nR 0\nM 0"))
    with pytest.raises(C.ContextBuildError, match="count as measurements"):
        C.check(stim.Circuit("R 0 1\nMZZ 0 1"))
    with pytest.raises(C.ContextBuildError, match="bare RY"):
        C.check(stim.Circuit("RY 0\nI_ERROR(0.1) 0\nRY 0\nMY 0"))
    fused = stim.Circuit("R 0 1\nI_ERROR(0.1) 0 1\nI_ERROR(0.1) 0\nM 0 1")
    assert len(fused) == 3  # stim merged atom 0's second channel in
    with pytest.raises(C.ContextBuildError, match="more than once"):
        C.check(fused)
    C.check(stim.Circuit("R 0 1\nI_ERROR(0.1) 0 1\nM 0 1"))
    C.check(stim.Circuit("RY 0\nI_ERROR(0.1) 0\nMY 0"))  # Y heralds too


def test_every_measurement_basis_has_a_reset_and_a_conjugate() -> None:
    for name, basis in C.BASIS.items():
        assert name in C.MEASURE and basis in C.RESET
        assert C.CONJUGATE[basis] != basis and C.CONJUGATE[basis] in C.RESET


def test_swaps_relabel_later_targets_to_the_atom() -> None:
    """SWAP is atom transport: loss after it belongs to the atom moved there."""
    flat = C.read(stim.Circuit("R 0 1\nSWAP 0 1\nI_ERROR(0.1) 0\nM 0 1"))
    assert [i.name for i in flat] == ["R", "TICK", "I_ERROR", "M"]
    assert C.qubits(flat[2]) == [1]  # qubit 0 now holds atom 1


def test_dropping_a_swap_does_not_fuse_its_neighbors() -> None:
    """
    A TICK replaces the SWAP, so stim does not fuse the I_ERRORs either side.
    """
    c = stim.Circuit("R 0 1 2\nI_ERROR(0.1) 0 1\nSWAP 1 2\nI_ERROR(0.1) 1 2\nM 0 1 2")
    flat = C.read(c)
    C.check(flat)
    assert [i.name for i in flat].count("I_ERROR") == 2


def test_the_structure_hash_ignores_the_noise_probabilities_only() -> None:
    def hash_of(text: str) -> str:
        return C.structure_hash(C.read(stim.Circuit(text)))

    def circuit(
        dep: float, x: float, flip: float, p_I: float, p_II: float, observable: int
    ) -> str:
        return (
            f"R 0 1\nDEPOLARIZE1({dep}) 0\nX_ERROR({x}) 1\nCX 0 1\n"
            f"I_ERROR({p_I}) 0 1\nII_ERROR({p_II}) 0 1\nM({flip}) 0 1\n"
            f"DETECTOR(0, 0) rec[-2]\nOBSERVABLE_INCLUDE({observable}) rec[-1]"
        )

    base = circuit(0.1, 0.1, 0.1, 0.1, 0.1, 0)
    a = hash_of(base)
    # pinned, so maps already built and cached stay valid
    assert a == "4f20fb69d4e993f4ef2264dae7cac5af8bfd2df78360c132eef223de6868a2a6"
    # Every noise probability changed: the same hash.
    assert hash_of(circuit(0.2, 0.3, 0.4, 0.05, 0.02, 0)) == a
    # Another observable index, or another gate: another hash.
    assert hash_of(circuit(0.1, 0.1, 0.1, 0.1, 0.1, 1)) != a
    assert hash_of(base.replace("X_ERROR", "Z_ERROR")) != a
    # A probability of 0 is still the channel; no argument is no channel (a
    # readout without one has no flip component): another hash.
    assert hash_of(circuit(0.1, 0.1, 0.0, 0.1, 0.1, 0)) == a
    assert hash_of(base.replace("M(0.1) 0 1", "M 0 1")) != a
    assert hash_of(base.replace("M(0.1) 0 1", "M(0.1) 0\nM 1")) != hash_of(
        base.replace("M(0.1) 0 1", "M 0\nM(0.1) 1")
    )


def test_the_structure_hash_sees_swapped_observable_indices() -> None:
    a = stim.Circuit(
        "R 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]"
    )
    b = stim.Circuit(
        "R 0 1\nM 0 1\nOBSERVABLE_INCLUDE(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    assert C.structure_hash(C.read(a)) != C.structure_hash(C.read(b))
