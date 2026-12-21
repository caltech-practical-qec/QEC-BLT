"""
The factor-graph checks of a folder of circuits
(`scripts/logic-factor-graphs/check_factor_graphs.py`): the circuit's
preparation, and one circuit end to end.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import stim

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts" / "logic-factor-graphs")
)

import check_factor_graphs  # noqa: E402


def test_strip_noise_keeps_the_noiseless_circuit() -> None:
    """Noise channels go, measurement flips go, everything else stays."""
    noisy = stim.Circuit("""
        R 0 1
        X_ERROR(0.1) 0
        CX 0 1
        DEPOLARIZE2(0.01) 0 1
        I_ERROR(0.01) 0
        M(0.02) 0 1
        DETECTOR(0, 0) rec[-1]
    """)
    want = stim.Circuit("""
        R 0 1
        CX 0 1
        M 0 1
        DETECTOR(0, 0) rec[-1]
    """)
    assert check_factor_graphs.strip_noise(noisy) == want


def test_measure_out_measures_every_qubit_left_unmeasured() -> None:
    """
    Qubit 0 is measured last (nothing added); 1 is gated after its
    measurement, 2 reset by MR, and 3's state is moved onto 4 by a SWAP: 1, 2
    and 4 are measured at the end.
    """
    circuit = stim.Circuit("""
        R 0 1 3
        M 1
        H 0 1
        M 0
        MR 2
        SWAP 3 4
    """)
    got = check_factor_graphs.measure_out(circuit)
    assert got == circuit + stim.Circuit("TICK\nM 1 2 4")


def test_a_surface_code_memory_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A distance-3 surface-code memory, through the script: its noisy circuit
    and CSV, with the memory's exact priors and its patches' 4-cycles.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    circuit.to_file(tmp_path / "surface.stim")
    monkeypatch.setattr(sys, "argv", ["check_factor_graphs.py", str(tmp_path)])
    check_factor_graphs.main()
    out = tmp_path / "factor-graph-checks"
    noisy = stim.Circuit.from_file(out / "surface.noisy.stim")
    assert "II_ERROR" in str(noisy)
    with open(out / "surface.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = {r["kind"]: r["count"] for r in rows if r["check"] == "summary"}
    assert summary["unheralded_loss"] == "0"
    assert summary["degenerate_mechanisms"] == "0"
    for kind in ("member", "dummy_edge", "common", "all", "anti_common"):
        assert summary[f"inexact_{kind}"] == "0"
    assert int(summary["averaged_member"]) > 0
    assert summary["shared_gate_cells"] == "0"
    assert summary["girth"] == "4"
    assert int(summary["correlated_pairs"]) > 0


def test_the_summary_counts_each_node_kind_on_its_own() -> None:
    """
    An inexact member and two inexact commons: a row per kind, each with
    its own count and largest spread.
    """
    from alg_decoder.loss.diagnostics import Diagnostics, InexactAverage

    diag = Diagnostics(
        degenerate=[],
        num_averages={
            "member": 5,
            "dummy_edge": 0,
            "common": 3,
            "all": 1,
            "anti_common": 0,
        },
        inexact=[
            InexactAverage("member", 0, 1, 2, 0.5),
            InexactAverage("common", 0, 2, 3, 0.25),
            InexactAverage("common", 1, 3, 2, 0.125),
        ],
        multi_patch=[],
        girth=None,
        shared_cells=[],
    )
    rows = check_factor_graphs.rows(diag, {})
    summary = {r["kind"]: r for r in rows if r["check"] == "summary"}
    assert summary["averaged_member"]["count"] == 5
    assert summary["inexact_member"]["count"] == 1
    assert summary["inexact_member"]["max_diff"] == 0.5
    assert summary["inexact_common"]["count"] == 2
    assert summary["inexact_common"]["max_diff"] == 0.25
    assert summary["inexact_all"]["count"] == 0
    assert summary["inexact_all"]["max_diff"] is None  # an empty cell
    assert sum(r["check"] == "inexact_average" for r in rows) == 3


def test_mpps_stay_noiseless_and_their_atoms_are_measured_after() -> None:
    """
    An ideal check at either end: both MPPs stay as they are; qubit 1, held
    after the first MPP and untouched in the next step, gets idle noise; the
    last MPP's atoms are measured after it, that readout taking p_data_meas.
    """
    from qec_atom.experiment import AtomicNoiseParams

    circuit = stim.Circuit("""
        MPP Z0*Z1
        TICK
        R 2
        TICK
        CX 0 2 1 2
        TICK
        M 2
        TICK
        MPP Z0*Z1
        DETECTOR rec[-1] rec[-3]
    """)
    params = AtomicNoiseParams(
        p_meas=0.01, p_data_meas=0.02, p_dep_idle=0.03, p_loss_idle=0.04
    )
    prepared = check_factor_graphs.measure_out(circuit)
    assert prepared == circuit + stim.Circuit("TICK\nM 0 1")
    noisy = check_factor_graphs.inject_noise(prepared, params)
    mpps = [i for i in noisy if i.name == "MPP"]
    assert len(mpps) == 2 and all(not i.gate_args_copy() for i in mpps)
    assert stim.CircuitInstruction("I_ERROR", [0, 1], [0.04]) in list(noisy)
    assert list(noisy)[-1] == stim.CircuitInstruction("M", [0, 1], [0.02])


def test_an_mpp_mid_step_is_refused() -> None:
    from qec_atom.experiment import AtomicNoiseParams

    circuit = stim.Circuit("R 0 1\nH 0\nMPP X0*Z1\nTICK\nM 0 1")
    with pytest.raises(ValueError, match="not after a TICK"):
        check_factor_graphs.inject_noise(circuit, AtomicNoiseParams())


def test_feedback_passes_the_injector_untouched() -> None:
    """
    A classically controlled X is a frame update: no noise on it, and it
    stays where it was (its record lookback still means the same readout).
    """
    from qec_atom.experiment import AtomicNoiseParams

    circuit = stim.Circuit("R 0 1\nTICK\nM 1\nCX rec[-1] 0\nTICK\nH 0\nTICK\nM 0 1")
    noisy = check_factor_graphs.inject_noise(
        circuit, AtomicNoiseParams(p_dep_single=0.01, p_loss_single=0.02)
    )
    names = [i.name for i in noisy]
    feedback = stim.CircuitInstruction("CX", [stim.target_rec(-1), 0])
    assert list(noisy)[names.index("M") + 1] == feedback
    assert "SHIFT_COORDS" not in names


def test_a_reset_of_a_qubit_that_may_be_lost_is_measured_first() -> None:
    """
    Qubit 1 is gated, then reset by RX without a measurement: an MX before
    the RX heralds its loss. Qubit 0's RX follows its measurement: nothing
    added. The later detector and feedback still read the readouts they read.
    """
    circuit = stim.Circuit("""
        R 0 1
        CX 0 1
        M 0
        RX 0 1
        CX rec[-1] 1
        H 0
        M 0
        MX 1
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-1]
    """)
    want = stim.Circuit("""
        R 0 1
        CX 0 1
        M 0
        MX 1
        RX 0 1
        CX rec[-2] 1
        H 0
        M 0
        MX 1
        DETECTOR rec[-4] rec[-2]
        DETECTOR rec[-1]
    """)
    got = check_factor_graphs.measure_out(circuit)
    assert got == want
    # the same detectors, deterministic both ways
    assert got.detector_error_model() == circuit.detector_error_model()


def test_an_observable_over_several_includes_becomes_one() -> None:
    """
    Observable 0 over three includes (record 0 named twice, so it cancels),
    observable 1 over one: one include each at the end, the same
    observables.
    """
    circuit = stim.Circuit("""
        R 0 1 2
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
        M 1
        OBSERVABLE_INCLUDE(1) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
        X_ERROR(0.1) 2
        M 2
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    got = check_factor_graphs.merge_observables(circuit)
    tail = stim.Circuit(
        "OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]"
    )
    assert got == stim.Circuit("R 0 1 2\nM 0 1\nX_ERROR(0.1) 2\nM 2") + tail
    assert got.detector_error_model() == circuit.detector_error_model()
