"""
`alg_decoder.problem`: QEC-Atom's contexts as DEMs and template plans.

Fast on the lossy Steane memory (`problems.steane_window_context`); the
gross144 templates are slow.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import scipy.sparse as sp
import stim
from problems import full_shot_context, noise, steane_window_context, window_context

from alg_decoder import problem
from alg_decoder.dem_tools.context import DemContext, circuit_sha256
from alg_decoder.dem_tools.map_to_context import map_to_context

if TYPE_CHECKING:
    from qec_atom.experiment import WindowContext


def _template_circuit(stream: WindowContext, commit: int, buffer: int) -> stim.Circuit:
    """
    The circuit of the template `stream` decodes through: the stream's own at
    the template's rounds (`problem.template_rounds`).
    """
    from qec_atom.data.stream_shots import stream_circuit

    rounds = int(stream.params.num_rounds)
    t = problem.template_rounds(stream.structure, rounds, commit, buffer)
    return stream_circuit(stream if t == rounds else stream.with_rounds(t))


def _structure(units_of: dict[int, int], unit_rounds: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        body_units_for=lambda rounds: units_of[rounds], unit_rounds=unit_rounds
    )


@pytest.mark.parametrize(
    ("rounds", "units", "unit_rounds", "commit", "buffer", "want"),
    [
        (1000, 247, 4, 3, 3, 40),  # one-bit-4 at 3+3: 4 units left over
        (12, 3, 2, 1, 1, 10),
        (10000, 9996, 1, 12, 12, 28),  # a standard memory at 12+12
        (9, 2, 2, 3, 3, 9),  # no BODY window: its own template
        (1000, 247, 4, 3, 2, 40),  # commit 3, buffer 2: 4 units left over
        (1000, 247, 4, 2, 3, 32),  # commit 2, buffer 3: 3 units left over
    ],
)
def test_the_template_keeps_the_residue_and_holds_one_body_window(
    rounds: int, units: int, unit_rounds: int, commit: int, buffer: int, want: int
) -> None:
    # Arrange
    template_units = units - (rounds - want) // unit_rounds
    s = _structure({rounds: units}, unit_rounds)
    # Act
    got = problem.template_rounds(s, rounds, commit, buffer)
    # Assert
    assert got == want
    if units >= commit + buffer:
        assert commit + buffer <= template_units < 2 * commit + buffer
        assert (units - template_units) % commit == 0


def test_a_steane_window_problem_has_one_window_per_kind() -> None:
    plan = problem.window_problem(
        steane_window_context(12), commit_units=1, buffer_units=1
    )
    assert len(plan.windows) == 3
    assert plan.lossy
    (p_lo, _, _), _, (_, _, e_end) = plan.layout.windows
    assert p_lo == 0 and e_end == plan.layout.n_units


def test_window_problems_are_memoized_per_context_and_window() -> None:
    ctx = steane_window_context(12)
    a = problem.window_problem(ctx, commit_units=1, buffer_units=1)
    b = problem.window_problem(ctx, commit_units=1, buffer_units=1)
    c = problem.window_problem(ctx, commit_units=2, buffer_units=1)
    other = problem.window_problem(
        steane_window_context(12), commit_units=1, buffer_units=1
    )
    assert a is b
    assert c is not a and other is not a
    problem.clear_cache()
    assert problem.window_problem(ctx, commit_units=1, buffer_units=1) is not a


def test_a_full_shot_problem_is_the_circuit_s_dem_and_memoized() -> None:
    ctx = full_shot_context("steane", rounds=6, period=2)
    dem = problem.full_shot_problem(ctx)
    assert isinstance(dem, DemContext)
    assert dem.num_detectors == ctx.circuit.num_detectors
    assert dem.num_measurements == ctx.circuit.num_measurements
    assert dem.num_mech_loss > 0
    assert problem.full_shot_problem(ctx) is dem


def test_a_lossless_circuit_has_no_loss_block() -> None:
    from problems import lossless_noise

    ctx = full_shot_context(
        "steane",
        rounds=4,
        gadget="standard",
        period=None,
        noise_params=lossless_noise(1e-3),
    )
    assert not problem.is_lossy(ctx.circuit)
    assert problem.circuit_dem(ctx.circuit).num_mech_loss == 0


def test_a_circuit_is_lossy_as_qec_atom_says() -> None:
    """
    `is_lossy` (whether a circuit gets a loss DEM) and its instruction set
    are copies of QEC-Atom's `has_loss_instructions` (whether a dataset holds
    loss flags) and its set: the two answer alike, `REPEAT` bodies included.
    """
    from qec_atom.circuit_maps import LOSS_INSTRUCTIONS, has_loss_instructions

    assert problem.LOSS_INSTRUCTIONS == LOSS_INSTRUCTIONS
    circuits = [
        stim.Circuit("I_ERROR(0.01) 0\nM 0"),
        stim.Circuit("II_ERROR(0.01) 0 1\nM 0"),
        stim.Circuit("REPEAT 2 {\n    I_ERROR(0.01) 0\n    M 0\n}"),
        stim.Circuit("X_ERROR(0.01) 0\nM 0"),
    ]
    for c in circuits:
        assert problem.is_lossy(c) == has_loss_instructions(c), str(c)
    assert [problem.is_lossy(c) for c in circuits] == [True, True, True, False]


def test_a_circuit_with_a_set_reference_bit_is_refused() -> None:
    problem.assert_zero_reference(stim.Circuit("R 0\nM 0"))
    with pytest.raises(ValueError, match="reference"):
        problem.assert_zero_reference(stim.Circuit("X 0\nM 0"))


def _flipped_before_its_last_measurement(circuit: stim.Circuit) -> stim.Circuit:
    """`circuit` with an X on its last measurement's first qubit, just before it."""
    ops = list(circuit.flattened())
    last = max(i for i, op in enumerate(ops) if op.name in ("M", "MZ", "MX", "MR"))
    out = stim.Circuit()
    for i, op in enumerate(ops):
        if i == last:
            out.append("X", [op.targets_copy()[0].value])
        out.append(op)
    return out


def test_circuit_dem_refuses_a_circuit_with_a_set_reference_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    `circuit_dem` refuses a circuit whose reference record has a set bit: here
    the lossy Steane memory with an X before its final readout, whose DEM map
    builds, so only the reference check refuses it.
    """
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    circuit = _flipped_before_its_last_measurement(
        full_shot_context("steane", rounds=6, period=2).circuit
    )
    assert problem.is_lossy(circuit)
    problem.dem_map(circuit, n_workers=1)
    with pytest.raises(ValueError, match="noiseless reference"):
        problem.circuit_dem(circuit)


def test_each_noise_point_of_one_structure_takes_its_own_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Two noise points of one circuit structure share one cached DEM map, and
    each DEM, a full shot's (`circuit_dem`) and a stream template's
    (`window_problem`), takes its own circuit's noise and is stamped with it.
    """
    # Arrange
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    other = noise(p_dep_two=3e-3, p_loss_single=2e-3, p_loss_two=4e-3, p_loss_idle=4e-4)
    points = (None, other)
    circuits = [
        full_shot_context("steane", rounds=6, period=2, noise_params=n).circuit
        for n in points
    ]
    # Act
    dems = [problem.circuit_dem(c) for c in circuits]
    streams = [
        window_context("steane", rounds=12, period=2, noise_params=n) for n in points
    ]
    plans = [problem.window_problem(s, commit_units=1, buffer_units=1) for s in streams]
    # Assert
    templates = [_template_circuit(s, 1, 1) for s in streams]
    pairs = [
        *zip(circuits, dems, strict=True),
        *zip(templates, (p.ctx for p in plans), strict=True),
    ]
    assert len(list(tmp_path.glob("*.npz"))) == 2  # one map per structure
    for circuit, dem in pairs:
        own = map_to_context(problem.dem_map(circuit), circuit)
        np.testing.assert_array_equal(dem.pauli_llr, own.pauli_llr)
        np.testing.assert_array_equal(dem.cond_llr, own.cond_llr)
    assert [d.circuit_sha256 for _, d in pairs] == [circuit_sha256(c) for c, _ in pairs]
    for a, b in (dems, [p.ctx for p in plans]):
        assert not np.allclose(a.pauli_llr, b.pauli_llr)
        assert not np.allclose(a.cond_llr, b.cond_llr)


def test_every_loss_dem_the_adapters_build_erases_the_determined_readouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The adapters build every loss DEM under the lost-readout model
    `"erase_determined"`: a full shot's DEM, a stream template's plan, its DEM
    and its kinds' contexts; the map erases the readouts the detectors
    determine, which this Z memory has.
    """
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    circuit = full_shot_context("steane", rounds=6, period=2).circuit
    plan = problem.window_problem(
        steane_window_context(12), commit_units=1, buffer_units=1
    )
    assert problem.circuit_dem(circuit).lost_readout == "erase_determined"
    assert plan.ctx.lost_readout == "erase_determined"
    # the plan's own record of the model, where it keeps one beside its DEM's
    assert getattr(plan, "lost_readout", "erase_determined") == "erase_determined"
    assert {kc.lost_readout for kc in plan.kind_ctxs} == {"erase_determined"}
    assert problem.dem_map(circuit).erased.size > 0


def test_the_dem_map_cache_is_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    circuit = stim.Circuit(str(full_shot_context("steane", rounds=4, period=2).circuit))
    # Act
    first = problem.dem_map(circuit, n_workers=1)
    files = list(tmp_path.glob("*.npz"))
    second = problem.dem_map(circuit)
    # Assert
    assert problem.map_root() == tmp_path
    assert len(files) == 1 and problem.map_code_fingerprint() in files[0].name
    assert np.array_equal(
        first.context(circuit).H_csr.toarray(), second.context(circuit).H_csr.toarray()
    )


def test_the_dem_map_cache_keeps_one_map_per_lost_readout_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A map built under one lost-readout model is never served for the other:
    the model is part of the cache key.
    """
    # Arrange
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    circuit = stim.Circuit(str(full_shot_context("steane", rounds=4, period=2).circuit))
    models = ("erase_determined", "zeroed")
    # Act
    for model in models:
        problem.dem_map(circuit, model, n_workers=1)
    files = sorted(f.name for f in tmp_path.glob("*.npz"))
    # Assert
    assert len(files) == 2
    assert all(any(f"_{m}_" in f for f in files) for m in models)


def test_the_adapter_s_dem_map_merges_the_slots_between_barriers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    `dem_map` builds every map with `commute` on, the cached map read back
    too: the cache key does not hold `commute`, so a map of the other kind
    would be served under the same name.
    """
    # Arrange
    monkeypatch.setenv(problem.CACHE_ENV, str(tmp_path))
    circuit = stim.Circuit(str(full_shot_context("steane", rounds=4, period=2).circuit))
    # Act
    built = problem.dem_map(circuit, n_workers=1)
    read = problem.dem_map(circuit)
    # Assert
    assert built.meta["commute"] is True
    assert read.meta["commute"] is True


def test_a_window_problem_runs_the_boundary_unit_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `window_problem` runs the boundary-unit check (`check_boundary_units`) on
    its template's DEM and refuses the plan when a body unit is unlike the
    body's. The measure is a stand-in that reports one such unit.
    """
    from alg_decoder.dem_tools.windows import boundary_body_units as bbu

    monkeypatch.setattr(bbu, "boundary_body_units", lambda *a: (1, 0))
    with pytest.raises(ValueError, match="1 leading and 0 trailing body units"):
        problem.window_problem(
            steane_window_context(12), commit_units=1, buffer_units=1
        )


def test_a_commit_shorter_than_the_imprint_span_is_refused() -> None:
    ctx = steane_window_context(12)
    with pytest.raises(ValueError, match="imprint_span"):
        problem.unit_layout(ctx.structure, rounds=12, commit_units=0, buffer_units=1)


def test_data_qubits_must_lead_the_stim_qubits() -> None:
    role = types.SimpleNamespace
    ok = types.SimpleNamespace(qubit_roles=[role(kind="data"), role(kind="anc")])
    bad = types.SimpleNamespace(qubit_roles=[role(kind="anc"), role(kind="data")])
    assert problem.data_qubits(ok) == 1
    with pytest.raises(ValueError, match="data qubits"):
        problem.data_qubits(bad)


def _columns(dem: DemContext) -> list[bytes]:
    """Each mechanism's H and L column and prior, as sortable bytes."""
    hl = sp.vstack([dem.H_csr, dem.L_csr]).tocsc().astype(np.uint8)
    prior = np.concatenate(
        [np.asarray(dem.pauli_llr, np.float32), np.asarray(dem.cond_llr, np.float32)]
    )
    return sorted(
        hl[:, j].toarray().tobytes() + prior[j : j + 1].tobytes()
        for j in range(hl.shape[1])
    )


def _assert_same_up_to_order(a: DemContext, b: DemContext) -> None:
    for f in (
        "num_detectors",
        "num_measurements",
        "num_observables",
        "num_mech",
        "num_mech_pauli",
    ):
        assert getattr(a, f) == getattr(b, f), f
    assert _columns(a) == _columns(b)


def test_the_template_dem_is_the_builder_s_up_to_mechanism_order() -> None:
    """
    The `stream_circuit` template's DEM is the DEM of QEC-Atom's builder
    circuit of the same experiment.
    """
    from qec_atom.data.stream_shots import stream_circuit

    ctx = steane_window_context(10)
    built = full_shot_context("steane", rounds=10, period=2)
    _assert_same_up_to_order(
        problem.circuit_dem(stream_circuit(ctx)), problem.circuit_dem(built.circuit)
    )


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["Z", "X"])
def test_the_gross_template_dem_is_the_builder_s_up_to_mechanism_order(
    basis: str,
) -> None:
    from qec_atom.data.stream_shots import stream_circuit

    ctx = window_context("gross_144_12_12", rounds=40, basis=basis)  # type: ignore[arg-type]
    built = full_shot_context("gross_144_12_12", rounds=40, basis=basis)  # type: ignore[arg-type]
    _assert_same_up_to_order(
        problem.circuit_dem(stream_circuit(ctx)), problem.circuit_dem(built.circuit)
    )
