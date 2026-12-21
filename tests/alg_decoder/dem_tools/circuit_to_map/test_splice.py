"""
`Splicer` against an independent, instruction-by-instruction build of every
single-loss circuit, for every loss slot in both lost-readout models.
`cross_check_stim` uses the same splicer, so it cannot catch a splicing error.
"""

from __future__ import annotations

import pytest
import stim
from small_loss_circuits import steane_memory

from alg_decoder.dem_tools.circuit_to_map.circuit import (
    BASIS,
    CONJUGATE,
    MEASURE,
    RESET,
    read,
)
from alg_decoder.dem_tools.circuit_to_map.locations import locations
from alg_decoder.dem_tools.circuit_to_map.splice import Splicer


def naive_single_loss(
    flat: stim.Circuit, layer: int, q: int, zero: bool
) -> stim.Circuit:
    """
    Write out a single-loss circuit instruction by instruction.

    Args:
        flat: flattened circuit, SWAPs relabeled.
        layer: the `I_ERROR` instruction (its ordinal) the atom is lost at.
        q: the lost atom.
        zero: reset the atom in the measured basis (True) or in a conjugate
            basis (False) before its healing measurement.

    Returns:
        The circuit with atom `q` lost at the `layer`-th `I_ERROR` instruction.

    """
    i_errors = [i for i, ins in enumerate(flat) if ins.name == "I_ERROR"]
    start = i_errors[layer]
    detect = None
    for i in range(start + 1, len(flat)):
        if flat[i].name in MEASURE and q in [t.value for t in flat[i].targets_copy()]:
            detect = i
            break
    erase = None  # the first MPP between the loss and `detect` that reads q
    for i in range(start + 1, len(flat) if detect is None else detect):
        if flat[i].name == "MPP" and q in [t.value for t in flat[i].targets_copy()]:
            erase = i
            break
    aux = flat.num_qubits

    out = stim.Circuit()
    for i, ins in enumerate(flat):
        name, targets = ins.name, ins.targets_copy()
        gate = stim.gate_data(name)
        if i == detect:
            basis = BASIS[name]
            out.append(RESET[basis] if zero else RESET[CONJUGATE[basis]], [q])
        if i == erase:  # q maximally mixed: a Bell pair with a fresh qubit
            out.append("R", [q, aux])
            out.append("H", [aux])
            out.append("CX", [aux, q])
        if name in MEASURE:
            out.append(name, targets)  # the readout flip is noise: dropped
        elif name == "OBSERVABLE_INCLUDE":
            out.append("DETECTOR", targets)
        elif gate.is_noisy_gate and not gate.produces_measurements:
            continue  # noise; a noiseless MPP (stim's noisy gate) stays
        elif gate.is_two_qubit_gate and start < i and (detect is None or i < detect):
            kept: list[stim.GateTarget] = []
            for a, b in zip(targets[::2], targets[1::2]):
                if q not in (a.value, b.value):
                    kept += [a, b]
            out.append(name, kept, ins.gate_args_copy())
        else:
            out.append(ins)
    return out


def _dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    return circuit.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )


SWAP_CIRCUIT = stim.Circuit(
    """
    R 0 1 2
    I_ERROR(0.01) 0 1 2
    CX 0 1
    I_ERROR(0.01) 0 1
    SWAP 1 2
    I_ERROR(0.01) 1 2
    CX 1 0
    I_ERROR(0.01) 0 1
    M 0 1 2
    DETECTOR rec[-3]
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-2]
    """
)
Y_CIRCUIT = stim.Circuit(
    "RY 0 1\nI_ERROR(0.01) 0 1\nCY 0 1\nI_ERROR(0.01) 0 1\n"
    "MY 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
)


#: Circuits whose noiseless form puts two equal instructions side by side,
#: which stim merges into one when appended: two gates either side of a
#: channel, two readouts that differ only in their flip.
GATES_ACROSS_NOISE = stim.Circuit(
    """
    RX 0 2
    R 1 3
    I_ERROR(0.01) 0 1 2 3
    CX 0 1
    DEPOLARIZE2(0.01) 0 1
    CX 2 3
    I_ERROR(0.01) 0 1 2 3
    M 0 1 2 3
    DETECTOR rec[-4] rec[-3]
    DETECTOR rec[-2] rec[-1]
    """
)
READOUTS_BY_FLIP = stim.Circuit(
    """
    R 0 1 2
    I_ERROR(0.01) 0 1 2
    CX 0 1
    CX 1 2
    I_ERROR(0.01) 0 1 2
    M(0.01) 0
    M(0.02) 1
    I_ERROR(0.01) 0 1 2
    M(0.03) 1
    CX 2 0
    M 0 2
    DETECTOR rec[-5]
    DETECTOR rec[-4]
    DETECTOR rec[-3]
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    """
)
#: An ideal check (noiseless MPP) at either end: the first declares the
#: state, the last reads the atoms before the Z measurements that herald their
#: loss. A lost atom's CXs are cut, and the last MPP reads it erased (mixed
#: with a fresh qubit just before it).
MPP_CIRCUIT = stim.Circuit(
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


@pytest.mark.parametrize(
    "name, circuit",
    [
        ("steane", steane_memory(rounds=2)),
        ("steane_corr", steane_memory(rounds=2, p3=5e-4)),
        ("swap", SWAP_CIRCUIT),
        ("y", Y_CIRCUIT),
        ("gates_across_noise", GATES_ACROSS_NOISE),
        ("readouts_by_flip", READOUTS_BY_FLIP),
        ("mpp", MPP_CIRCUIT),
    ],
)
def test_the_splicer_is_the_instruction_by_instruction_circuit(
    name: str, circuit: stim.Circuit
) -> None:
    flat = read(circuit)
    locs = locations(flat, commute=False)
    splicer = Splicer(flat)
    n_checked = 0
    for layer, q in zip(locs.target_layer, locs.target_qubit):
        for zero in (True, False):
            want = _dem(naive_single_loss(flat, int(layer), int(q), zero))
            got = _dem(splicer.build(int(layer), int(q), zero))
            assert got == want, (name, int(layer), int(q), zero)
            n_checked += 1
    assert n_checked > 0


@pytest.mark.parametrize("circuit", [GATES_ACROSS_NOISE, READOUTS_BY_FLIP, MPP_CIRCUIT])
def test_the_base_has_one_instruction_per_kept_one(circuit: stim.Circuit) -> None:
    """
    Each kept instruction is its own `base` instruction at `pos`.

    `Splicer.build` slices by `pos`; where stim would merge two, a TICK keeps
    them apart.
    """
    flat = read(circuit)
    splicer = Splicer(flat)
    merged = 0
    for i, ins in enumerate(flat):
        p = splicer.pos[i]
        if p < 0:
            continue
        got = splicer.base[p]
        assert got.name == (
            "DETECTOR" if ins.name == "OBSERVABLE_INCLUDE" else ins.name
        )
        assert got.targets_copy() == ins.targets_copy()
        merged += p > 0 and splicer.base[p - 1].name == "TICK"
    assert merged > 0, "nothing would have merged: the check is vacuous"


def test_an_mpp_reads_a_lost_atom_erased() -> None:
    """
    Atom 0 lost after its CX: the last MPP's Z0*Z1 (detector 1) is a gauge coin.

    Its Z1*Z2 (detector 2) is untouched; without erasure Z0*Z1 would be
    deterministic.
    """
    flat = read(MPP_CIRCUIT)
    dem = _dem(Splicer(flat).build(1, 0, True))
    flipped = [
        {t.val for t in e.targets_copy() if t.is_relative_detector_id()}
        for e in dem.flattened()
        if e.type == "error" and e.args_copy()[0] == 0.5
    ]
    assert {1} in flipped
    assert not any(2 in f for f in flipped)
