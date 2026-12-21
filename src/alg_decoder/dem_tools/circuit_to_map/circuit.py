"""
Read a stim circuit for the loss model: relabel SWAPs, check, hash, read noise.

SWAP is atom transport: it moves the two atoms with their states. Loss belongs
to the atom, so `read` drops every SWAP and relabels later targets to the atom
now at each site. A swap gate must be written as three CX.

Single-qubit measurements in the Z, X and Y bases herald loss. A Pauli-product
measurement (`NOISELESS_MEASURE`) is accepted only noiseless: it heralds no
loss and reads a lost atom as erased (`splice`). A circuit ending on such
measurements needs a later single-qubit measurement of each atom to herald
its loss.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
import stim

if TYPE_CHECKING:
    import os

from alg_decoder.dem_tools.circuit_to_map.pauli import (
    KIND,
    MEAS_FLIP,
    component_probs,
    kind,
)

#: The measurements that herald a loss, and the basis each one reads.
BASIS = {"M": "Z", "MR": "Z", "MX": "X", "MRX": "X", "MY": "Y", "MRY": "Y"}
MEASURE = tuple(BASIS)
#: Idealized measurements, accepted only without a flip probability; they
#: herald no loss.
NOISELESS_MEASURE = ("MPP",)
#: The reset preparing each basis's +1 eigenstate.
RESET = {"Z": "R", "X": "RX", "Y": "RY"}
#: A basis whose eigenstates read as a coin in the given basis: the reset basis
#: an erased readout is compiled with (`splice`).
CONJUGATE = {"Z": "X", "X": "Z", "Y": "Z"}
#: Annotations: no gate, no noise, nothing a loss acts on.
ANNOTATION = {"DETECTOR", "OBSERVABLE_INCLUDE", "TICK", "QUBIT_COORDS", "SHIFT_COORDS"}
#: The instructions whose arguments are noise probabilities (Pauli channels,
#: measurement flip probabilities, loss channels), left out of the structure
#: hash.
NOISE_ARGS = set(KIND) | MEAS_FLIP | {"I_ERROR", "II_ERROR"}


class ContextBuildError(ValueError):
    """
    A circuit the loss model cannot read.
    """


def structure_hash(flat: stim.Circuit) -> str:
    """
    Hash the circuit without its noise probabilities.

    Two noise points of one circuit share the hash, so one DEM map serves
    both. Of an instruction in `NOISE_ARGS` the hash keeps whether it has an
    argument: `M 0` has no flip channel, so it differs from `M(0.01) 0`,
    while `M(0) 0` does not.

    Args:
        flat: Flattened circuit.

    Returns:
        The sha256 hex digest of the instructions.

    """
    h = hashlib.sha256()
    for ins in flat:
        targets = " ".join(str(t) for t in ins.targets_copy())
        if ins.name not in NOISE_ARGS:
            args = " ".join(str(a) for a in ins.gate_args_copy())
            line = f"{ins.name}({args}) {targets}"
        elif ins.gate_args_copy():
            line = f"{ins.name}() {targets}"
        else:  # no channel: no parentheses
            line = f"{ins.name} {targets}"
        h.update(f"{line}\n".encode())
    return h.hexdigest()


def flatten(circuit: stim.Circuit | str | os.PathLike[str]) -> stim.Circuit:
    """
    Flatten a circuit, SWAPs kept.

    Args:
        circuit: A `stim.Circuit` or the path of a .stim file.

    Returns:
        The flattened circuit.

    """
    if not isinstance(circuit, stim.Circuit):
        circuit = stim.Circuit.from_file(str(circuit))
    return circuit.flattened()


class Noise(NamedTuple):
    """
    A circuit's noise vectors, each in circuit order (`read_noise`).

    Attributes:
        p_pauli: float64 `[n_comp]`, per Pauli component: disjoint probabilities
            (DEPOLARIZE1(p): p/3 each).
        p_I: float64 `[n_slot]`, per `I_ERROR` target.
        p_II: float64 `[n_pair]`, per `II_ERROR` pair.

    """

    p_pauli: npt.NDArray[np.float64]
    p_I: npt.NDArray[np.float64]
    p_II: npt.NDArray[np.float64]

    @classmethod
    def empty(cls) -> Noise:
        """
        Return the noise of a noiseless circuit: three empty vectors.
        """
        z = np.zeros(0, np.float64)
        return cls(z, z, z)


def read_noise(flat: stim.Circuit) -> Noise:
    """
    Read the noise vectors of a flattened circuit.

    Args:
        flat: Flattened circuit, SWAPs relabeled or not (same vectors).

    Returns:
        Its `Noise`.

    """
    p: list[float]
    p_I: list[float]
    p_II: list[float]
    p, p_I, p_II = [], [], []
    for ins in flat:
        name = ins.name
        if name == "I_ERROR":
            p_I += ins.gate_args_copy() * len(ins.targets_copy())
        elif name == "II_ERROR":
            p_II += ins.gate_args_copy() * (len(ins.targets_copy()) // 2)
        elif (k := kind(ins)) is not None:
            probs = component_probs(k, ins.gate_args_copy())
            p += probs * len(ins.target_groups())
    return Noise(*(np.asarray(x, np.float64) for x in (p, p_I, p_II)))


def read(circuit: stim.Circuit | str | os.PathLike[str]) -> stim.Circuit:
    """
    Flatten a circuit and replace each SWAP by a TICK, relabeling later targets.

    Args:
        circuit: A `stim.Circuit` or the path of a .stim file.

    Returns:
        The flattened circuit with its SWAPs relabeled; the flattened circuit
        itself when it has no SWAP.

    """
    flat = flatten(circuit)
    if not any(i.name == "SWAP" for i in flat):
        return flat
    atom: dict[int, int] = {}
    out = stim.Circuit()
    for ins in flat:
        ts = ins.targets_copy()
        if ins.name == "SWAP":
            for a, b in zip(ts[::2], ts[1::2]):
                qa, qb = a.value, b.value
                atom[qa], atom[qb] = atom.get(qb, qb), atom.get(qa, qa)
            # stim fuses adjacent identical instructions; without the TICK the
            # I_ERRORs on either side could merge into one naming an atom twice.
            out.append("TICK")
            continue
        if atom:
            ts = [_relabel(t, atom) for t in ts]
            ins = stim.CircuitInstruction(ins.name, ts, ins.gate_args_copy())
        out.append(ins)
    return out


def _relabel(t: stim.GateTarget, atom: dict[int, int]) -> stim.GateTarget:
    if t.is_measurement_record_target or t.is_sweep_bit_target or t.is_combiner:
        return t
    q = atom.get(t.value, t.value)
    if q == t.value:
        return t
    for pauli in "xyz":
        if getattr(t, f"is_{pauli}_target"):
            return getattr(stim, f"target_{pauli}")(q, t.is_inverted_result_target)
    return stim.target_inv(q) if t.is_inverted_result_target else stim.GateTarget(q)


def qubits(ins: stim.CircuitInstruction) -> list[int]:
    """
    List an instruction's qubit targets.

    Args:
        ins: One circuit instruction.

    Returns:
        The qubit targets in order, repeats kept.

    """
    return [t.value for t in ins.targets_copy() if t.is_qubit_target]


def pair_sites(flat: stim.Circuit) -> list[tuple[int, int, int | None, float]]:
    """
    Find every `II_ERROR` pair and the `I_ERROR` layer right before it.

    Args:
        flat: Flattened circuit, SWAPs relabeled.

    Returns:
        `(a, b, layer, p3)` per `II_ERROR` pair in circuit order: `layer` is
        the index of the `I_ERROR` instruction directly before it (ignoring
        annotations) if it holds both atoms, else None.

    Raises:
        ContextBuildError: If an `II_ERROR` has an odd number of targets.

    """
    last: set[int]
    out: list[tuple[int, int, int | None, float]]
    layer, last, out = -1, set(), []
    for ins in flat:
        ts = qubits(ins)
        if ins.name == "I_ERROR":
            layer, last = layer + 1, set(ts)
        elif ins.name == "II_ERROR":
            if len(ts) % 2:
                raise ContextBuildError(f"II_ERROR with an odd target count: {ts}")
            p3 = float(ins.gate_args_copy()[0])
            for a, b in zip(ts[::2], ts[1::2]):
                out.append((a, b, layer if a in last and b in last else None, p3))
        elif ins.name not in ANNOTATION:
            last = set()
    return out


def check(flat: stim.Circuit) -> None:
    """
    Refuse a circuit the loss model cannot read.

    Loss is healed only at a measurement, so a bare reset of a possibly lost
    qubit is refused. The splice turns each `OBSERVABLE_INCLUDE` into a
    detector, so each observable must be written by one instruction.

    Args:
        flat: Flattened circuit, SWAPs relabeled.

    Raises:
        ContextBuildError: On an uncounted measurement gate, a noisy
            `NOISELESS_MEASURE`, a split observable, a bare reset of a possibly
            lost qubit, an `II_ERROR` pair without an `I_ERROR` on both atoms
            right before it, or an `I_ERROR` naming one atom twice.

    """
    other = {
        i.name for i in flat if stim.gate_data(i.name).produces_measurements
    } - set(MEASURE + NOISELESS_MEASURE)
    if other:
        raise ContextBuildError(
            f"only {MEASURE + NOISELESS_MEASURE} count as measurements: {other}"
        )
    noisy = {i.name for i in flat if i.name in NOISELESS_MEASURE and i.gate_args_copy()}
    if noisy:
        raise ContextBuildError(
            f"{sorted(noisy)} must be noiseless (no flip probability): the loss "
            "model reads no noise on them"
        )
    includes = Counter(
        int(i.gate_args_copy()[0]) for i in flat if i.name == "OBSERVABLE_INCLUDE"
    )
    split = sorted(k for k, n in includes.items() if n > 1)
    if split:
        raise ContextBuildError(
            f"observables {split} are each written over several OBSERVABLE_INCLUDE "
            "instructions: the loss model reads one per observable; merge each "
            "into one"
        )
    pending: set[int] = set()
    for k, ins in enumerate(flat):
        qs = set(qubits(ins))
        if ins.name == "I_ERROR":
            if len(qs) != len(qubits(ins)):
                rep = sorted(q for q in qs if qubits(ins).count(q) > 1)
                raise ContextBuildError(
                    f"I_ERROR #{k} names {len(rep)} atoms more than once (first "
                    f"{rep[:4]}): one loss channel per atom per instruction. A "
                    "repeat is a second channel merged in by a rewrite; write it "
                    "as its own instruction or combine it, 1 - (1-p1)(1-p2)"
                )
            pending |= qs
        elif ins.name in MEASURE:
            pending -= qs
        elif ins.name in RESET.values() and pending & qs:
            raise ContextBuildError(
                f"a bare {ins.name} on qubits {sorted(pending & qs)[:8]} that may "
                "be lost: loss heals only at a measurement (INVARIANTS.md #6c)"
            )
    bad = [(a, b) for a, b, layer, _ in pair_sites(flat) if layer is None]
    if bad:
        raise ContextBuildError(
            f"{len(bad)} II_ERROR pairs (first {bad[0]}) have no I_ERROR on both "
            "atoms right before them: a pair loss with no location"
        )
