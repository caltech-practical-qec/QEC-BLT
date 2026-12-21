"""
The Pauli map: noise channels -> components -> mechanisms, fixed by the gates.

  channel     one target group of one noise instruction, or the flip of one
              noisy measurement, in circuit order
  component   one outcome of a channel: X, Y, Z for a 1-qubit channel, stim's
              PAULI_CHANNEL_2 order (IX, ..., ZZ) for a 2-qubit one, the single
              outcome of X_ERROR / E / a flip
  mechanism   a distinct (detectors, observables) signature

Every channel is enumerated at a nominal strength, so a channel at zero can be
switched on later. `I_ERROR` and `II_ERROR` are loss and are skipped. The
priors are computed in `map_to_context.priors.pauli_priors`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import stim

PAULI_1Q = ["X", "Y", "Z"]
PAULI_2Q = [a + b for a in "IXYZ" for b in "IXYZ"][1:]  # stim's PAULI_CHANNEL_2 order
KIND = {
    "DEPOLARIZE1": "dep1",
    "DEPOLARIZE2": "dep2",
    "PAULI_CHANNEL_1": "pc1",
    "PAULI_CHANNEL_2": "pc2",
    "X_ERROR": "one",
    "Y_ERROR": "one",
    "Z_ERROR": "one",
    "E": "one",
}
#: The measurements whose argument is a readout flip channel. Equal to
#: `circuit.MEASURE`, not imported from it because `circuit` imports this module.
MEAS_FLIP = {"M", "MR", "MX", "MRX", "MY", "MRY"}
UNSUPPORTED = {"ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}
KIND_CODES = ["one", "dep1", "pc1", "dep2", "pc2", "flip"]
LABELS = {"dep1": PAULI_1Q, "pc1": PAULI_1Q, "dep2": PAULI_2Q, "pc2": PAULI_2Q}
NOMINAL = 1e-3  # analysis-only strength: zero-probability channels are enumerated too


class PauliMap(NamedTuple):
    """
    The Pauli map (`pauli_map`).

    Attributes:
        A: 0/1 `[n_mech, n_comp]`: `A[m, k] = 1` if and only if component `k`
            lands on mechanism `m`.
        H_P: `[n_det, n_mech]`: each mechanism's detectors.
        L_P: `[n_obs, n_mech]`: its observables.
        ch_kind: int8 `[n_chan]`: per channel, its kind (`KIND_CODES`).
        ch_comp_ptr: int64 `[n_chan + 1]`: its components' range.
        comp_mech: int64 `[n_comp]`: per component, its mechanism (-1: none).

    """

    A: sp.csr_matrix
    H_P: sp.csc_matrix
    L_P: sp.csc_matrix
    ch_kind: npt.NDArray[np.int8]
    ch_comp_ptr: npt.NDArray[np.int64]
    comp_mech: npt.NDArray[np.int64]

    @classmethod
    def of_graph(cls, H_P: sp.csc_matrix, L_P: sp.csc_matrix) -> PauliMap:
        """
        Build the map of a bare graph's mechanisms, with no channels.

        Used for a lossless DEM given as matrices with its own priors.

        Args:
            H_P: `[n_det, n_mech]`: each mechanism's detectors.
            L_P: `[n_obs, n_mech]`: its observables.

        Returns:
            A map with the graph's mechanisms and no channel or component.

        """
        n_mech = H_P.shape[1]
        return cls(
            A=sp.csr_matrix((n_mech, 0)),
            H_P=H_P,
            L_P=L_P,
            ch_kind=np.zeros(0, np.int8),
            ch_comp_ptr=np.zeros(1, np.int64),
            comp_mech=np.zeros(0, np.int64),
        )


def kind(ins: stim.CircuitInstruction) -> str | None:
    """
    Read a noise instruction's kind.

    Args:
        ins: One circuit instruction.

    Returns:
        A value of `KIND`, "flip" for a noisy measurement, or None for
        anything else (loss included).

    Raises:
        NotImplementedError: If the instruction is in `UNSUPPORTED`.

    """
    if ins.name in UNSUPPORTED:
        raise NotImplementedError(f"{ins.name} is not supported by the Pauli map")
    if ins.name in KIND:
        return KIND[ins.name]
    if ins.name in MEAS_FLIP and ins.gate_args_copy():  # M(0) counts: tunable later
        return "flip"
    return None


def component_probs(k: str, args: Sequence[float]) -> list[float]:
    """
    Read a channel's per-component disjoint probabilities off its arguments.

    Args:
        k: The channel's kind (`kind`).
        args: The instruction's arguments.

    Returns:
        One probability per component: p/3 each for DEPOLARIZE1(p), p/15 each
        for DEPOLARIZE2(p), the arguments of a PAULI_CHANNEL, the single
        argument otherwise.

    """
    if k == "dep1":
        return [args[0] / 3] * 3
    if k == "dep2":
        return [args[0] / 15] * 15
    if k in ("pc1", "pc2"):
        return list(args)
    return [args[0]]


def _qubit(t: stim.GateTarget) -> int:
    """Return a noise target's qubit (-1 for a record or sweep-bit target)."""
    if t.is_measurement_record_target or t.is_sweep_bit_target:
        return -1
    return cast(int, t.value)


def _pauli_letter(t: stim.GateTarget) -> str:
    """Return the Pauli a flipped-Pauli-product target applies."""
    if t.is_x_target:
        return "X"
    if t.is_y_target:
        return "Y"
    return "Z"


def _signature(
    dem_targets: list[stim.DemTarget],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return a DEM error's (sorted detectors, sorted observables)."""
    dets = tuple(sorted(t.val for t in dem_targets if t.is_relative_detector_id()))
    obs = tuple(sorted(t.val for t in dem_targets if t.is_logical_observable_id()))
    return dets, obs


def pauli_map(flat: stim.Circuit) -> PauliMap:
    """
    Build the Pauli map of a circuit.

    Mechanisms are ordered as in the circuit's own DEM, followed by those only
    a zero-probability channel reaches.

    Args:
        flat: Flattened circuit, SWAPs relabeled.

    Returns:
        The circuit's `PauliMap`.

    Raises:
        RuntimeError: If stim explains one Pauli component twice.

    """
    ch_kind: list[int]
    ch_ptr: list[int]
    ch_qubits: list[list[int]]
    key_to_channel: dict[tuple[str, int], int]
    analysis, stripped = stim.Circuit(), stim.Circuit()
    ch_kind, ch_ptr, ch_qubits, key_to_channel = [], [0], [], {}
    for i, ins in enumerate(flat):
        if ins.name in ("I_ERROR", "II_ERROR"):
            continue
        stripped.append(ins)
        k = kind(ins)
        if k is None:
            analysis.append(ins)
            continue
        nominal = [NOMINAL] * (len(ins.gate_args_copy()) if k in ("pc1", "pc2") else 1)
        tag = f"dm{i}"
        analysis.append(
            stim.CircuitInstruction(ins.name, ins.targets_copy(), nominal, tag=tag)
        )
        # one channel per target group; stim names a group by the offset of its
        # first target within the instruction (no supported noise instruction
        # has combiner targets, so groups are contiguous)
        offset = 0
        for group in ins.target_groups():
            key_to_channel[(tag, offset)] = len(ch_kind)
            offset += len(group)
            ch_kind.append(KIND_CODES.index(k))
            ch_qubits.append([_qubit(t) for t in group])
            ch_ptr.append(ch_ptr[-1] + len(LABELS.get(k, [""])))

    # mechanism order: the circuit's own DEM first, then any signature only a
    # zero-probability channel (given its nominal strength) reaches
    order: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    dem = stripped.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    ).flattened()
    for inst in dem:
        if inst.type == "error":
            order.setdefault(_signature(inst.targets_copy()), len(order))

    # every component lands on one mechanism: A[mechanism, component] = 1
    rows: list[int]
    cols: list[int]
    rows, cols = [], []
    explained = analysis.explain_detector_error_model_errors(
        reduce_to_one_representative_error=False
    )
    for explained_error in explained:
        terms = [t.dem_target for t in explained_error.dem_error_terms]
        mechanism = order.setdefault(_signature(terms), len(order))
        for site in explained_error.circuit_error_locations:
            channel = key_to_channel[
                (site.noise_tag, site.instruction_targets.target_range_start)
            ]
            labels = LABELS.get(KIND_CODES[ch_kind[channel]], [""])
            label = ""  # a one-outcome channel's only component
            if len(labels) > 1:  # which Pauli on each of the channel's qubits
                flipped: dict[int, str] = {}
                for t in site.flipped_pauli_product:
                    flipped[t.gate_target.value] = _pauli_letter(t.gate_target)
                label = "".join(flipped.get(q, "I") for q in ch_qubits[channel])
            rows.append(mechanism)
            cols.append(ch_ptr[channel] + labels.index(label))
    if len(set(cols)) != len(cols):
        raise RuntimeError("a Pauli component explained twice")
    sigs = sorted(order, key=order.get)  # type: ignore[arg-type]  # own keys: no None
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sigs), ch_ptr[-1]))
    A.sort_indices()
    comp_mech = np.full(ch_ptr[-1], -1, np.int64)
    comp_mech[cols] = rows

    def incidence(part: int, n_rows: int) -> Any:
        """
        Build the 0/1 detector (part 0) or observable (part 1) matrix, one
        column per mechanism.
        """
        ptr = np.cumsum([0] + [len(s[part]) for s in sigs])
        idx = np.asarray([x for s in sigs for x in s[part]], np.int32)
        data = np.ones(len(idx), np.uint8)
        return sp.csc_matrix((data, idx, ptr), shape=(n_rows, len(sigs)))

    return PauliMap(
        A=A,
        H_P=incidence(0, stripped.num_detectors),
        L_P=incidence(1, stripped.num_observables),
        ch_kind=np.asarray(ch_kind, np.int8),
        ch_comp_ptr=np.asarray(ch_ptr, np.int64),
        comp_mech=comp_mech,
    )
