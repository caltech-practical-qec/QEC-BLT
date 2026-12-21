"""
Measurement bookkeeping over a flattened stim circuit, for `windows/`.

Each function takes a flattened circuit (`flat_circuit`). Measurements are
counted as the DEM map counts them (`circuit_to_map.circuit.read`): one per
target of every measuring gate, in flattened order. So a ladder's `wire_meas`
indexes the arrays here directly.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import flatten as flat_circuit

#: The gates whose measurements the window bookkeeping counts. A subset of
#: `circuit_to_map.circuit.MEASURE` without the Y-basis gates: windows are
#: built only for Z and X memories.
MEASURING_GATES = ("M", "MX", "MR", "MRX")


def _check_counted(flat: stim.Circuit, n: int) -> None:
    """
    Refuse a circuit with measurements outside `MEASURING_GATES`.

    Any other measurement-writing gate would silently shift every later index.
    """
    if n == flat.num_measurements:
        return
    others = sorted(
        {
            ins.name
            for ins in flat
            if ins.name not in MEASURING_GATES
            and stim.gate_data(ins.name).produces_measurements
        }
    )
    raise ValueError(
        f"the circuit writes {flat.num_measurements} measurements and "
        f"{n} of them come from {MEASURING_GATES}; {others} write the rest, "
        "and the measurement indices here count only MEASURING_GATES. "
        "Measure with those, or add the new gate to MEASURING_GATES"
    )


def _measuring_spans(flat: stim.Circuit) -> tuple[list[tuple[int, int, int]], int]:
    """
    List `(instruction index, first meas, last meas + 1)` per measuring gate.

    Returns the list, in order, and the measurement count.
    """
    out, n = [], 0
    for i, ins in enumerate(flat):
        if ins.name in MEASURING_GATES:
            k = len(ins.targets_copy())
            out.append((i, n, n + k))
            n += k
    _check_counted(flat, n)
    return out, n


def n_measurements(flat: stim.Circuit) -> int:
    """
    Count the measurements of a flattened circuit.

    Args:
        flat: The flattened circuit.

    Returns:
        Number of measurements.

    Raises:
        ValueError: Unless every measurement is written by a `MEASURING_GATES`
            gate.

    """
    return _measuring_spans(flat)[1]


def seam_meas(flat: stim.Circuit, n_data: int) -> list[int]:
    """
    List the measurement index just past each data measurement.

    These are the unit boundaries: every teleportation and the final readout.
    Qubits `[0, n_data)` are data qubits (for a Knill circuit, all three code
    instances). The seam sits after the data measurements so that the
    measurement closing a unit stays in its window.

    Args:
        flat: The flattened circuit.
        n_data: Number of data qubits.

    Returns:
        The seams, ascending.

    Raises:
        ValueError: On a measurement outside `MEASURING_GATES`, or if no
            measurement touches a data qubit.

    """
    spans, _ = _measuring_spans(flat)
    seams = []
    for i, lo, hi in spans:
        if any(t.value < n_data for t in flat[i].targets_copy()):
            seams.append(hi)
    if not seams:
        raise ValueError(
            f"no measuring instruction touches a data qubit (< {n_data}), so this "
            f"circuit has no unit boundary to cut at. Expected at least a final "
            f"readout."
        )
    return sorted(set(seams))


def detector_max_meas(flat: stim.Circuit) -> npt.NDArray[np.int64]:
    """
    Find the latest measurement each detector reads.

    This assigns the detector to a window: the first window in which its value
    is known.

    Args:
        flat: The flattened circuit.

    Returns:
        int64 `[n_det]` each detector's latest measurement.

    Raises:
        ValueError: On a measurement outside `MEASURING_GATES`, a detector
            that reads no measurement, or a circuit with no detector.

    """
    out, n = [], 0
    for ins in flat:
        if ins.name in MEASURING_GATES:
            n += len(ins.targets_copy())
        elif ins.name == "DETECTOR":
            recs = [
                n + t.value
                for t in ins.targets_copy()
                if t.is_measurement_record_target
            ]
            if not recs:
                raise ValueError("DETECTOR with no measurement-record target")
            out.append(max(recs))
    _check_counted(flat, n)
    if not out:
        raise ValueError("circuit has no DETECTOR instructions; nothing to window")
    return np.asarray(out, dtype=np.int64)


__all__ = [
    "MEASURING_GATES",
    "detector_max_meas",
    "flat_circuit",
    "n_measurements",
    "seam_meas",
]
