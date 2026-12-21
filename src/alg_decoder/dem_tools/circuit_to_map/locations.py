"""
Group loss slots into locations on the wires that herald them.

Every `I_ERROR` target is a loss slot, owned by the next single-qubit
measurement of its atom (`circuit.MEASURE`), which heralds it. With
`commute=True`, a qubit's slots between two barriers (its two-qubit gates,
measurements and `II_ERROR`s) merge into one location: no single-qubit gate on
a missing atom tells when it was lost, so every slot of the cell splices to
the same circuit. An `II_ERROR` closes the cell, since each pair is located at
the `I_ERROR` right before it.

A slot never measured afterwards is unheralded and has no location. The
counts of such slots, and of those whose atom a later two-qubit gate uses,
are recorded. A slot at probability zero is still a location, so one map
serves any noise point.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import (
    MEASURE,
    NOISELESS_MEASURE,
    qubits,
)


class Locations(NamedTuple):
    """
    A circuit's loss locations.

    A location is a merged cell of slots, numbered by heralding measurement,
    then time, so a wire's locations are contiguous. A slot (target) is one
    `I_ERROR` target, in circuit order.

    Attributes:
        meas_qubit: int32 `[n_meas]`: per measurement, its atom; -1 for a
            `NOISELESS_MEASURE` product.
        loc_meas: int64 `[n_loc]`: per location, its heralding measurement.
        loc_qubit: int32 `[n_loc]`: its atom.
        loc_layer: int32 `[n_loc]`: its first slot's layer (`I_ERROR` ordinal).
        target_qubit: int32 `[n_slot]`: per slot, its atom.
        target_layer: int32 `[n_slot]`: its layer.
        target_loc: int64 `[n_slot]`: its location, -1 if unheralded.
        target_rank: int64 `[n_slot]`: its order within its location.
        num_measurements: Number of measurements.
        num_unheralded: Number of slots with no later measurement of their atom.
        num_unheralded_affecting: Of those, the number on an atom a later
            two-qubit gate uses.

    """

    meas_qubit: npt.NDArray[np.int32]
    loc_meas: npt.NDArray[np.int64]
    loc_qubit: npt.NDArray[np.int32]
    loc_layer: npt.NDArray[np.int32]
    target_qubit: npt.NDArray[np.int32]
    target_layer: npt.NDArray[np.int32]
    target_loc: npt.NDArray[np.int64]
    target_rank: npt.NDArray[np.int64]
    num_measurements: int
    num_unheralded: int
    num_unheralded_affecting: int

    @classmethod
    def empty(cls) -> Locations:
        """
        Return no measurement, location or slot (a lossless DEM).
        """
        i32, i64 = np.zeros(0, np.int32), np.zeros(0, np.int64)
        return cls(i32, i64, i32, i32, i32, i32, i64, i64, 0, 0, 0)

    def arrays(self) -> dict[str, npt.NDArray[Any]]:
        """
        Collect every field but the three counts, by name.
        """
        counts = ("num_measurements", "num_unheralded", "num_unheralded_affecting")
        return {k: v for k, v in self._asdict().items() if k not in counts}


def _is_two_qubit_gate(name: str) -> bool:
    """
    Whether `name` is a noiseless two-qubit gate, through which a lost atom
    affects its partner.
    """
    g = stim.gate_data(name)
    return g.is_two_qubit_gate and not g.is_noisy_gate


def _is_barrier(name: str) -> bool:
    """
    Whether `name` ends a cell: a two-qubit gate or an `II_ERROR`.
    """
    return name == "II_ERROR" or _is_two_qubit_gate(name)


def locations(flat: stim.Circuit, commute: bool = True) -> Locations:
    """
    Find the locations and slots of `flat`.

    A slot's layer is the ordinal of its `I_ERROR` instruction among the
    circuit's `I_ERROR` instructions, not its index in `flat`; `splice` reads
    it that way.

    Args:
        flat: Flattened circuit, SWAPs relabeled.
        commute: Merge each qubit's slots between barriers into one location;
            False makes every slot its own location.

    Returns:
        The `Locations` of `flat`.

    """
    # qubit -> its open cell's targets
    open_cell: dict[int, list[int]] = defaultdict(list)
    # qubit -> its wire so far
    closed_cells: dict[int, list[list[int]]] = defaultdict(list)
    # (qubit, its wire's cells) per measurement
    per_meas: list[tuple[int, list[list[int]]]] = []
    target_qubit: list[int]
    target_layer: list[int]
    target_instruction: list[int]
    target_qubit, target_layer, target_instruction = [], [], []
    # qubit -> its two-qubit gates' indices
    two_qubit_at: dict[int, list[int]] = defaultdict(list)
    layer = 0

    def close(q: int) -> None:
        if open_cell[q]:
            closed_cells[q].append(open_cell.pop(q))

    for i, ins in enumerate(flat):
        if _is_two_qubit_gate(ins.name):
            for q in qubits(ins):
                two_qubit_at[q].append(i)
        if ins.name == "I_ERROR":
            for q in qubits(ins):
                open_cell[q].append(len(target_qubit))
                target_qubit.append(q)
                target_layer.append(layer)
                target_instruction.append(i)
                if not commute:
                    close(q)
            layer += 1
        elif ins.name in MEASURE:
            for q in qubits(ins):
                close(q)
                per_meas.append((q, closed_cells.pop(q, [])))
        elif ins.name in NOISELESS_MEASURE:  # record places only, no herald
            per_meas += [(-1, [])] * len(ins.target_groups())
        elif commute and _is_barrier(ins.name):
            for q in qubits(ins):
                close(q)

    n_targets = len(target_qubit)
    target_location = np.full(n_targets, -1, np.int64)
    target_rank = np.zeros(n_targets, np.int64)
    loc_meas: list[int]
    loc_qubit: list[int]
    loc_layer: list[int]
    loc_meas, loc_qubit, loc_layer = [], [], []
    for m, (q, cells) in enumerate(per_meas):
        for cell in cells:
            for rank, target in enumerate(cell):
                target_location[target] = len(loc_meas)
                target_rank[target] = rank
            loc_meas.append(m)
            loc_qubit.append(q)
            loc_layer.append(target_layer[cell[0]])

    n_unheralded = n_affecting = 0
    for target in range(n_targets):
        if target_location[target] >= 0:
            continue
        n_unheralded += 1
        later = [
            i
            for i in two_qubit_at[target_qubit[target]]
            if i > target_instruction[target]
        ]
        if later:
            n_affecting += 1

    return Locations(
        meas_qubit=np.asarray([q for q, _ in per_meas], np.int32),
        loc_meas=np.asarray(loc_meas, np.int64),
        loc_qubit=np.asarray(loc_qubit, np.int32),
        loc_layer=np.asarray(loc_layer, np.int32),
        target_qubit=np.asarray(target_qubit, np.int32),
        target_layer=np.asarray(target_layer, np.int32),
        target_loc=target_location,
        target_rank=target_rank,
        num_measurements=len(per_meas),
        num_unheralded=n_unheralded,
        num_unheralded_affecting=n_affecting,
    )
