"""
The full-shot context's tables in model index space.

Turns the detector, ancilla measurement and readout tables of a
`qec_atom.experiment.FullShotContext` into tables indexed by round, check type and
data position, validated against the `MemoryLayout`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from qec_atom.experiment import FullShotContext, ReadoutInfo
from qec_atom.experiment.full_shot_context import ReadoutRole

if TYPE_CHECKING:
    from .lp_structure.memory_layout import MemoryLayout

__all__ = [
    "AncillaMeasTable",
    "DataReadout",
    "DataReadouts",
    "DetectorTable",
    "data_readout",
]

_CHECK_TYPE_CODE: dict[str, int] = {"X": 0, "Z": 1}


def _column(values: list[int]) -> npt.NDArray[np.int32]:
    """Return `values` as an int32 array, empty when there are none."""
    return np.array(values, dtype=np.int32) if values else np.empty(0, dtype=np.int32)


def _validate_groups(
    rounds: npt.NDArray[np.int32],
    check_type: npt.NDArray[np.int32],
    layout: MemoryLayout,
    subject: str,
    last_round: int,
) -> None:
    """
    Check that the tables agree with the memory layout, or raise ValueError.

    The last record must sit exactly at `last_round`, and every (round, check type)
    group must hold one entry per check of that type; a wrong round count would
    otherwise shift every feature silently.
    """
    if rounds.size == 0:
        raise ValueError(f"the circuit emits no {subject}")
    if int(rounds.min()) < 0 or int(rounds.max()) != last_round:
        raise ValueError(
            f"the {subject} span rounds {int(rounds.min())}..{int(rounds.max())}, "
            f"but a {layout.num_rounds}-round circuit ends at {last_round}; the "
            "context and the configured rounds disagree"
        )
    keys, counts = np.unique(
        np.stack([rounds, check_type], axis=1), axis=0, return_counts=True
    )
    for (group_round, group_type), count in zip(keys, counts):
        expected = layout.mx if int(group_type) == _CHECK_TYPE_CODE["X"] else layout.mz
        if int(count) != expected:
            raise ValueError(
                f"round {int(group_round)} carries {int(count)} type-"
                f"{int(group_type)} {subject}, not the {expected} stabilizers of "
                "that type; the context and the code disagree"
            )


@dataclasses.dataclass(frozen=True)
class DetectorTable:
    """
    The detectors of a memory circuit in model index space.

    Each entry gives the round, check type (0 = X, 1 = Z) and check of one detector, in
    detector order. Round `R + 1` is the readout round of the final data readout.

    Attributes:
        round: int32 `[n_detectors]`, detector round.
        check_type: int32 `[n_detectors]`, 0 for X and 1 for Z.
        check: int32 `[n_detectors]`, check index within its check type.

    """

    round: npt.NDArray[np.int32]
    check_type: npt.NDArray[np.int32]
    check: npt.NDArray[np.int32]

    @classmethod
    def from_context(
        cls, full_shot: FullShotContext, layout: MemoryLayout
    ) -> DetectorTable:
        """
        Build the table from the full-shot context.

        Raises:
            ValueError: If the detectors disagree with the layout, or a detector
                reads no measurement or one the context does not date.

        """
        infos = full_shot.detectors
        rounds = _column([info.round for info in infos])
        check_type = _column([_CHECK_TYPE_CODE[info.check_type] for info in infos])
        _validate_groups(rounds, check_type, layout, "detectors", layout.num_rounds + 1)
        _validate_detector_reads(full_shot)
        return cls(
            round=rounds,
            check_type=check_type,
            check=_column([info.check for info in infos]),
        )


def _validate_detector_reads(full_shot: FullShotContext) -> None:
    """
    Check that every detector reads measurements of the ancilla and readout tables.

    Raises:
        ValueError: If a detector reads no measurement, or one the context does not
            date.

    """
    dated = np.zeros(full_shot.circuit.num_measurements, dtype=np.bool_)
    for info in full_shot.ancillas:
        dated[info.meas] = True
    for readout in full_shot.readouts:
        dated[list(readout.meas)] = True
    for index, detector in enumerate(full_shot.detectors):
        reads = list(detector.meas)
        if not reads or not bool(dated[reads].all()):
            raise ValueError(
                f"detector {index} reads measurements {reads}, which the context "
                "does not all date; a detector must compare ancilla or readout "
                "measurements of the context's tables"
            )


@dataclasses.dataclass(frozen=True)
class AncillaMeasTable:
    """
    The ancilla measurements of a memory circuit in model index space.

    Attributes:
        meas_idx: int32 `[n_measurements]`, measurement record index.
        check_type: int32 `[n_measurements]`, 0 for X and 1 for Z.
        check: int32 `[n_measurements]`, check index within its check type.
        round: int32 `[n_measurements]`, measurement round in `[1, R]`.

    """

    meas_idx: npt.NDArray[np.int32]
    check_type: npt.NDArray[np.int32]
    check: npt.NDArray[np.int32]
    round: npt.NDArray[np.int32]

    @classmethod
    def from_context(
        cls, full_shot: FullShotContext, layout: MemoryLayout
    ) -> AncillaMeasTable:
        """
        Build the table from the full-shot context.

        Raises:
            ValueError: If the ancilla measurements disagree with the layout.

        """
        infos = full_shot.ancillas
        rounds = _column([info.round for info in infos])
        check_type = _column([_CHECK_TYPE_CODE[info.check_type] for info in infos])
        _validate_groups(
            rounds, check_type, layout, "ancilla measurements", layout.num_rounds
        )
        return cls(
            meas_idx=_column([info.meas for info in infos]),
            check_type=check_type,
            check=_column([info.check for info in infos]),
            round=rounds,
        )


@dataclasses.dataclass(frozen=True)
class DataReadout:
    """
    One data readout, indexed by data position rather than by qubit.

    Attributes:
        role: `"teleport"` for the live code's teleportation readout, `"partner"` for
            spare 1's in a Knill round, `"final"` for the final data readout.
        round: Round of the readout.
        meas_idx: int32 `[n_data]`, measurement record index of each data position.

    """

    role: ReadoutRole
    round: int
    meas_idx: npt.NDArray[np.int32]


def data_readout(info: ReadoutInfo, layout: MemoryLayout) -> DataReadout:
    """
    Convert one builder readout to a `DataReadout`.

    The readout may list its targets in any order, so the position of each qubit comes
    from `layout.qubit_role`, not from the target order.

    Raises:
        ValueError: If a target is not a data qubit, or the readout does not read every
            data position of exactly one code instance once.

    """
    positions = np.full(layout.n, -1, dtype=np.int32)
    codes: set[int] = set()
    for qubit, meas in zip(info.qubits, info.meas):
        role = layout.qubit_role(qubit)
        if role.kind != "data":
            raise ValueError(
                f"the {info.role} readout of round {info.round} reads qubit "
                f"{qubit}, which is a {role.kind} ancilla, not data"
            )
        codes.add(role.code_index)
        positions[role.index] = meas
    if len(codes) != 1 or int(positions.min()) < 0:
        raise ValueError(
            f"the {info.role} readout of round {info.round} covers "
            f"{len(info.qubits)} qubits of {len(codes)} blocks; a data readout "
            f"must read every position of one block of {layout.n} exactly once"
        )
    return DataReadout(role=info.role, round=info.round, meas_idx=positions)


@dataclasses.dataclass(frozen=True)
class DataReadouts:
    """
    The data readouts of a memory circuit in circuit order.

    A one-bit round contributes a `"teleport"` readout, a Knill round a `"teleport"`
    and a `"partner"` readout, and the last entry is the `"final"` data readout.

    Attributes:
        readouts: One `DataReadout` per readout.

    """

    readouts: tuple[DataReadout, ...]

    @classmethod
    def from_context(
        cls, full_shot: FullShotContext, layout: MemoryLayout
    ) -> DataReadouts:
        """
        Build the readouts from the full-shot context.

        Raises:
            ValueError: If the number of readouts is not the layout's
                `num_readouts`, or a readout is malformed.

        """
        infos = full_shot.readouts
        expected = layout.num_readouts
        if len(infos) != expected:
            raise ValueError(
                f"the circuit performs {len(infos)} data readouts, not the "
                f"{expected} a {layout.circuit_type!r} circuit with "
                f"{layout.num_tele_rounds} teleportation rounds emits"
            )
        return cls(readouts=tuple(data_readout(info, layout) for info in infos))

    @property
    def num_readouts(self) -> int:
        """Number of data readouts."""
        return len(self.readouts)
