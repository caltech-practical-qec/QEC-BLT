"""
Column layout of the dynamic feature segment of the full-shot tokenizer.

`DynLayout` does the column arithmetic for the detector, ancilla loss and support-loss
segments.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

__all__ = ["DynLayout"]

_NUM_CHECK_TYPES = 2


def _require_scalar_range(value: int, low: int, high: int, name: str) -> None:
    """Raise ValueError unless `value` lies in the closed range `[low, high]`."""
    if not low <= value <= high:
        raise ValueError(f"{name} {value} is outside [{low}, {high}]")


def _require_array_range(
    values: npt.NDArray[np.int32], low: int, high: int, name: str
) -> None:
    """Raise ValueError unless every entry of `values` lies in `[low, high]`."""
    if values.size and (int(values.min()) < low or int(values.max()) > high):
        raise ValueError(
            f"{name} runs over [{int(values.min())}, {int(values.max())}], "
            f"outside [{low}, {high}]"
        )


@dataclasses.dataclass(frozen=True)
class DynLayout:
    """
    Column arithmetic of one dynamic feature segment, indexed by round and role.

    The dynamic segment holds the per-shot content of a check token: detector values
    per (round, check type, state), then, in a lossy layout, ancilla measurement loss
    per (round, check type) and support loss per (readout, support position), with
    one support-loss copy per check orbit. It is the whole circuit segment, so every
    column is absolute. Every index is range-checked on use.

    Attributes:
        num_rounds: Number of syndrome extraction rounds, at least 1.
        det_states: Detector states per (round, check type): 3 lossy, 1 lossless.
        num_readouts: Number of data readouts (`MemoryLayout.num_readouts`).
        max_check_weight: Maximum check weight, the number of support positions.
        num_check_orbit: Number of check orbits.
        lossless: True when the layout has no ancilla loss and support-loss segments.

    """

    num_rounds: int
    det_states: int
    num_readouts: int
    max_check_weight: int
    num_check_orbit: int
    lossless: bool

    def __post_init__(self) -> None:
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be at least 1, got {self.num_rounds}")
        if self.det_states < 1:
            raise ValueError(f"det_states must be at least 1, got {self.det_states}")
        if self.num_readouts < 1:
            raise ValueError(
                f"num_readouts must be at least 1, got {self.num_readouts}"
            )
        if self.max_check_weight < 0:
            raise ValueError(
                f"max_check_weight must be non-negative, got {self.max_check_weight}"
            )
        if self.num_check_orbit < 0:
            raise ValueError(
                f"num_check_orbit must be non-negative, got {self.num_check_orbit}"
            )

    @property
    def det_width(self) -> int:
        """Width of the detector segment: check types x rounds `1..R+1` x states."""
        return _NUM_CHECK_TYPES * (self.num_rounds + 1) * self.det_states

    @property
    def anc_width(self) -> int:
        """Width of the ancilla loss segment, 0 when lossless."""
        return 0 if self.lossless else _NUM_CHECK_TYPES * (self.num_rounds + 1)

    @property
    def support_loss_width(self) -> int:
        """Width of one copy of the support-loss segment, 0 when lossless."""
        return 0 if self.lossless else self.num_readouts * self.max_check_weight

    @property
    def support_loss_start(self) -> int:
        """Start column of the support-loss segment within the dynamic segment."""
        return self.det_width + self.anc_width

    @property
    def dyn_dim(self) -> int:
        """Width of the dynamic segment."""
        return self.support_loss_start + self.num_check_orbit * self.support_loss_width

    @property
    def circuit_dim(self) -> int:
        """Width of the circuit segment, the one shared dynamic segment."""
        return self.dyn_dim

    def det_base_columns(
        self,
        orbits: npt.NDArray[np.int32],
        rounds: npt.NDArray[np.int32],
        check_types: npt.NDArray[np.int32],
    ) -> npt.NDArray[np.int32]:
        """
        Return the absolute column of detector state 0 for each detector.

        Add the detector state to get the column of a given state. Each argument is an
        int32 array `[n_detectors]`; rounds lie in `[1, num_rounds + 1]`.

        Raises:
            ValueError: If an index is out of range.

        """
        _require_array_range(rounds, 1, self.num_rounds + 1, "detector round")
        _require_array_range(check_types, 0, _NUM_CHECK_TYPES - 1, "check type")
        _require_array_range(orbits, 0, self.num_check_orbit - 1, "orbit")
        group = _NUM_CHECK_TYPES * (rounds - 1) + check_types
        return (group * self.det_states).astype(np.int32)

    def ancilla_columns(
        self,
        orbits: npt.NDArray[np.int32],
        rounds: npt.NDArray[np.int32],
        check_types: npt.NDArray[np.int32],
    ) -> npt.NDArray[np.int32]:
        """
        Return the absolute ancilla loss column for each ancilla measurement.

        Each argument is an int32 array `[n_measurements]`; rounds lie in
        `[0, num_rounds]`.

        Raises:
            ValueError: If the layout is lossless or an index is out of range.

        """
        if self.lossless:
            raise ValueError("a lossless layout has no ancilla measurement-loss block")
        _require_array_range(rounds, 0, self.num_rounds, "ancilla round")
        _require_array_range(check_types, 0, _NUM_CHECK_TYPES - 1, "check type")
        _require_array_range(orbits, 0, self.num_check_orbit - 1, "orbit")
        inner = self.det_width + _NUM_CHECK_TYPES * rounds + check_types
        return inner.astype(np.int32)

    def support_loss_columns(
        self,
        orbits: npt.NDArray[np.int32],
        readout: int,
        support_pos: npt.NDArray[np.int32],
    ) -> npt.NDArray[np.int32]:
        """
        Return the absolute support-loss columns of one readout.

        Args:
            orbits: int32 `[n_entries]`, check orbit of each entry.
            readout: Readout index in `[0, num_readouts)`.
            support_pos: int32 `[n_entries]`, support position of each entry.

        Raises:
            ValueError: If the layout is lossless or an index is out of range.

        """
        if self.lossless:
            raise ValueError("a lossless layout has no relative-support loss block")
        _require_scalar_range(readout, 0, self.num_readouts - 1, "readout event")
        _require_array_range(
            support_pos, 0, self.max_check_weight - 1, "relative support position"
        )
        inner = readout * self.max_check_weight + support_pos
        _require_array_range(orbits, 0, self.num_check_orbit - 1, "orbit")
        return (
            self.support_loss_start + orbits * self.support_loss_width + inner
        ).astype(np.int32)
