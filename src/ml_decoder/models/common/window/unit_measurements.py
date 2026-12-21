"""
Measurement map of one body unit, used to index a window's `meas_lost` columns.

The window tokenizer reads the map to place lost ancilla measurements and lost data
readouts on check tokens.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..record_tables import data_readout

if TYPE_CHECKING:
    from qec_atom.experiment.window_context import BlockContext

    from ..lp_structure.memory_layout import MemoryLayout

__all__ = ["UnitMeasurements"]


@dataclasses.dataclass(frozen=True)
class UnitMeasurements:
    """
    The measurements of one body unit, re-based on the unit's first measurement.

    Attributes:
        num_meas_unit: Number of measurements (ancilla measurements and data readouts)
            in one unit, the width of one unit in `meas_lost`.
        ancilla: int32 `[n_check_tokens, unit_rounds]`, the unit-relative measurement
            index of each check token's ancilla in each round, `-1` where the check
            measures no ancilla that round.
        readouts: int32 `[n_readouts, n_data]`, the unit-relative measurement index of
            each data qubit at each data readout of the unit; empty on a standard unit.

    """

    num_meas_unit: int
    ancilla: npt.NDArray[np.int32]
    readouts: npt.NDArray[np.int32]

    @classmethod
    def from_block(
        cls,
        body: BlockContext,
        layout: MemoryLayout,
        unit_rounds: int,
        num_x_token: int,
        n_check_tokens: int,
    ) -> UnitMeasurements:
        """
        Read the unit measurement map off a window context's body block.

        The body block's measurements are relative to the unit.

        Args:
            body: The window context's body block.
            layout: Memory layout giving each readout qubit's data position.
            unit_rounds: Rounds per unit.
            num_x_token: Number of X check tokens, the offset of Z check tokens.
            n_check_tokens: Number of check tokens.

        Raises:
            ValueError: If the unit's measurements are not one contiguous run of the
                record.

        """
        meas = np.array(
            [info.meas for info in body.ancillas]
            + [m for readout in body.readouts for m in readout.meas],
            dtype=np.int64,
        )
        if not np.array_equal(np.sort(meas), np.arange(meas.size)):
            raise ValueError(
                f"the body unit's {meas.size} ancilla and readout measurements are "
                "not one contiguous run of the record; a window's meas_lost columns "
                "are one such run per unit"
            )
        ancilla = np.full((n_check_tokens, unit_rounds), -1, dtype=np.int32)
        for info in body.ancillas:
            token = (0 if info.check_type == "X" else num_x_token) + info.check
            ancilla[token, info.round] = info.meas
        readouts = (
            np.stack(
                [data_readout(info, layout).meas_idx for info in body.readouts]
            ).astype(np.int32)
            if body.readouts
            else np.empty((0, 0), dtype=np.int32)
        )
        return cls(num_meas_unit=int(meas.size), ancilla=ancilla, readouts=readouts)
