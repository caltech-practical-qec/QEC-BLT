"""
Feature columns the observable model reads.

Given the next imprint, the logical flip of the commit region is independent of the
buffer's detector values, so the observable model reads the commit region's detector
columns and the orbit one-hot, never a buffer detector's fired state. A loss in the
last committed unit can herald in up to `window_span` following units, so on a lossy
window it also reads, for those units, the ancilla-loss and support-loss columns and
each detector's dirty flag with its fired state summed out.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..common.features import DET_STATES
from ..common.window.tokenizer import WindowLPTokenizer

_DIRTY_STATES = np.flatnonzero(DET_STATES & 2)


class ObsColumns(NamedTuple):
    """
    The feature columns the observable model reads.

    Attributes:
        kept: int64 `[n_kept]` feature columns read as they are.
        dirty: int64 `[n_dirty, 2]` column pairs, each summed into one dirty flag.

    """

    kept: npt.NDArray[np.int64]
    dirty: npt.NDArray[np.int64]

    @property
    def width(self) -> int:
        """Columns the observable model reads from the features, before the imprint."""
        return int(self.kept.size + self.dirty.shape[0])


def obs_columns(tokenizer: WindowLPTokenizer) -> ObsColumns:
    """
    Select the observable model's feature columns of one window.

    Args:
        tokenizer: The window tokenizer whose feature layout is read.

    Returns:
        The kept columns, ascending, and the dirty-flag column pairs of the reached
        buffer rounds, in round order; no pairs on a lossless tokenizer.

    """
    unit_rounds = tokenizer.unit_rounds
    committed = tokenizer.commit_units * unit_rounds
    reached_units = tokenizer.commit_units + min(
        tokenizer.window_span, tokenizer.buffer_units
    )
    orbits = np.arange(tokenizer.orbit_onehot_start, tokenizer.feat_dim)
    if tokenizer.lossless:
        return ObsColumns(
            np.concatenate([np.arange(committed), orbits]),
            np.empty((0, 2), dtype=np.int64),
        )
    states = DET_STATES.size
    support_per_unit = (
        tokenizer.orbit_onehot_start - tokenizer.support_loss_start
    ) // tokenizer.window_units
    kept = np.concatenate(
        [
            np.arange(committed * states),
            tokenizer.ancilla_loss_start + np.arange(reached_units * unit_rounds),
            tokenizer.support_loss_start + np.arange(reached_units * support_per_unit),
            orbits,
        ]
    )
    buffer_rounds = np.arange(committed, reached_units * unit_rounds)
    dirty = buffer_rounds[:, None] * states + _DIRTY_STATES[None, :]
    return ObsColumns(kept.astype(np.int64), dirty.astype(np.int64))
