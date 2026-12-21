"""
The sparse acceptance record of a full-shot run, and what a later run takes from it.

The first entry accepts most shots, so the record lists only the shots it rejected,
each with the entry that accepted it (-1 for none), and the shots whose committed
prediction was wrong. A shot in neither list was accepted by the first entry and
decoded right.

A run whose cascade starts with the same `prefix` entries decodes only the shots those
entries rejected (`Acceptance.part`) and takes every other shot's outcome from the
record (`Reused`) without reading it. `decoder_eval.results` stores each part's record
in its shard, and `reduce` gathers them into `acceptance.npz`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import numpy.typing as npt

__all__ = ["ACCEPTANCE", "Acceptance", "Reused", "read_acceptance"]

#: the file `decoder_eval.results.reduce` writes the run's record to
ACCEPTANCE = "acceptance.npz"


@dataclasses.dataclass(frozen=True)
class Reused:
    """
    What one part takes from another run's record instead of decoding it.

    Attributes:
        items: The part's items.
        prefix: The number of leading entries the two cascades share.
        fallback_index: int64 `[m]`, ascending: the part's shots the first entry
            rejected and a later entry of the prefix accepted.
        fallback_entry: int8 `[m]`, that entry, in `[1, prefix)`.
        failed: int64 `[f]`, ascending: the part's shots an entry of the prefix
            accepted with a wrong prediction.

    """

    items: range
    prefix: int
    fallback_index: npt.NDArray[np.int64]
    fallback_entry: npt.NDArray[np.int8]
    failed: npt.NDArray[np.int64]


@dataclasses.dataclass(frozen=True)
class Acceptance:
    """
    The acceptance record of a full-shot run over its dataset.

    Attributes:
        entries: The entry names, in cascade order.
        fallback_index: int64 `[m]`, ascending: the shots the first entry rejected.
        fallback_entry: int8 `[m]`, the entry that accepted each, -1 where none
            did. A shot reached entry `j` when its value is at least `j` or -1.
        failed: int64 `[f]`, ascending: the shots with a wrong prediction.

    """

    entries: tuple[str, ...]
    fallback_index: npt.NDArray[np.int64]
    fallback_entry: npt.NDArray[np.int8]
    failed: npt.NDArray[np.int64]

    def _check(self, prefix: int) -> None:
        if not 1 <= prefix <= len(self.entries):
            raise ValueError(
                f"prefix {prefix} is not in [1, {len(self.entries)}], the record's "
                "entries"
            )

    def rejected(self, prefix: int) -> int:
        """
        The number of shots the first `prefix` entries all rejected.

        Raises:
            ValueError: When `prefix` is not in `[1, len(entries)]`.

        """
        self._check(prefix)
        entry = self.fallback_entry
        return int(((entry >= prefix) | (entry < 0)).sum())

    def part(self, items: range, prefix: int) -> tuple[npt.NDArray[np.int64], Reused]:
        """
        Split a part into the shots to decode after the shared `prefix` and the rest.

        Args:
            items: The part's items, a range of step 1.
            prefix: The number of leading entries the run shares with the record.

        Returns:
            The shots of `items` the prefix rejected, int64 ascending, which the
            run decodes with its entries from `prefix` on; and the rest.

        Raises:
            ValueError: When `prefix` is not in `[1, len(entries)]`.

        """
        self._check(prefix)
        bounds = [items.start, items.stop]
        lo, hi = np.searchsorted(self.fallback_index, bounds)
        index, entry = self.fallback_index[lo:hi], self.fallback_entry[lo:hi]
        again = (entry >= prefix) | (entry < 0)
        lo, hi = np.searchsorted(self.failed, bounds)
        failed = self.failed[lo:hi]
        reused = Reused(
            items=items,
            prefix=prefix,
            fallback_index=index[~again],
            fallback_entry=entry[~again],
            failed=failed[~np.isin(failed, index[again])],
        )
        return index[again], reused


def read_acceptance(path: str | Path) -> Acceptance:
    """Read the record `decoder_eval.results.reduce` wrote to `path`."""
    with np.load(path, allow_pickle=False) as record:
        return Acceptance(
            entries=tuple(str(name) for name in record["entries"]),
            fallback_index=record["fallback_index"],
            fallback_entry=record["fallback_entry"],
            failed=record["failed"],
        )
