"""
A part's run saved between two launches, so that a later attempt continues it.

`Checkpointer.step`, called after every launch, overwrites one file with the run's
`RunState` once `period_s` seconds have passed since the last save; the next
attempt's `load` returns the state when it is of the same items and cascade. No
signal is caught, so an attempt that dies loses what it decoded since the last save.
With decoders that decide each row alone, a resumed part's per-item results are
those of an uninterrupted run; only the launches differ.

A save is a temporary file renamed onto the checkpoint, so the file is never a partial
save. `load` verifies the archive's checksums; a file that does not read back (damaged
by the storage below) is a warning and a part that starts over, never an error.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt

from decoder_eval.results import _write_npz

__all__ = ["Checkpointer", "RunState", "checkpoint_name"]

log = logging.getLogger(__name__)


def checkpoint_name(rank: int, world: int) -> str:
    """The file name of the checkpoint of rank `rank` of `world`."""
    return f"checkpoint_{rank:04d}_of_{world:04d}.npz"


@dataclasses.dataclass(frozen=True)
class RunState:
    """
    A part's run between two launches (`cascade._Run`), `n` items.

    Attributes:
        index: int64 `[n]`, the global index of each row.
        entries: The entry names, in cascade order.
        window: int64 `[n]`, each row's next window.
        imprint: bool `[n, imprint_width]`, its incoming imprint.
        obs: bool `[n, n_obs]`, the XOR of the committed windows.
        accept: int8 `[n, n_windows]`, the accepting entry per window.
        stamp: int64 `[n]`, the commits when each row entered its buffer.
        queued: int64, the rows every buffer holds, buffer after buffer, with
            the rows of launches read ahead but not decoded back in theirs.
        queue_sizes: int64 `[n_buffers]`, the rows of each buffer in `queued`.
        launches: `LAUNCH_DTYPE`, the launches so far.
        wall_seconds: Wall time of the part so far.

    """

    index: npt.NDArray[np.int64]
    entries: tuple[str, ...]
    window: npt.NDArray[np.int64]
    imprint: npt.NDArray[np.bool_]
    obs: npt.NDArray[np.bool_]
    accept: npt.NDArray[np.int8]
    stamp: npt.NDArray[np.int64]
    queued: npt.NDArray[np.int64]
    queue_sizes: npt.NDArray[np.int64]
    launches: npt.NDArray[np.void]
    wall_seconds: float


_FIELDS = dataclasses.fields(RunState)


class Checkpointer:
    """
    Saves a run's state to one file every period.

    Attributes:
        path: The checkpoint file.
        period_s: Seconds between two saves; `inf` never saves.
        on_save: Called after each save, e.g. to commit the volume the file is on.

    """

    def __init__(
        self,
        path: str | Path,
        period_s: float,
        on_save: Callable[[], object] | None = None,
    ) -> None:
        self.path, self.period_s, self.on_save = Path(path), period_s, on_save
        self._saved_at = time.monotonic()

    def load(
        self, index: npt.NDArray[np.int64], entries: tuple[str, ...]
    ) -> RunState | None:
        """
        The saved state when it is of the items `index` and the cascade `entries`.

        Args:
            index: int64 `[n]`, the part's items.
            entries: The entry names, in cascade order.

        Returns:
            The state, or None (the part starts over) when there is no file, the
            file does not read back (logged as a warning, never raised), or it is
            of other items or another cascade.

        """
        if not self.path.exists():
            return None
        try:
            with np.load(self.path, allow_pickle=False) as file:
                arrays = {f.name: file[f.name] for f in _FIELDS}
            state = RunState(
                **{
                    **arrays,
                    "entries": tuple(str(name) for name in arrays["entries"]),
                    "wall_seconds": float(arrays["wall_seconds"]),
                }
            )
        # a damaged archive can raise any exception type from zipfile or numpy
        except Exception as error:
            log.warning(
                "%s does not read back (%r); its part starts over", self.path, error
            )
            return None
        if state.entries != entries or not np.array_equal(state.index, index):
            log.info("%s is of other items or entries; not continued", self.path)
            return None
        return state

    def step(self, snapshot: Callable[[], RunState]) -> None:
        """
        Save `snapshot()` when the period has passed since the last save.

        Args:
            snapshot: Gives the run's state; called only when it is saved.

        """
        if time.monotonic() - self._saved_at < self.period_s:
            return
        state = snapshot()
        arrays = {f.name: np.asarray(getattr(state, f.name)) for f in _FIELDS}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_npz(self.path, arrays)
        if self.on_save is not None:
            self.on_save()
        self._saved_at = time.monotonic()
        log.info("checkpoint of %d launches at %s", len(state.launches), self.path)

    def clear(self) -> None:
        """Remove the checkpoint file, once its part's result is written."""
        self.path.unlink(missing_ok=True)
