"""
The two decoder contracts every decoder of this repository satisfies.

    FullShotDecoder(config, FullShotContext).predict(InputData)
        -> (obs bool [n_shots, n_obs], accepted bool [n_shots], seconds)
    WindowDecoder(config, WindowContext).predict(WindowInputData)
        -> (obs bool [n_shots, n_obs],
            next_imprint bool [n_shots, imprint_width],
            accepted bool [n_shots], seconds)

The contexts and the shot containers are QEC-Atom's; decoders satisfy the
protocols structurally, without importing this module. Beyond the signatures: a
row with `accepted` False still holds the decoder's best guess (a decoder that
never abstains returns all True); a row's output depends on no other row and is
the same at every `cascade.Entry.widths` of its entry; nothing carries over
between calls, and all calls come from one thread; `seconds` is the wall time of
the call's own decode, device synchronized, without loading; the constructor
allocates no device memory, and `predict` loads when needed.
"""

from __future__ import annotations

import dataclasses
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt
from qec_atom.data import InputData
from qec_atom.data.data_classes import Array
from qec_atom.data.window_data import WindowInputData
from qec_atom.experiment import FullShotContext
from qec_atom.experiment.window_context import WindowContext

__all__ = ["Bits", "FullShotDecoder", "LookbackWindowInputData", "WindowDecoder"]

Bits = npt.NDArray[np.bool_]

# Covariant because protocol variance ignores `__init__`, the config's only use.
_ConfigT_co = TypeVar("_ConfigT_co", covariant=True)


@dataclasses.dataclass(frozen=True)
class LookbackWindowInputData(WindowInputData):
    """
    A window with the loss flags of the measurements right before it.

    A window decoder raises `ValueError` when it needs more columns than given.

    Attributes:
        meas_lost_before: bool `[n_shots, n_before]`, the loss flags of the
            measurements of the blocks that precede the window's first block, in
            stream order, so the last column is the measurement right before the
            window. None on a lossless stream and on a PROLOGUE.

    """

    meas_lost_before: Array | None = None


@runtime_checkable
class FullShotDecoder(Protocol[_ConfigT_co]):
    """Decode whole shots of one memory experiment."""

    def __init__(self, config: _ConfigT_co, context: FullShotContext) -> None:
        """Build the decoder of `config` for the experiment of `context`."""
        ...

    def predict(self, inputs: InputData) -> tuple[Bits, Bits, float]:
        """
        Decode a batch of shots.

        Args:
            inputs: `det_values` bool `[n_shots, n_det]`; `meas_lost` and `det_dirty`
                on a lossy experiment.

        Returns:
            The logical flip, bool `[n_shots, n_obs]`; the acceptance flag, bool
            `[n_shots]`; and the decode's wall time in seconds.

        """
        ...

    def load(self) -> None:
        """Allocate the decoder's device state. Idempotent."""
        ...

    def unload(self) -> None:
        """Free the decoder's device state; the next `load` restores it. Idempotent."""
        ...


@runtime_checkable
class WindowDecoder(Protocol[_ConfigT_co]):
    """Decode the windows of a stream, one window per call."""

    def __init__(self, config: _ConfigT_co, context: WindowContext) -> None:
        """Build the decoder of `config` for the windows of `context`."""
        ...

    def predict(self, inputs: WindowInputData) -> tuple[Bits, Bits, Bits, float]:
        """
        Decode one window of a batch of streams.

        Args:
            inputs: One window; `imprint` is the previous window's next imprint,
                which the decoder XORs onto the leading detector columns, or None
                when already applied and on a PROLOGUE.

        Returns:
            The logical flip of the commit region, bool `[n_shots, n_obs]`; the next
            imprint, bool `[n_shots, imprint_width]` (width 0 on an EPILOGUE), the
            next window's `imprint`; the acceptance flag, bool `[n_shots]`; and
            the decode's wall time in seconds.

        Raises:
            ValueError: On a window kind the decoder does not decode.

        """
        ...

    def load(self) -> None:
        """Allocate the decoder's device state. Idempotent."""
        ...

    def unload(self) -> None:
        """Free the decoder's device state; the next `load` restores it. Idempotent."""
        ...
