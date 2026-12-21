"""
A decode on the device replayed as one CUDA graph that this module captures itself.

Unlike `torch.compile`'s `reduce-overhead` mode, a call does no guard checks: it
copies the batch's bits into one pinned buffer, copies that to the device, replays
the graph and copies the result to a second pinned buffer.

A graph belongs to the exact call it was captured from (batch size, present inputs,
flags), is captured on first use, and holds its own device memory; pad a varying
batch size to a few fixed ones. Weights are baked in by address: a model changed
after a capture needs a new `GraphReplay`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch

__all__ = ["GraphReplay"]

BoolArray = npt.NDArray[np.bool_]

#: Maps the detector values, the dirty flags and the loss flags of a batch (bool
#: `[n_shots, width]` tensors on the device, or None) and the flags to a bool tensor.
DeviceFunction = Callable[..., torch.Tensor]

#: Calls before the capture: they compile the function and create the library
#: handles and workspaces that must not be made during a capture.
_WARM_CALLS = 3

#: The shape of each input of a call, None for an absent one.
_Shapes = tuple[tuple[int, ...] | None, ...]


class _Capture:
    """
    One CUDA graph of a function at one batch shape, with the buffers around it.

    The inputs are contiguous spans of one flat buffer, so one copy brings a whole
    batch to the device.

    Args:
        function: The decode on the device.
        shapes: The shape of each input, None for an absent one.
        flags: The flags of the call.
        device: The CUDA device.

    Attributes:
        staged: bool, flat, on the device: the batch's bits, which the graph reads.
        result: The graph's output on the device, rewritten by every replay.

    """

    def __init__(
        self,
        function: DeviceFunction,
        shapes: _Shapes,
        flags: tuple[bool, ...],
        device: torch.device,
    ) -> None:
        sizes = [0 if shape is None else int(np.prod(shape)) for shape in shapes]
        ends = np.cumsum(sizes).tolist()
        self._spans = [slice(end - size, end) for size, end in zip(sizes, ends)]
        self._host_bits = torch.zeros(ends[-1], dtype=torch.bool).pin_memory()
        self._host_view = self._host_bits.numpy()
        self.staged = self._host_bits.to(device)
        inputs = [
            None if shape is None else self.staged[span].view(shape)
            for span, shape in zip(self._spans, shapes)
        ]
        for _ in range(_WARM_CALLS):
            function(*inputs, *flags)
        torch.cuda.synchronize(device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self.result = function(*inputs, *flags)
        self._host_result = torch.zeros(
            self.result.shape, dtype=self.result.dtype
        ).pin_memory()

    def run(self, arrays: tuple[BoolArray | None, ...]) -> BoolArray:
        """Decode one batch of the captured shape; return a new host array."""
        for span, array in zip(self._spans, arrays):
            if array is not None:
                self._host_view[span] = array.reshape(-1)
        self.staged.copy_(self._host_bits, non_blocking=True)
        self._graph.replay()
        # Not `non_blocking`: this copy waits for the graph and ends the decode.
        self._host_result.copy_(self.result)
        decoded: BoolArray = self._host_result.numpy().copy()
        return decoded


class GraphReplay:
    """
    Run a device function through CUDA graphs captured on first use.

    One instance serves one thread: a call writes buffers its captures own.

    Args:
        function: The decode on the device. When it is compiled by `torch.compile`,
            the graph replays its fused kernels.
        device: The CUDA device `function` runs on.

    """

    def __init__(self, function: DeviceFunction, device: torch.device) -> None:
        self._function = function
        self._device = device
        self._captures: dict[tuple[_Shapes, tuple[bool, ...]], _Capture] = {}

    def __call__(
        self,
        det: BoolArray,
        dirty: BoolArray | None,
        lost: BoolArray | None,
        *flags: bool,
    ) -> BoolArray:
        """
        Return `function(det, dirty, lost, *flags)` of a batch, as a host array.

        Args:
            det: bool `[n_shots, n_det]`.
            dirty: bool `[n_shots, n_det]`, or None.
            lost: bool `[n_shots, n_meas]`, or None.
            *flags: Values `function` branches on in Python, such as the record
                convention; each combination is its own graph.

        Returns:
            The function's result, a new array.

        """
        arrays = (det, dirty, lost)
        shapes = tuple(None if array is None else array.shape for array in arrays)
        capture = self._captures.get((shapes, flags))
        if capture is None:
            capture = _Capture(self._function, shapes, flags, self._device)
            self._captures[shapes, flags] = capture
        return capture.run(arrays)
