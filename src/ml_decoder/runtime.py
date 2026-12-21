"""
Runtime shared by both decoders.

Weight loading, device residency (`Residency`), batch reading and upload, the decode
in the configured compile mode, the acceptance flag, autocast and the decode clock.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, TypeVar, cast

import numpy as np
import numpy.typing as npt
import torch

from .config import RuntimeSettings
from .graph_replay import DeviceFunction, GraphReplay
from .models.attn_lp_decoder.transformer_block import TransformerBlock
from .models.common.feed_forward import SwiGLUFFN

__all__ = [
    "Residency",
    "accepted_column",
    "autocast",
    "bits",
    "clock",
    "compiled",
    "host_decode",
    "load_weights",
    "optional_bits",
    "upload",
]

_COMPILED_PREFIX = "_orig_mod."
_HOST = torch.device("cpu")

_TorchCompileMode = Literal["default", "reduce-overhead", "max-autotune"]

#: Checkpoint key of the readout gauge fixing setting the model was trained with.
FIX_READOUT_GAUGE = "fix_readout_gauge"

#: Maps a batch's detector values, dirty flags and loss flags (host bool arrays, or
#: None) and the flags of a `DeviceFunction` to its result as a host bool array.
HostDecode = Callable[..., npt.NDArray[np.bool_]]

_ModuleT = TypeVar("_ModuleT", bound=torch.nn.Module)
_CallableT = TypeVar("_CallableT", bound=Callable[..., object])


def load_weights(
    model: _ModuleT,
    checkpoint: str | Path,
    runtime: RuntimeSettings,
    fix_readout_gauge: bool,
) -> _ModuleT:
    """
    Load a checkpoint's `model_state_dict` strictly and prepare the weights.

    A key prefix left by a compiled wrapper is stripped. The model stays on the host,
    in eval mode. Every `nn.Linear` is cast once to the run dtype (bfloat16 with
    `runtime.autocast_bf16`, else float32); the GroupRoPE tables and the norms stay
    float32, so a model prepared for bfloat16 runs only under `autocast(runtime)`.
    Each `TransformerBlock` and `SwiGLUFFN` then concatenates the projections that
    read the same input (`fuse`) and keeps the separate parameters, so `state_dict`
    keeps the checkpoint's keys and shapes.

    Args:
        model: The built model.
        checkpoint: The trained model's `.pt` file.
        runtime: The run dtype (`autocast_bf16`).
        fix_readout_gauge: Whether the decoder gauge-fixes the model's input. It must
            match the checkpoint's recorded `fix_readout_gauge` (False when absent):
            a model run at the other setting decodes worse with no other symptom.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        KeyError: If the file holds no `model_state_dict`.
        ValueError: If the checkpoint was trained at the other gauge fixing setting.
        RuntimeError: If a key or a shape differs from the model's.

    """
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    trained = bool(payload.get(FIX_READOUT_GAUGE, False))
    if trained != fix_readout_gauge:
        remedy = (
            "give the config the circuit's readout_gauge_fixing file"
            if trained
            else "set the config's readout_gauge_fixing to null"
        )
        raise ValueError(
            f"checkpoint {path} was trained with fix_readout_gauge={trained} and the "
            f"decoder runs with fix_readout_gauge={fix_readout_gauge}: {remedy}"
        )
    state = {
        key.removeprefix(_COMPILED_PREFIX): value
        for key, value in payload["model_state_dict"].items()
    }
    model.load_state_dict(state, strict=True)
    model = model.eval()
    dtype = torch.bfloat16 if runtime.autocast_bf16 else torch.float32
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(dtype)
    for module in model.modules():
        if isinstance(module, (TransformerBlock, SwiGLUFFN)):
            module.fuse()
    return model


def compiled(function: _CallableT, mode: _TorchCompileMode | None) -> _CallableT:
    """
    Return `function` compiled by `torch.compile` in `mode`, or unchanged for None.

    Args:
        function: A module or a callable over tensors, such as a decode on the
            device.
        mode: A `torch.compile` mode.

    """
    if mode is None:
        return function
    return cast(_CallableT, torch.compile(function, mode=mode))


def host_decode(function: DeviceFunction, runtime: RuntimeSettings) -> HostDecode:
    """
    Return a decode on the device as a function of a batch's host bits.

    `"cuda-graph"` compiles `function` in `torch.compile`'s default mode and replays
    it as a CUDA graph (`graph_replay.GraphReplay`). Every other mode uploads the
    three arrays, calls `function`, compiled in that mode or eager, and copies its
    result back.

    Args:
        function: `function(det, dirty, lost, *flags)` over bool tensors on the
            device (None for an absent input), returning one bool tensor, with no
            branch on tensor values.
        runtime: The device and the compile mode.

    Returns:
        The same function over host bool arrays, returning a host bool array.

    """
    device = torch.device(runtime.device)
    mode = runtime.compile_mode
    if mode == "cuda-graph":
        return GraphReplay(compiled(function, "default"), device)
    on_device = compiled(function, mode)

    def decode(
        det: npt.NDArray[np.bool_],
        dirty: npt.NDArray[np.bool_] | None,
        lost: npt.NDArray[np.bool_] | None,
        *flags: bool,
    ) -> npt.NDArray[np.bool_]:
        result = on_device(*upload(device, det, dirty, lost), *flags)
        decoded: npt.NDArray[np.bool_] = result.cpu().numpy()
        return decoded

    return decode


def accepted_column(obs_logits: torch.Tensor, margin: float | None) -> torch.Tensor:
    """
    Return whether each row's smallest `|observable logit|` is at least `margin`.

    One comparison on every row whatever the margin, so the margin changes no other
    output bit of a compiled or captured decode.

    Args:
        obs_logits: float `[n_shots, n_obs]`, the observable logits.
        margin: The config's `accept_margin`; None accepts every row.

    Returns:
        bool `[n_shots, 1]`.

    """
    threshold = -math.inf if margin is None else margin
    accepted: torch.Tensor = obs_logits.abs().amin(dim=1, keepdim=True) >= threshold
    return accepted


class Residency:
    """
    The device state of a decoder: its modules, and its host decode while loaded.

    `load` moves the modules to the device and builds the host decode of `function`
    in the compile mode; `unload` drops the host decode (with a `GraphReplay`'s
    graphs and buffers), moves the modules back to the host and empties torch's CUDA
    cache. The cuBLAS workspace and, in `"reduce-overhead"` mode, the memory pool of
    `torch.compile`'s CUDA graphs outlive `unload`; a caller that unloads decoders to
    free memory should use `"cuda-graph"`.

    Args:
        modules: Every module `function` reads, on the host.
        function: The decode on the device (`host_decode`); it reads the modules
            through their attributes, so moving them in place moves its state.
        runtime: The device and the compile mode.

    """

    def __init__(
        self,
        modules: Sequence[torch.nn.Module],
        function: DeviceFunction,
        runtime: RuntimeSettings,
    ) -> None:
        self._modules = tuple(modules)
        self._function = function
        self._runtime = runtime
        self._device = torch.device(runtime.device)
        self._decode: HostDecode | None = None

    def load(self) -> HostDecode:
        """Move the modules to the device; return the host decode. Idempotent."""
        if self._decode is None:
            for module in self._modules:
                module.to(self._device)
            self._decode = host_decode(self._function, self._runtime)
        return self._decode

    def unload(self) -> None:
        """Free the device state; the next `load` restores it. Idempotent."""
        self._decode = None
        for module in self._modules:
            module.to(_HOST)
        if self._device.type == "cuda":
            torch.cuda.empty_cache()


def autocast(runtime: RuntimeSettings) -> contextlib.AbstractContextManager[None]:
    """Return the bfloat16 autocast context of `runtime`, or a no-op context."""
    if not runtime.autocast_bf16:
        return contextlib.nullcontext()
    return torch.autocast(
        device_type=torch.device(runtime.device).type, dtype=torch.bfloat16
    )


def clock(device: torch.device) -> float:
    """
    Return `time.perf_counter()` after the device's queued work has finished.

    The difference of two calls is the wall time of the work between them.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def bits(
    values: npt.ArrayLike, rows: int | None, width: int, name: str
) -> npt.NDArray[np.bool_]:
    """
    Return a batch array as contiguous bools, checked against the decoder's layout.

    Args:
        values: The array of an `InputData` field.
        rows: The batch's shot count, or None to take it from `values`.
        width: Columns per shot the decoder's layout reads.
        name: The field's name, for the error.

    Raises:
        ValueError: If `values` is not `[rows, width]`.

    """
    array = np.ascontiguousarray(values, dtype=np.bool_)
    if array.ndim != 2 or array.shape[1] != width or rows not in (None, array.shape[0]):
        raise ValueError(
            f"{name} has shape {array.shape}; the decoder reads "
            f"[{'n_shots' if rows is None else rows}, {width}]"
        )
    return array


def optional_bits(
    values: npt.ArrayLike | None, rows: int, width: int, name: str
) -> npt.NDArray[np.bool_] | None:
    """Return `bits(values, rows, width, name)`, or None for an absent field."""
    return None if values is None else bits(values, rows, width, name)


def upload(
    device: torch.device,
    det: npt.NDArray[np.bool_],
    dirty: npt.NDArray[np.bool_] | None,
    lost: npt.NDArray[np.bool_] | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Copy a batch's detector values, dirty flags and loss flags to `device`."""
    return (
        torch.from_numpy(det).to(device),
        None if dirty is None else torch.from_numpy(dirty).to(device),
        None if lost is None else torch.from_numpy(lost).to(device),
    )
