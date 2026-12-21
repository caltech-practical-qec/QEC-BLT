"""
Configuration of the ML decoders, loaded strictly from JSON.

`FullShotConfig` describes the full-shot decoder, `WindowConfig` the window decoder
of an imprint model and an observable model, and `JointWindowConfig` the window
decoder of one joint model. A config names the checkpoint, the code file, the
architecture settings the checkpoint was trained with, its readout gauge fixing (if
any), and how the model runs. `from_json` refuses a missing or unknown key.

The checkpoint loads strictly, so a setting that changes a weight's name or shape
(backbone sizes, `activation` between `"SwiGLU"` and another, `lossless`, the window
layout) fails the load. Settings that change no shape (`imprint_osd`, `osd_order`,
`accept_margin`, `runtime`, a joint config's split of the same
`commit_units + buffer_units`) decode the same weights another way.
"""

from __future__ import annotations

import dataclasses
import json
import math
import typing
from pathlib import Path
from typing import Literal, TypeVar

__all__ = [
    "FullShotConfig",
    "JointWindowConfig",
    "ModelSettings",
    "RuntimeSettings",
    "WindowConfig",
]

#: How a decoder compiles its decode; None runs it eagerly. `"cuda-graph"` compiles
#: in the default mode and replays one CUDA graph captured by `graph_replay`; the
#: others are `torch.compile` modes.
CompileMode = Literal["default", "reduce-overhead", "max-autotune", "cuda-graph"]

_ConfigT = TypeVar("_ConfigT")


@dataclasses.dataclass(frozen=True)
class ModelSettings:
    """
    Backbone settings of one model, as the checkpoint was trained.

    Attributes:
        embed_dim: Width of the residual stream.
        num_heads: Attention heads per block.
        num_layers: Transformer blocks in the backbone.
        hidden_factor: Feed-forward width over `embed_dim`.
        activation: Feed-forward activation name.
        gated_attn: Whether attention outputs are gated.
        head_dim: Per-head width; None infers `embed_dim // num_heads`.

    Raises:
        ValueError: If `head_dim` is below 1, or is None and `num_heads` does not
            divide `embed_dim`.

    """

    embed_dim: int
    num_heads: int
    num_layers: int
    hidden_factor: float
    activation: str
    gated_attn: bool
    head_dim: int | None

    def __post_init__(self) -> None:
        _ = self.resolved_head_dim

    @property
    def resolved_head_dim(self) -> int:
        """Return the attention head width."""
        if self.head_dim is not None:
            if self.head_dim < 1:
                raise ValueError(f"head_dim must be positive, got {self.head_dim}")
            return self.head_dim
        if self.embed_dim % self.num_heads:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads "
                f"({self.num_heads}) when head_dim is null"
            )
        return self.embed_dim // self.num_heads


@dataclasses.dataclass(frozen=True)
class RuntimeSettings:
    """
    How a decoder runs; none of these settings changes the model's weights.

    Attributes:
        device: Torch device string, e.g. `"cuda"` or `"cpu"`.
        autocast_bf16: Run the models under bfloat16 autocast.
        compile_mode: How the decode is compiled (`CompileMode`), or None to run
            eagerly. `"cuda-graph"` needs a CUDA device.

    Raises:
        ValueError: If `compile_mode` is `"cuda-graph"` on a non-CUDA device.

    """

    device: str
    autocast_bf16: bool
    compile_mode: CompileMode | None

    def __post_init__(self) -> None:
        if self.compile_mode == "cuda-graph" and not self.device.startswith("cuda"):
            raise ValueError(
                f'compile_mode "cuda-graph" replays a CUDA graph and device is '
                f"{self.device!r}"
            )


@dataclasses.dataclass(frozen=True)
class FullShotConfig:
    """
    The full-shot decoder: the attention decoder over every round of a shot.

    Attributes:
        checkpoint: The trained model's `.pt` file.
        code_path: The code's `.npz` as QEC-Atom saves a `LiftedProductCode`, at
            `<dir>/codes/<name>.npz`; the irreps are read from the group dumps in
            `<dir>/groups/` (`irreps.group_dump_dir`).
        model: Backbone settings.
        lossless: True for a model trained without the loss feature segments.
        readout_gauge_fixing: The full-shot readout gauge fixing (`.npz`) of a model
            trained with `fix_readout_gauge`; None for one trained on the recorded
            detector values.
        runtime: How the model runs.
        accept_margin: A row is accepted when its smallest observable `|logit|` is
            at least this; None accepts every row.

    Raises:
        ValueError: If `accept_margin` is not None or a finite number >= 0.

    """

    checkpoint: str
    code_path: str
    model: ModelSettings
    lossless: bool
    readout_gauge_fixing: str | None
    runtime: RuntimeSettings
    accept_margin: float | None

    def __post_init__(self) -> None:
        _check_accept_margin(self.accept_margin)

    @classmethod
    def from_json(cls, path: str | Path) -> FullShotConfig:
        """
        Load a config file.

        Raises:
            ValueError: If a key is missing or unknown at any level.

        """
        return _from_dict(cls, json.loads(Path(path).read_text()), "config")


@dataclasses.dataclass(frozen=True)
class WindowConfig:
    """
    The window decoder: imprint model, imprint OSD and observable model on a window.

    `checkpoint`, `code_path`, `lossless`, `runtime` and `accept_margin` mean what
    they mean in `FullShotConfig`.

    Attributes:
        imprint_model: Backbone settings of the imprint model.
        obs_model: Backbone settings of the observable model.
        commit_units: Body units whose logical flip a window commits.
        buffer_units: Body units after the commit region that the window reads.
        window_span: Units after the commit region that the next imprint covers.
        imprint_osd: Repair a next imprint that misses the window's metacheck parity
            by OSD-CS before the observable model reads it.
        osd_order: OSD-CS order of the imprint OSD.
        readout_gauge_fixing: The body unit's readout gauge fixing (`.npz`) of a
            model trained with `fix_readout_gauge`; None for one trained on the
            recorded detector values.

    Raises:
        ValueError: If the window layout, `osd_order` or `accept_margin` is invalid.

    """

    checkpoint: str
    code_path: str
    imprint_model: ModelSettings
    obs_model: ModelSettings
    commit_units: int
    buffer_units: int
    window_span: int
    lossless: bool
    imprint_osd: bool
    osd_order: int
    readout_gauge_fixing: str | None
    runtime: RuntimeSettings
    accept_margin: float | None

    def __post_init__(self) -> None:
        _check_window(self.commit_units, self.buffer_units, self.window_span)
        _check_osd_order(self.osd_order)
        _check_accept_margin(self.accept_margin)

    @classmethod
    def from_json(cls, path: str | Path) -> WindowConfig:
        """
        Load a config file.

        Raises:
            ValueError: If a key is missing or unknown at any level.

        """
        return _from_dict(cls, json.loads(Path(path).read_text()), "config")


@dataclasses.dataclass(frozen=True)
class JointWindowConfig:
    """
    The joint window decoder: one model with an imprint head and an observable head.

    The ablation of `WindowConfig` without conditioning: the repaired imprint is not
    fed back, so the logical flip is that of the one forward pass. `joint_model` holds
    the backbone settings; every other key means what it means in `WindowConfig`.

    Raises:
        ValueError: As `WindowConfig`.

    """

    checkpoint: str
    code_path: str
    joint_model: ModelSettings
    commit_units: int
    buffer_units: int
    window_span: int
    lossless: bool
    imprint_osd: bool
    osd_order: int
    readout_gauge_fixing: str | None
    runtime: RuntimeSettings
    accept_margin: float | None

    def __post_init__(self) -> None:
        _check_window(self.commit_units, self.buffer_units, self.window_span)
        _check_osd_order(self.osd_order)
        _check_accept_margin(self.accept_margin)

    @classmethod
    def from_json(cls, path: str | Path) -> JointWindowConfig:
        """
        Load a config file.

        Raises:
            ValueError: If a key is missing or unknown at any level.

        """
        return _from_dict(cls, json.loads(Path(path).read_text()), "config")


def _check_window(commit_units: int, buffer_units: int, window_span: int) -> None:
    """
    Refuse a window layout no tokenizer builds.

    Raises:
        ValueError: If `commit_units` or `buffer_units` is below 1, or `window_span`
            is outside `[1, commit_units]`.

    """
    if commit_units < 1 or buffer_units < 1:
        raise ValueError(
            f"commit_units and buffer_units must be at least 1, got "
            f"{commit_units} and {buffer_units}"
        )
    if not 1 <= window_span <= commit_units:
        raise ValueError(
            f"window_span must lie in [1, commit_units={commit_units}], got "
            f"{window_span}"
        )


def _check_osd_order(osd_order: int) -> None:
    """Raise ValueError on a negative OSD order."""
    if osd_order < 0:
        raise ValueError(f"osd_order must be non-negative, got {osd_order}")


def _check_accept_margin(margin: object) -> None:
    """
    Refuse an acceptance margin no logit comparison reads as a threshold.

    Raises:
        ValueError: If `margin` is not None and not a finite number >= 0.

    """
    if margin is None:
        return
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or margin < 0
    ):
        raise ValueError(
            f"accept_margin must be null or a finite number >= 0, got {margin!r}"
        )


def _from_dict(cls: type[_ConfigT], data: object, where: str) -> _ConfigT:
    """
    Build the dataclass `cls` from a JSON object, nested dataclasses included.

    Raises:
        ValueError: If `data` is not an object, or a key is missing or unknown.

    """
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a JSON object, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown, missing = set(data) - names, names - set(data)
    if unknown or missing:
        raise ValueError(
            f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}"
        )
    values = {
        name: _from_dict(hints[name], value, f"{where}.{name}")
        if dataclasses.is_dataclass(hints[name])
        else value
        for name, value in data.items()
    }
    return cls(**values)
