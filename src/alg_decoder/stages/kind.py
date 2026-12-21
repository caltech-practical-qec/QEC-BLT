"""`StageKind`: everything a stage kind declares about itself."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.protocol import Stage


class StageSpec(Protocol):
    """
    One stage of a config as the build reads it (`config.StageConfig`).

    A protocol rather than the config's type: the stages never import the
    config.
    """

    @property
    def kind(self) -> str:
        """The stage's kind, a key of `registry.KINDS`."""
        ...

    @property
    def name(self) -> str:
        """The stage's name; it keys the stage's timing."""
        ...

    @property
    def label(self) -> str:
        """The label the stage's accepts are recorded as."""
        ...

    @property
    def knobs(self) -> Any:
        """The kind's knobs, a `StageKind.knob_type` value."""
        ...


def _never(knobs: object, blend_alpha: float) -> bool:
    return False


@dataclass(frozen=True)
class Place:
    """
    Where a stage sits in the cascade being built.

    Attributes:
        terminal: the cascade's last stage. Only CPU stages read it: a
            terminal CPU stage consumes every shot it is given.
        last_cpu: the cascade's last CPU stage.
        shared: built objects the cascade's stages share (one CPU engine per
            context and loss policy).

    """

    terminal: bool = True
    last_cpu: bool = True
    shared: dict[Any, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageKind:
    """
    One decoding algorithm a cascade can run as a stage.

    A kind has no defaults: a config states every knob.

    Attributes:
        name: the kind's name, a key of `registry.KINDS`.
        device: "gpu" or "cpu".
        knob_type: a frozen dataclass of the decoding knobs; a knob nothing
            reads is None.
        execution_type: a frozen dataclass of settings that do not change a
            decode (chunk sizes, a latched BP's stops, threads).
        build: `(ctx, stage, execution, blend_alpha, place) -> stage`.
        check: `(knobs, execution, blend_alpha) -> None`: raises on a value
            that would decode other than the config says, and on a set knob
            nothing reads (except a GPU relay's leg knobs at `num_sets` 0).
        runs_ladder: `(knobs, blend_alpha) -> bool`: whether the stage runs
            the ladder, and so the context's loss model.
        label: the accept label of every stage of the kind; None: the stage's.

    """

    name: str
    device: str
    knob_type: type[Any]
    execution_type: type[Any]
    build: Callable[[FactorGraph | DemContext, StageSpec, Any, float, Place], Stage]
    check: Callable[[Any, Any, float], None] | None = None
    runs_ladder: Callable[[Any, float], bool] = _never
    label: str | None = None


__all__ = ["Place", "StageKind", "StageSpec"]
