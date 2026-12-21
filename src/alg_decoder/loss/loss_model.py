"""
The loss model: what the decoder believes about atom loss beyond the DEM.

The model belongs to the decoder's view of the DEM, not to a stage: every
stage and window shares one DEM, and the decoder builds its factor graph under
its config's `LossModel`. Every option defaults off, so `LossModel()` is the
DEM as built. Only ladder-running stages read the model, so a model no stage
would run the ladder for is refused (`require_ladder`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, cast


@dataclass(frozen=True)
class LossModel:
    """
    Model options a factor graph is built with; a config's
    `decoder.loss_model` block.

    Attributes:
        correlation_patches: model correlated two-atom loss (`II_ERROR`) by a
            factor between the two wires' ladders per correlated gate; needs
            a DEM carrying the correlated-gate table.

    Raises:
        TypeError: If a field is not a bool.

    """

    correlation_patches: bool = False

    def __post_init__(self) -> None:
        for f in fields(self):
            if not isinstance(getattr(self, f.name), bool):
                raise TypeError(
                    f"LossModel.{f.name} must be a bool, got {getattr(self, f.name)!r}"
                )

    @classmethod
    def of(cls, spec: LossModel | Mapping[str, Any] | None) -> LossModel:
        """
        Read a `LossModel` from itself, None (the default) or its dict form.

        Raises:
            ValueError: If the mapping names an unknown option.

        """
        if spec is None:
            return cls()
        if isinstance(spec, cls):
            return spec
        spec = dict(cast("Mapping[str, Any]", spec))
        unknown = set(spec) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(
                f"unknown loss-model option(s) {sorted(unknown)}; known: "
                f"{sorted(f.name for f in fields(cls))}"
            )
        return cls(**spec)

    def as_dict(self) -> dict[str, bool]:
        """The non-default options only: `{}` for the plain DEM."""
        return {k: v for k, v in asdict(self).items() if v}

    @property
    def is_default(self) -> bool:
        """Whether every option is off: the DEM as built."""
        return not self.as_dict()


def require_ladder(
    loss_model: LossModel | Mapping[str, Any] | None,
    *,
    runs_ladder: bool,
    where: str,
) -> None:
    """
    Refuse a non-default loss model that no stage would run the ladder for.

    The model lives in the ladder's factors, so a decoder that only masks
    would ignore it.

    Args:
        loss_model: the loss model, in any form `LossModel.of` reads.
        runs_ladder: whether any stage of `where` runs the ladder.
        where: what is being built, named in the error.

    Raises:
        ValueError: If `loss_model` is non-default and `runs_ladder` is False.

    """
    model = LossModel.of(loss_model)
    if not model.is_default and not runs_ladder:
        raise ValueError(
            f"{where} never runs the ladder, so the loss model "
            f"{model.as_dict()} would be ignored. Run the ladder: "
            "decoder.blend_alpha > 0, and mem_ladder on a cpu_quorum_relay "
            'of relay_kind "mem"'
        )


__all__ = ["LossModel", "require_ladder"]
