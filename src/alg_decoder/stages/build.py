"""
The stage build: a config's stages to runnable stages, in cascade order.

Every cascade stage is built here (`full_shot.py`, and `window.py` once per
window kind). The config arrives as the protocols below (`ConfigSpec`), since
the stages never import the config.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.loss.graph import FactorGraph
from alg_decoder.loss.loss_model import LossModel, require_ladder
from alg_decoder.stages.cpu import CPU_KINDS
from alg_decoder.stages.kind import Place, StageSpec
from alg_decoder.stages.registry import KINDS, runs_ladder

if TYPE_CHECKING:
    from alg_decoder.protocol import Stage


class DecoderSpec(Protocol):
    """What the build reads of a `config.DecoderConfig`."""

    @property
    def stages(self) -> tuple[StageSpec, ...]:
        """The cascade's stages, in order."""
        ...

    @property
    def blend_alpha(self) -> float:
        """The loss blend."""
        ...


class ExecutionSpec(Protocol):
    """What the build reads of a `config.ExecutionConfig`."""

    @property
    def devices(self) -> str:
        """Which of the cascade's stages an instance builds: "all", "gpu" or "cpu"."""
        ...

    @property
    def stages(self) -> Mapping[str, Any]:
        """Stage name -> its kind's execution dataclass, for every stage."""
        ...


class ConfigSpec(Protocol):
    """What the build reads of a `config.Config`."""

    @property
    def decoder(self) -> DecoderSpec:
        """What decodes."""
        ...

    @property
    def execution(self) -> ExecutionSpec:
        """How it runs."""
        ...


def build_stage(
    ctx: FactorGraph | DemContext,
    stage: StageSpec,
    execution: Any,
    *,
    blend_alpha: float,
    place: Place | None = None,
) -> Stage:
    """
    Build one stage on a context.

    Args:
        ctx: the DEM: its factor graph, or its `DemContext`.
        stage: a checked `config.StageConfig`.
        execution: the stage's execution settings, its kind's
            `execution_type` value.
        blend_alpha: the decoder's loss blend (0.0 on a lossless context).
        place: where the stage sits in its cascade; None: alone.

    Returns:
        The runnable stage.

    """
    kind = KINDS[stage.kind]
    return kind.build(ctx, stage, execution, float(blend_alpha), place or Place())


def build_stages(
    ctx: FactorGraph | DemContext,
    cfg: ConfigSpec,
    *,
    devices: Collection[str] | None = None,
    t1_chunk_scale: int = 1,
) -> list[Stage]:
    """
    Build a config's stages on a context, in cascade order.

    Positions (`Place`) count the whole cascade whatever `devices` builds, so
    a CPU-only build behaves as the in-process cascade would.

    Args:
        ctx: the DEM's factor graph (`loss.graph.factor_graph`), or its
            `DemContext` (default loss model).
        cfg: a `config.Config`.
        devices: build only the stages on these devices; None: the config's.
        t1_chunk_scale: every `gpu_bp` stage's `chunk_scale`
            (`gpu.t1_chunk_scale`).

    Returns:
        The built stages, in cascade order.

    Raises:
        ValueError: If the graph was built under correlation patches and no
            stage of the whole cascade runs the ladder.

    """
    stages = cfg.decoder.stages
    blend = cfg.decoder.blend_alpha
    ran = any(runs_ladder(s, blend) for s in stages)
    if not ran and isinstance(ctx, FactorGraph) and ctx.corr is not None:
        require_ladder(
            LossModel(correlation_patches=True), runs_ladder=False, where="the cascade"
        )
    if devices is None and cfg.execution.devices != "all":
        devices = {cfg.execution.devices}
    executions = dict(cfg.execution.stages)
    if t1_chunk_scale != 1:
        for s in stages:
            if s.kind == "gpu_bp":
                executions[s.name] = replace(
                    executions[s.name], chunk_scale=int(t1_chunk_scale)
                )
    # The last CPU strategy records its failed shots' work, not an ip stage
    # after it (on the cpu device too, but with no CPU tally).
    strategies = set(CPU_KINDS.values())
    cpu = [i for i, s in enumerate(stages) if s.kind in strategies]
    shared: dict[Any, Any] = {}
    built = []
    for i, s in enumerate(stages):
        if devices is not None and KINDS[s.kind].device not in devices:
            continue
        place = Place(
            terminal=i == len(stages) - 1,
            last_cpu=bool(cpu) and i == cpu[-1],
            shared=shared,
        )
        built.append(
            build_stage(ctx, s, executions[s.name], blend_alpha=blend, place=place)
        )
    return built


def takes_device_priors(stages: Sequence[Stage]) -> bool:
    """
    Tell whether a cascade takes its batch's priors as a cupy array.

    True when the cascade is non-empty and every stage is a `GpuStage` whose
    decoder takes them (`GpuStage.takes_device_priors`).
    """
    from alg_decoder.gpu.stage import GpuStage

    return bool(stages) and all(
        isinstance(s, GpuStage) and s.takes_device_priors for s in stages
    )


__all__ = [
    "ConfigSpec",
    "DecoderSpec",
    "ExecutionSpec",
    "build_stage",
    "build_stages",
    "takes_device_priors",
]
