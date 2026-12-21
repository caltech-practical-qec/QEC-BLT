"""
The decoder's configuration: what decodes, and how it runs, each in full.

    from alg_decoder import config
    cfg = config.named(config.TUNED)                     # the shipped tuned config
    cfg = config.load(path)                              # or a file
    cfg.decoder     # DecoderConfig: the stages, the blend, the loss model
    cfg.execution   # ExecutionConfig: per-stage execution, devices, residency
    config.digest(cfg.decoder)                           # the decoder's identity
    sub = config.cut(cfg, ["LP2of9_c20", "R1of9_c3860"]) # a subset of the stages
    text = config.dumps(cfg)                             # the one JSON form

A config names every knob of every stage; nothing has a default. A knob nothing
would read is null and one that would be read is set; each kind's check refuses
either way round (except that a GPU relay at `num_sets` 0 keeps its later legs'
knobs). `decoder` is the decoder's identity; `execution` never changes a decode.
The shipped configs are `configs/<name>.json`, in the form `dumps` writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

from alg_decoder.loss.loss_model import LossModel
from alg_decoder.stages.registry import KINDS, check_label, check_stage_name

#: Where the shipped configs live.
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
#: The tuned loss config: what `named("tuned")` resolves to.
TUNED = "loss_relay_vote_8ms_2026_11"
#: The values of `ExecutionConfig.devices`.
DEVICES = ("all", "gpu", "cpu")
#: The values of `ExecutionConfig.resident`.
RESIDENT = ("all", "one")


# The types.


@dataclass(frozen=True)
class StageConfig:
    """
    One stage: its kind, its name, its accept label, a note, and the kind's
    knobs.

    Attributes:
        kind: the stage kind, a key of `stages.registry.KINDS`.
        name: the stage's name; it keys the stage's timing.
        label: the label the stage's accepts are recorded as.
        note: free text.
        knobs: the kind's knob dataclass (`StageKind.knob_type`), every knob
            stated.

    Raises:
        ValueError: If `kind` is not a stage kind, or `name` or `label` is not
            one the kind allows.
        TypeError: If `note` is not a str or `knobs` not the kind's knob type.

    """

    kind: str
    name: str
    label: str
    note: str
    knobs: typing.Any

    def __post_init__(self) -> None:
        kind = KINDS.get(self.kind)
        if kind is None:
            raise ValueError(
                f"stage kind must be one of {sorted(KINDS)}, got {self.kind!r}"
            )
        check_stage_name(self.name)
        check_label(kind, self.label)
        _check_type(str, self.note, f"{self.name}.note")
        _check_type(kind.knob_type, self.knobs, f"{self.name}.knobs")


@dataclass(frozen=True)
class DecoderConfig:
    """
    What decodes: a cascade of stages, the loss blend and the loss model.

    Attributes:
        stages: the cascade; a shot leaves at the first stage that accepts it.
            An ip stage can only be the last; names are unique ignoring case.
        blend_alpha: the loss blend in `[0, 1]`: 0 masks the loss
            mechanisms, above 0 runs the ladder at that blend (1: pure ladder).
        loss_model: the loss model.

    Raises:
        TypeError: If a field is not of its type.
        ValueError: If the cascade is empty, an ip stage is not the last,
            stage names repeat ignoring case, or `blend_alpha` is outside
            `[0, 1]`.

    """

    stages: tuple[StageConfig, ...]
    blend_alpha: float
    loss_model: LossModel

    def __post_init__(self) -> None:
        _check_type(tuple[StageConfig, ...], self.stages, "stages")
        _check_type(float, self.blend_alpha, "blend_alpha")
        _check_type(LossModel, self.loss_model, "loss_model")
        if not self.stages:
            raise ValueError("a cascade needs at least one stage")
        if any(s.kind == "ip" for s in self.stages[:-1]):
            raise ValueError("an ip stage must be the last stage")
        names = [s.name for s in self.stages]
        if len({n.upper() for n in names}) != len(names):
            # `t2` and `T2` would share a timing key
            raise ValueError(f"stage names repeat (ignoring case): {names}")
        if not 0.0 <= self.blend_alpha <= 1.0:
            raise ValueError(f"blend_alpha {self.blend_alpha} outside [0, 1]")

    def stage(self, name: str) -> StageConfig:
        """
        Look up a stage by name.

        Args:
            name: the stage's name.

        Returns:
            The stage called `name`.

        Raises:
            KeyError: If no stage is called `name`.

        """
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"no stage {name!r}; stages: {[s.name for s in self.stages]}")


@dataclass(frozen=True)
class ExecutionConfig:
    """
    How a decoder runs on a machine; never changes a stage's decode.

    Two such choices come from the machine instead: the full-shot `gpu_bp` chunk
    scale (`$QEC_T1_CHUNK_SCALE`) and the BP lane move (`$QEC_BP_LANE_MOVE`).

    Attributes:
        devices: which of the cascade's stages an instance builds, one of
            `DEVICES` ("all", "gpu" or "cpu"); the stages not built accept
            nothing.
        resident: whether every window kind's cascade stays on the card, one
            of `RESIDENT` ("all" or "one"); only test harnesses read it.
        stages: stage name -> its kind's execution dataclass, for every stage.

    Raises:
        ValueError: If `devices` or `resident` is not one of its values.
        TypeError: If `stages` is not a mapping of dataclasses.

    """

    devices: str
    resident: str
    stages: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.devices not in DEVICES:
            raise ValueError(f"devices must be one of {DEVICES}, got {self.devices!r}")
        if self.resident not in RESIDENT:
            raise ValueError(
                f"resident must be one of {RESIDENT}, got {self.resident!r}"
            )
        if not isinstance(self.stages, Mapping):
            raise TypeError(
                f"execution.stages: a mapping, got {type(self.stages).__name__}"
            )
        for name, ex in self.stages.items():
            if not is_dataclass(ex):
                raise TypeError(f"execution.stages.{name}: a dataclass, got {ex!r}")
            _check_type(type(ex), ex, f"execution.stages.{name}")


@dataclass(frozen=True)
class Config:
    """
    A decoder's whole configuration: what decodes, and how it runs.

    Attributes:
        decoder: what decodes; the decoder's identity (`digest`).
        execution: how it runs.

    Raises:
        ValueError: If `execution.stages` does not name the decoder's stages in
            order, or a stage's kind check refuses its knobs.
        TypeError: If a stage's execution settings are not its kind's
            `execution_type`.

    """

    decoder: DecoderConfig
    execution: ExecutionConfig

    def __post_init__(self) -> None:
        names = [s.name for s in self.decoder.stages]
        if list(self.execution.stages) != names:
            raise ValueError(
                f"execution.stages must name the decoder's stages in order {names}, "
                f"got {list(self.execution.stages)}"
            )
        for s in self.decoder.stages:
            kind = KINDS[s.kind]
            ex = self.execution.stages[s.name]
            if type(ex) is not kind.execution_type:
                raise TypeError(
                    f"execution.stages.{s.name}: a {kind.execution_type.__name__} "
                    f"(a {s.kind} stage), got {type(ex).__name__}"
                )
            if kind.check is not None:
                try:
                    kind.check(s.knobs, ex, self.decoder.blend_alpha)
                except ValueError as e:
                    raise ValueError(f"stage {s.name} ({s.kind}): {e}") from e


# Strict JSON.


def _hints(cls: Any) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _check_type(tp: Any, v: Any, where: str) -> None:
    """Refuse `v` unless it is of type `tp` (the JSON form's rules)."""
    _to_json(tp, v, where)


def _to_json(tp: Any, v: Any, where: str) -> Any:
    """`v`, of type `tp`, as JSON data; raises TypeError on another type."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp in (bool, int, float, str):
        if type(v) is not tp:
            raise TypeError(f"{where}: a {tp.__name__}, got {v!r} ({type(v).__name__})")
        return v
    if origin in (types.UnionType, typing.Union):
        (inner,) = [a for a in args if a is not type(None)]
        return None if v is None else _to_json(inner, v, where)
    if origin is tuple:
        if not isinstance(v, tuple):
            raise TypeError(f"{where}: a tuple, got {type(v).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return [_to_json(args[0], x, f"{where}[{i}]") for i, x in enumerate(v)]
        if len(v) != len(args):
            raise TypeError(f"{where}: {len(args)} items, got {len(v)}")
        return [
            _to_json(a, x, f"{where}[{i}]") for i, (a, x) in enumerate(zip(args, v))
        ]
    if tp is StageConfig:
        if not isinstance(v, StageConfig):
            raise TypeError(f"{where}: a StageConfig, got {type(v).__name__}")
        out = {f: getattr(v, f) for f in ("kind", "name", "label", "note")}
        out["knobs"] = _to_json(KINDS[v.kind].knob_type, v.knobs, f"{where}.knobs")
        return out
    if tp is ExecutionConfig:
        out = {"devices": v.devices, "resident": v.resident}
        out["stages"] = {
            n: _to_json(type(e), e, f"{where}.{n}") for n, e in v.stages.items()
        }
        return out
    if is_dataclass(tp):
        if type(v) is not tp:
            name = typing.cast(type[Any], tp).__name__
            raise TypeError(f"{where}: a {name}, got {type(v).__name__}")
        hints = _hints(tp)
        return {
            f.name: _to_json(hints[f.name], getattr(v, f.name), f"{where}.{f.name}")
            for f in fields(tp)
        }
    raise TypeError(f"{where}: no JSON form for {tp!r}")


def _fields_of(cls: Any, d: object, where: str) -> dict[str, Any]:
    """
    `d`'s values for dataclass `cls`'s fields, refusing a missing or an
    unknown key.
    """
    if not isinstance(d, Mapping):
        raise TypeError(f"{where}: an object, got {type(d).__name__}")
    names = [f.name for f in fields(cls)]
    missing, unknown = sorted(set(names) - set(d)), sorted(set(d) - set(names))
    if missing or unknown:
        raise ValueError(
            f"{where} ({cls.__name__}): "
            + "; ".join(
                m
                for m in (
                    missing and f"missing {missing}",
                    unknown and f"unknown {unknown}",
                )
                if m
            )
        )
    return {n: d[n] for n in names}


def _from_json(tp: Any, v: Any, where: str) -> Any:
    """
    JSON data `v` as type `tp`; raises on anything `_to_json` would not
    have written.
    """
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp in (bool, int, float, str):
        if type(v) is not tp:
            raise TypeError(f"{where}: a {tp.__name__}, got {v!r} ({type(v).__name__})")
        return v
    if origin in (types.UnionType, typing.Union):
        (inner,) = [a for a in args if a is not type(None)]
        return None if v is None else _from_json(inner, v, where)
    if origin is tuple:
        if not isinstance(v, list):
            raise TypeError(f"{where}: a list, got {type(v).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(
                _from_json(args[0], x, f"{where}[{i}]") for i, x in enumerate(v)
            )
        if len(v) != len(args):
            raise TypeError(f"{where}: {len(args)} items, got {len(v)}")
        return tuple(
            _from_json(a, x, f"{where}[{i}]") for i, (a, x) in enumerate(zip(args, v))
        )
    if tp is StageConfig:
        d = _fields_of(StageConfig, v, where)
        kind = KINDS.get(d["kind"])
        if kind is None:
            raise ValueError(
                f"{where}.kind must be one of {sorted(KINDS)}, got {d['kind']!r}"
            )
        return StageConfig(
            kind=d["kind"],
            name=_from_json(str, d["name"], f"{where}.name"),
            label=_from_json(str, d["label"], f"{where}.label"),
            note=_from_json(str, d["note"], f"{where}.note"),
            knobs=_from_json(kind.knob_type, d["knobs"], f"{where}.knobs"),
        )
    if is_dataclass(tp):
        d = _fields_of(tp, v, where)
        hints = _hints(tp)
        cls = typing.cast(type[Any], tp)
        return cls(**{n: _from_json(hints[n], x, f"{where}.{n}") for n, x in d.items()})
    raise TypeError(f"{where}: no JSON form for {tp!r}")


def to_json(cfg: Config | DecoderConfig | StageConfig | ExecutionConfig) -> Any:
    """
    Write a config, or one of its blocks, as JSON data.

    Args:
        cfg: a `Config`, `DecoderConfig`, `StageConfig` or `ExecutionConfig`.

    Returns:
        Its JSON data (a dict).

    Raises:
        TypeError: If a value is not of its field's type.

    """
    if isinstance(cfg, Config):
        return {
            "decoder": _to_json(DecoderConfig, cfg.decoder, "decoder"),
            "execution": _to_json(ExecutionConfig, cfg.execution, "execution"),
        }
    return _to_json(type(cfg), cfg, type(cfg).__name__)


def from_json(data: object) -> Config:
    """
    Read a `Config` from its JSON data, strictly: no coercion (a JSON `1` is not
    a float).

    Args:
        data: the JSON data, as `to_json` writes it.

    Returns:
        The config.

    Raises:
        TypeError: If a value is not of its field's type.
        ValueError: If a field is missing or unknown, or a value is refused by
            the config's own checks.

    """
    d = _fields_of(Config, data, "config")
    decoder = _from_json(DecoderConfig, d["decoder"], "decoder")
    ex = _fields_of(ExecutionConfig, d["execution"], "execution")
    st = ex["stages"]
    if not isinstance(st, Mapping):
        raise TypeError(f"execution.stages: an object, got {type(st).__name__}")
    names = [s.name for s in decoder.stages]
    # JSON key order is not data: the decoder's list orders the stages
    if sorted(st) != sorted(names):
        raise ValueError(
            f"execution.stages must name the decoder's stages {names}, got {list(st)}"
        )
    execution = ExecutionConfig(
        devices=_from_json(str, ex["devices"], "execution.devices"),
        resident=_from_json(str, ex["resident"], "execution.resident"),
        stages={
            s.name: _from_json(
                KINDS[s.kind].execution_type, st[s.name], f"execution.stages.{s.name}"
            )
            for s in decoder.stages
        },
    )
    return Config(decoder=decoder, execution=execution)


def _layout(v: Any, indent: int = 0) -> str:
    """
    JSON text of `v`: objects one key a line, a list of scalars on one
    line, a list of lists one inner list a line.
    """
    pad, inner = " " * indent, " " * (indent + 2)
    if isinstance(v, dict):
        if not v:
            return "{}"
        rows = [
            f"{inner}{json.dumps(k)}: {_layout(x, indent + 2)}" for k, x in v.items()
        ]
        return "{\n" + ",\n".join(rows) + f"\n{pad}}}"
    if isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v):
        rows = [f"{inner}{_layout(x, indent + 2)}" for x in v]
        return "[\n" + ",\n".join(rows) + f"\n{pad}]"
    return json.dumps(v)


def dumps(cfg: Config) -> str:
    """
    Write a config's canonical JSON text, the form the shipped configs are
    written in.

    Args:
        cfg: the config.

    Returns:
        The JSON text, ending with a newline.

    """
    return _layout(to_json(cfg)) + "\n"


def loads(text: str) -> Config:
    """
    Read a `Config` from JSON text, strictly.

    Args:
        text: the JSON text.

    Returns:
        The config.

    Raises:
        TypeError: If a value is not of its field's type.
        ValueError: If a field is missing or unknown, or a value is refused.

    """
    return from_json(json.loads(text))


def load(path: str | os.PathLike[str]) -> Config:
    """
    Read the `Config` in a JSON file, strictly.

    Args:
        path: the JSON file.

    Returns:
        The config.

    Raises:
        TypeError: If a value is not of its field's type.
        ValueError: If a field is missing or unknown, or a value is refused.

    """
    return loads(Path(path).read_text(encoding="utf-8"))


def digest(cfg: Config | DecoderConfig | StageConfig | ExecutionConfig) -> str:
    """
    Hash a config, or one of its blocks: `digest(config.decoder)` is the
    decoder's identity.

    Args:
        cfg: a `Config`, `DecoderConfig`, `StageConfig` or `ExecutionConfig`.

    Returns:
        The sha256 (hex) of its JSON data, keys sorted.

    """
    text = json.dumps(to_json(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def with_execution(
    cfg: Config, *, devices: str | None = None, cpu_threads: int | None = None
) -> Config:
    """
    Change a config's execution; the decoder block stays the same.

    Args:
        cfg: the config.
        devices: the new `ExecutionConfig.devices`; None: unchanged.
        cpu_threads: every CPU stage's new `threads`; None: unchanged.

    Returns:
        `cfg` with its execution changed; `cfg` itself when nothing changes.

    """
    from alg_decoder.stages.cpu import CpuExecution

    ex = cfg.execution
    if devices is not None:
        ex = replace(ex, devices=devices)
    if cpu_threads is not None:
        ex = replace(
            ex,
            stages={
                n: replace(e, threads=int(cpu_threads))
                if isinstance(e, CpuExecution)
                else e
                for n, e in ex.stages.items()
            },
        )
    return cfg if ex is cfg.execution else replace(cfg, execution=ex)


def cut(cfg: Config, stage_names: Sequence[str]) -> Config:
    """
    Keep a subset of a config's stages, in cascade order; everything else
    stays the same.

    Args:
        cfg: the config.
        stage_names: the stages kept, each once.

    Returns:
        The cut config.

    Raises:
        ValueError: If `stage_names` is empty, repeats a stage or names one
            the config does not have.

    """
    wanted = list(stage_names)
    have = {s.name for s in cfg.decoder.stages}
    unknown = sorted(set(wanted) - have)
    if not wanted or unknown or len(set(wanted)) != len(wanted):
        raise ValueError(
            f"cut keeps one or more of the config's stages {sorted(have)}, each "
            f"once; got {wanted}"
        )
    stages = tuple(s for s in cfg.decoder.stages if s.name in wanted)
    return replace(
        cfg,
        decoder=replace(cfg.decoder, stages=stages),
        execution=replace(
            cfg.execution, stages={s.name: cfg.execution.stages[s.name] for s in stages}
        ),
    )


def names() -> list[str]:
    """Return the shipped configs' names, sorted."""
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json"))


def named(name: str) -> Config:
    """
    Read a shipped config.

    Args:
        name: the config's name (`configs/<name>.json`); "tuned": `TUNED`.

    Returns:
        The config.

    Raises:
        ValueError: If no shipped config is called `name`.

    """
    path = CONFIG_DIR / f"{TUNED if name == 'tuned' else name}.json"
    if not path.is_file():
        raise ValueError(f"no shipped config {name!r}; shipped: {names()}")
    return load(path)


__all__ = [
    "CONFIG_DIR",
    "TUNED",
    "Config",
    "DecoderConfig",
    "ExecutionConfig",
    "StageConfig",
    "cut",
    "digest",
    "dumps",
    "from_json",
    "load",
    "loads",
    "named",
    "names",
    "to_json",
    "with_execution",
]
