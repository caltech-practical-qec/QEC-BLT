"""
Stand-ins for the decoder packages' classes, and fake `_target_` builders, for the
`deploy` tests.

`install` patches the alg and ML config loaders and decoder classes that
`deploy.build` imports, so the builders run with no device. `window_entries` and
`shot_entries` are `_target_` functions that build `decoder_eval` fake decoders;
the end-to-end tests name them in YAML, and the rank subprocesses import this
module from `PYTHONPATH`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decoder_eval"))

from eval_fakes import FakeFullShotDecoder, FakeWindowDecoder  # noqa: E402
from qec_atom.data.window_data import WindowKind  # noqa: E402

from decoder_eval.cascade import ALL_KINDS, Entry  # noqa: E402
from deploy.build import Frame  # noqa: E402

#: stage names of the alg configs the shipped cascades name, in config order
ALG_STAGES = {
    "loss_staircase_passes_2026_11": (
        "T56a R20S2L R20A2L T56b T20b R28C2l R16C2l T224o0n LT28C2 LATC2N40 LT28C1 "
        "LATN40L8 R20A1L R28C1l R16C1l R20S1L LT28Cq LATCq R20Aq R28Cq R16Cq R20Sq "
        "LT28Cr LATCr"
    ).split(),
    "loss_budget_stack_24_layers_2026_11": (
        "S6n_c216 M_RS_c50 S12_c315 F_RQ_c255 A2of9_RL_c440 A2of9_RL_c1000 "
        "A2of9_RL_c2040 A2of9_RL_c4040 A1of9_RL_c4040"
    ).split(),
    "loss_fallback_cpu_ip_2026_11": ["BP_P0", "ip"],
    "loss_relay_vote_1ms_2026_11": (
        "LP2of9_c20 LP2of9_c40 LP2of9_c80 LR2of9_c240 LR2of9_c480 R1of9_c480"
    ).split(),
    "loss_relay_vote_2ms_2026_11": (
        "LP2of9_c20 LP2of9_c40 LP2of9_c80 LR2of9_c240 LR2of9_c480 LR2of9_c960 "
        "R1of9_c960"
    ).split(),
    "loss_relay_vote_4ms_2026_11": (
        "LP2of9_c20 LP2of9_c40 LP2of9_c80 LR2of9_c240 LR2of9_c480 LR2of9_c960 "
        "LR2of9_c1920 R1of9_c1920"
    ).split(),
    "loss_relay_vote_8ms_2026_11": (
        "LP2of9_c20 LP2of9_c40 LP2of9_c80 LR2of9_c240 LR2of9_c480 LR2of9_c960 "
        "LR2of9_c1920 LR2of9_c3860 R1of9_c3860"
    ).split(),
}


@dataclasses.dataclass(frozen=True)
class FakeStage:
    name: str


@dataclasses.dataclass(frozen=True)
class FakeDecoderBlock:
    stages: tuple[FakeStage, ...]


@dataclasses.dataclass(frozen=True)
class FakeAlgConfig:
    """Shaped like `alg_decoder.config.Config` where `deploy.build` reads it."""

    source: str
    decoder: FakeDecoderBlock


def fake_named(name: str) -> FakeAlgConfig:
    stages = tuple(FakeStage(s) for s in ALG_STAGES[name])
    return FakeAlgConfig(name, FakeDecoderBlock(stages))


def fake_cut(cfg: FakeAlgConfig, names: list[str]) -> FakeAlgConfig:
    have = [s.name for s in cfg.decoder.stages]
    missing = [n for n in names if n not in have]
    if missing:
        raise ValueError(f"no stages {missing}")
    stages = tuple(s for s in cfg.decoder.stages if s.name in names)
    return FakeAlgConfig(cfg.source, FakeDecoderBlock(stages))


def fake_digest(cfg: object) -> str:
    return f"digest:{cfg}"


@dataclasses.dataclass(frozen=True)
class FakeAlgWindowConfig:
    cascade: FakeAlgConfig
    commit_units: int
    buffer_units: int
    kinds: tuple[WindowKind, ...]


class FakeDecoder:
    """Records its config and context; never decodes."""

    def __init__(self, config: object, context: object) -> None:
        self.config, self.context = config, context

    def predict(self, inputs: object) -> object:
        raise AssertionError("a build test must not decode")

    def load(self) -> None:
        raise AssertionError("a build test must not load")

    def unload(self) -> None:
        pass


@dataclasses.dataclass(frozen=True)
class FakeRuntime:
    device: str
    autocast_bf16: bool
    compile_mode: str | None


@dataclasses.dataclass(frozen=True)
class FakeMLWindowConfig:
    """The fields of `ml_decoder.config.WindowConfig` that `deploy.build` sets."""

    checkpoint: str
    code_path: str
    readout_gauge_fixing: str | None
    commit_units: int
    buffer_units: int
    runtime: FakeRuntime
    accept_margin: float | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> FakeMLWindowConfig:
        raw = json.loads(Path(path).read_text())
        return cls(
            checkpoint=raw["checkpoint"],
            code_path=raw["code_path"],
            readout_gauge_fixing=raw["readout_gauge_fixing"],
            commit_units=raw["commit_units"],
            buffer_units=raw["buffer_units"],
            runtime=FakeRuntime(**raw["runtime"]),
        )


class FakeMLJointWindowConfig(FakeMLWindowConfig):
    """Stands for `ml_decoder.config.JointWindowConfig`: the same fields here."""


@dataclasses.dataclass(frozen=True)
class FakeMLFullShotConfig:
    checkpoint: str
    code_path: str
    readout_gauge_fixing: str | None
    runtime: FakeRuntime
    accept_margin: float | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> FakeMLFullShotConfig:
        raw = json.loads(Path(path).read_text())
        return cls(
            checkpoint=raw["checkpoint"],
            code_path=raw["code_path"],
            readout_gauge_fixing=raw["readout_gauge_fixing"],
            runtime=FakeRuntime(**raw["runtime"]),
        )


def _module(name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch every decoder-package name `deploy.build` imports with a fake."""
    import alg_decoder
    import alg_decoder.config
    import ml_decoder
    import ml_decoder.config

    monkeypatch.setattr(alg_decoder.config, "named", fake_named)
    monkeypatch.setattr(alg_decoder.config, "cut", fake_cut, raising=False)
    monkeypatch.setattr(alg_decoder.config, "digest", fake_digest)
    modules = {
        "alg_decoder.window": _module(
            "alg_decoder.window",
            WindowConfig=FakeAlgWindowConfig,
            AlgWindowDecoder=type("AlgWindowDecoder", (FakeDecoder,), {}),
        ),
        "alg_decoder.full_shot": _module(
            "alg_decoder.full_shot",
            AlgFullShotDecoder=type("AlgFullShotDecoder", (FakeDecoder,), {}),
        ),
        "ml_decoder.window": _module(
            "ml_decoder.window",
            MLWindowDecoder=type("MLWindowDecoder", (FakeDecoder,), {}),
        ),
        "ml_decoder.full_shot": _module(
            "ml_decoder.full_shot",
            MLFullShotDecoder=type("MLFullShotDecoder", (FakeDecoder,), {}),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        package = alg_decoder if name.startswith("alg") else ml_decoder
        monkeypatch.setattr(package, name.split(".")[1], module, raising=False)
    monkeypatch.setattr(ml_decoder.config, "WindowConfig", FakeMLWindowConfig)
    monkeypatch.setattr(ml_decoder.config, "JointWindowConfig", FakeMLJointWindowConfig)
    monkeypatch.setattr(ml_decoder.config, "FullShotConfig", FakeMLFullShotConfig)


def _imprint_width(frame: Frame) -> int:
    structure = frame.context.structure  # type: ignore[union-attr]
    return int(structure.imprint_span * structure.body.num_detectors)


def window_entries(
    name: str,
    seed: int,
    rate: float,
    batch_size: int,
    frame: Frame,
    kinds: list[str] | None = None,
) -> list[Entry]:
    """A `_target_`: one entry of a hash-deciding fake window decoder."""
    chosen = ALL_KINDS if kinds is None else frozenset(WindowKind(k) for k in kinds)
    decoder = FakeWindowDecoder(
        seed, rate, _imprint_width(frame), chosen, n_obs=frame.context.code.k
    )
    return [Entry(name, decoder, batch_size, chosen)]


def shot_entries(
    name: str, seed: int, rate: float, batch_size: int, frame: Frame
) -> list[Entry]:
    """A `_target_`: one entry of a hash-deciding fake full-shot decoder."""
    decoder = FakeFullShotDecoder(seed, rate, n_obs=frame.context.code.k)
    return [Entry(name, decoder, batch_size)]
