"""
`deploy.build`: contexts, the entry builders, `cascade` and the device budget, with
the decoder packages' classes replaced by fakes (`deploy_fakes.install`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from deploy_conf import ROOT, composed, eval_datasets
from deploy_fakes import (
    ALG_STAGES,
    FakeAlgWindowConfig,
    FakeMLFullShotConfig,
    FakeMLJointWindowConfig,
    FakeMLWindowConfig,
    install,
)
from omegaconf import OmegaConf
from qec_atom.codes import CSSCode
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import (
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    WindowContext,
    build_full_shot_context,
)

from deploy import build

PASSES = "loss_staircase_passes_2026_11"
ML_LOSSY_Z = "window_lp_gross144_final_v1_lossy_memZ_large"
ML_FULL_Z = "attn_lp_gross144_final_v1_lossy_memZ_large"
ML_JOINT_Z = "joint_window_lp_gross144_ablation_v1_lossy_memZ_large"
ML_NO_OSD_Z = "window_lp_gross144_final_v1_lossy_no_osd_memZ_large"
BOUNDARY = frozenset({WindowKind.PROLOGUE, WindowKind.EPILOGUE})


@pytest.fixture(scope="module")
def window_context() -> WindowContext:
    return eval_datasets.window_context(eval_datasets.LOSSY)


@pytest.fixture(scope="module")
def shot_context() -> FullShotContext:
    return eval_datasets.full_shot_context(eval_datasets.LOSSY)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)


def _frame(
    context: object, later: frozenset[str] = frozenset(), units: int = 3
) -> build.Frame:
    return build.Frame(context, units, units, later)  # type: ignore[arg-type]


def test_a_code_name_resolves_into_the_submodule_and_a_path_stays_a_path(
    tmp_path: Path,
) -> None:
    # Arrange
    path = tmp_path / "mine.npz"
    # Act
    named, given = build.code_file("gross_144_12_12"), build.code_file(str(path))
    # Assert
    assert named == ROOT / "QEC-Atom" / "data" / "codes" / "gross_144_12_12.npz"
    assert named.is_file()
    assert given == path


@pytest.mark.parametrize(
    "shape, kind", [("stream", WindowContext), ("full_shot", FullShotContext)]
)
def test_context_builds_the_shape_the_data_names(
    tmp_path: Path, shape: str, kind: type
) -> None:
    # Arrange
    from qec_atom.codes import steane

    code = steane().save(tmp_path / "steane.npz")
    params = {
        "memory_basis": "Z",
        "num_rounds": 21,
        "circuit_type": "knill",
        "tele_period": 3,
    }
    noise = {"p_reset": 1e-3, "p_meas": 1e-3, "p_dep_two": 1e-3}
    data = OmegaConf.create(
        {"code": str(code), "shape": shape, "params": params, "noise": noise}
    )
    # Act
    context = build.context(data)
    # Assert
    assert isinstance(context, kind)
    assert context.params.num_rounds == 21


#: every noise field nonzero and each its own, so a field dropped or replaced on
#: its way to the circuit shows
EVERY_NOISE = {
    "p_reset": 1.1e-3,
    "p_meas": 1.2e-3,
    "p_data_meas": 1.3e-3,
    "p_dep_single": 1.4e-3,
    "p_dep_two": 1.5e-3,
    "p_dep_idle": 1.6e-4,
    "p_loss_idle": 1.7e-4,
    "p_loss_single": 1.8e-3,
    "p_loss_two": 1.9e-3,
    "loss_two_corr": 0.4,
}
KNILL = {
    "memory_basis": "Z",
    "num_rounds": 21,
    "circuit_type": "knill",
    "tele_period": 3,
}
#: another value of each field of a data config's `noise` and `params`
CHANGED = [
    *(("noise", name, 2 * value) for name, value in EVERY_NOISE.items()),
    ("params", "memory_basis", "X"),
    ("params", "num_rounds", 24),
    ("params", "circuit_type", "onebit"),
    ("params", "tele_period", 7),
    ("params", "native_basis", "X"),
]


def _built(context: FullShotContext | WindowContext) -> tuple[object, list[str]]:
    """
    A context's params and the circuits it holds: the full shot's, or a stream's
    tiling.
    """
    if isinstance(context, FullShotContext):
        circuits = [str(context.circuit)]
    else:
        tiling = context.structure.tiling
        circuits = [
            str(getattr(tiling, n).circuit) for n in ("prologue", "body", "epilogue")
        ]
    return dataclasses.asdict(context.params), circuits


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
@pytest.mark.parametrize(("group", "field", "value"), CHANGED)
def test_each_field_of_a_data_config_reaches_the_context_it_builds(
    tmp_path: Path, shape: str, group: str, field: str, value: object
) -> None:
    # Arrange: the Steane code; every noise field set
    from qec_atom.codes import steane

    code = str(steane().save(tmp_path / "steane.npz"))
    data = {"code": code, "shape": shape, "params": KNILL, "noise": EVERY_NOISE}
    other = {**data, group: {**data[group], field: value}}
    # Act
    base = _built(build.context(OmegaConf.create(data)))
    changed = _built(build.context(OmegaConf.create(other)))
    # Assert
    assert changed != base


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_a_production_data_config_builds_qec_atom_s_context_of_its_values(
    basis: str,
) -> None:
    # Arrange: the YAML file read as written, not composed
    name = f"gross144_prod_onebit4_r12_dep5e-4_lossy_{basis}"
    raw = yaml.safe_load(
        (ROOT / "deploy" / "conf" / "data" / f"{name}.yaml").read_text()
    )
    code = CSSCode.load(ROOT / "QEC-Atom" / "data" / "codes" / f"{raw['code']}.npz")
    direct = build_full_shot_context(
        code, MemoryCircuitParams(**raw["params"]), AtomicNoiseParams(**raw["noise"])
    )
    # Act
    context = build.context(composed([f"data={name}"]).data)
    # Assert
    assert isinstance(context, FullShotContext)
    assert context.params == direct.params and context.params.memory_basis == basis
    assert raw["noise"]["p_data_meas"] > 0
    assert str(context.circuit) == str(direct.circuit)


def test_context_refuses_an_unknown_shape(tmp_path: Path) -> None:
    data = OmegaConf.create(
        {"code": "gross_144_12_12", "shape": "sideways", "params": {}, "noise": {}}
    )
    with pytest.raises(ValueError, match="sideways"):
        build.context(data)


@pytest.mark.usefixtures("fakes")
def test_alg_stages_makes_one_entry_per_stage_and_kind(
    window_context: WindowContext,
) -> None:
    # Act
    entries = build.alg_stages(
        PASSES,
        ["T56a", "R20S2L"],
        256,
        ["prologue", "body"],
        frame=_frame(window_context),
    )
    # Assert
    assert [e.name for e in entries] == [
        "T56a@prologue",
        "T56a@body",
        "R20S2L@prologue",
        "R20S2L@body",
    ]
    assert {e.batch_size for e in entries} == {256}
    first = entries[0]
    assert first.kinds == frozenset({WindowKind.PROLOGUE})
    config = first.decoder.config  # type: ignore[union-attr]
    assert isinstance(config, FakeAlgWindowConfig)
    assert [s.name for s in config.cascade.decoder.stages] == ["T56a"]
    assert (config.commit_units, config.buffer_units, config.kinds) == (
        3,
        3,
        (WindowKind.PROLOGUE,),
    )
    assert first.decoder.context is window_context  # type: ignore[union-attr]
    assert len({id(e.decoder) for e in entries}) == len(entries)


@pytest.mark.usefixtures("fakes")
def test_alg_stages_all_takes_the_named_order_and_shrinks_late_batches(
    window_context: WindowContext,
) -> None:
    # Act
    entries = build.alg_stages(
        PASSES, "all", 256, ["body"], frame=_frame(window_context)
    )
    # Assert
    names = ALG_STAGES[PASSES]
    assert [e.name for e in entries] == [f"{s}@body" for s in names]
    assert [e.batch_size for e in entries] == [256] * 10 + [32] * 14


@pytest.mark.usefixtures("fakes")
def test_the_late_rule_follows_the_position_in_the_named_config(
    window_context: WindowContext,
) -> None:
    # Act
    entries = build.alg_stages(
        PASSES,
        ["T56a", "LT28C1"],
        128,
        ["body"],
        late_batch_size=16,
        late_from=10,
        frame=_frame(window_context),
    )
    # Assert
    assert [e.batch_size for e in entries] == [128, 16]


@pytest.mark.usefixtures("fakes")
def test_alg_stages_refuses_an_unknown_stage(window_context: WindowContext) -> None:
    with pytest.raises(ValueError, match="nope"):
        build.alg_stages(PASSES, ["nope"], 8, ["body"], frame=_frame(window_context))


@pytest.mark.usefixtures("fakes")
def test_alg_block_is_one_entry_running_its_stages_as_one_cascade(
    window_context: WindowContext,
) -> None:
    # Act
    (entry,) = build.alg_block(
        "loss_fallback_cpu_ip_2026_11",
        "all",
        16,
        ["prologue", "epilogue"],
        "fallback",
        frame=_frame(window_context),
    )
    # Assert
    assert (entry.name, entry.batch_size, entry.kinds) == ("fallback", 16, BOUNDARY)
    config = entry.decoder.config  # type: ignore[union-attr]
    assert [s.name for s in config.cascade.decoder.stages] == ["BP_P0", "ip"]
    assert set(config.kinds) == BOUNDARY


@pytest.mark.usefixtures("fakes")
def test_the_alg_builders_make_full_shot_decoders_on_a_full_shot_context(
    shot_context: FullShotContext,
) -> None:
    # Act
    stages = build.alg_stages(
        PASSES, ["T56a", "R20S2L"], 64, ["body"], frame=_frame(shot_context)
    )
    (block,) = build.alg_block(
        PASSES, ["T56b"], 8, ["body"], "rest", frame=_frame(shot_context)
    )
    # Assert
    assert [e.name for e in stages] == ["T56a", "R20S2L"]
    assert type(stages[0].decoder).__name__ == "AlgFullShotDecoder"
    assert [s.name for s in stages[1].decoder.config.decoder.stages] == ["R20S2L"]  # type: ignore[union-attr]
    assert block.name == "rest"


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    "later, margin, want",
    [
        (frozenset({"body"}), "auto", 0.05),
        (frozenset({"prologue"}), "auto", None),
        (frozenset(), "auto", None),
        (frozenset({"body"}), None, None),
        (frozenset(), 0.2, 0.2),
    ],
)
def test_ml_stage_defaults_its_margin_by_position_and_an_explicit_one_wins(
    window_context: WindowContext,
    later: frozenset[str],
    margin: float | None | str,
    want: float | None,
) -> None:
    # Act
    (entry,) = build.ml_stage(
        ML_LOSSY_Z, 256, accept_margin=margin, frame=_frame(window_context, later)
    )
    # Assert
    config = entry.decoder.config  # type: ignore[union-attr]
    assert isinstance(config, FakeMLWindowConfig)
    assert config.accept_margin == want
    assert (entry.name, entry.batch_size, entry.kinds) == (
        "ml",
        256,
        frozenset({WindowKind.BODY}),
    )


@pytest.mark.usefixtures("fakes")
def test_ml_stage_overrides_the_runtime_and_roots_the_paths(
    window_context: WindowContext,
) -> None:
    # Act
    (entry,) = build.ml_stage(
        ML_LOSSY_Z,
        8,
        name="ml_final",
        runtime={"compile_mode": "cuda-graph"},
        frame=_frame(window_context),
    )
    # Assert
    config = entry.decoder.config  # type: ignore[union-attr]
    assert config.runtime.compile_mode == "cuda-graph"
    assert config.runtime.autocast_bf16 is True
    assert (
        Path(config.checkpoint)
        == ROOT
        / "checkpoints"
        / "epoch100-ema"
        / "gross144-final-v1-window-lossy-memZ-large.pt"
    )
    assert Path(config.readout_gauge_fixing).is_absolute()
    assert entry.name == "ml_final"


def test_ml_path_fields_are_the_paths_the_ml_configs_hold() -> None:
    # Arrange: the fields of the shipped ML configs whose values are paths
    from ml_decoder import config as ml_config

    holding_a_path = {
        key
        for path in build.ML_CONFIG_DIR.glob("*.json")
        for key, value in json.loads(path.read_text()).items()
        if isinstance(value, str) and "/" in value
    }
    classes = [
        cls
        for name, cls in vars(ml_config).items()
        if name.endswith("Config") and dataclasses.is_dataclass(cls)
    ]
    fields = {f.name for cls in classes for f in dataclasses.fields(cls)}
    # Assert: ml_stage roots each of them, and each is a field of a config class
    assert holding_a_path == set(build.ML_PATH_FIELDS)
    assert set(build.ML_PATH_FIELDS) <= fields


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("config", "loader"),
    [
        (ML_LOSSY_Z, FakeMLWindowConfig),
        (ML_NO_OSD_Z, FakeMLWindowConfig),
        (ML_JOINT_Z, FakeMLJointWindowConfig),
    ],
)
def test_ml_stage_loads_a_window_config_by_its_model_keys(
    window_context: WindowContext, config: str, loader: type
) -> None:
    # Act
    (entry,) = build.ml_stage(config, 256, frame=_frame(window_context))
    # Assert: a joint config (`joint_model`) is the joint window decoder's
    assert type(entry.decoder.config) is loader  # type: ignore[union-attr]
    assert type(entry.decoder).__name__ == "MLWindowDecoder"


@pytest.mark.usefixtures("fakes")
def test_ml_stage_refuses_a_window_of_other_units(
    window_context: WindowContext,
) -> None:
    with pytest.raises(ValueError, match="commit and buffer units"):
        build.ml_stage(ML_LOSSY_Z, 8, frame=_frame(window_context, units=12))


@pytest.mark.usefixtures("fakes")
def test_ml_stage_on_a_full_shot_context_builds_the_full_shot_decoder(
    shot_context: FullShotContext,
) -> None:
    # Act
    (entry,) = build.ml_stage(
        ML_FULL_Z, 512, frame=_frame(shot_context, frozenset({"full_shot"}))
    )
    # Assert
    assert type(entry.decoder).__name__ == "MLFullShotDecoder"
    config = entry.decoder.config  # type: ignore[union-attr]
    assert isinstance(config, FakeMLFullShotConfig)
    assert config.accept_margin == 0.05


def _by_kind(entries: list[object]) -> dict[WindowKind, list[str]]:
    return {
        kind: [e.name for e in entries if kind in e.kinds]  # type: ignore[attr-defined]
        for kind in WindowKind
    }


RELAY = {ms: f"loss_relay_vote_{ms}ms_2026_11" for ms in (1, 2, 4, 8)}


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("ms", [1, 2, 4, 8])
def test_an_ml5_relay_cascade_screens_at_5_then_runs_its_config_whole_then_ml(
    window_context: WindowContext, ms: int
) -> None:
    # Arrange
    cascade = f"ml5_relay{ms}ms_ml_window_lossy"
    cfg = composed(
        [f"cascade={cascade}", "data=gross144_prod_onebit4_r1000_dep2e-3_lossy_X"]
    )
    # Act
    entries = build.cascade(cfg, window_context)
    # Assert
    lists = _by_kind(entries)
    body = [f"{s}@body" for s in ALG_STAGES[RELAY[ms]]]
    assert lists[WindowKind.BODY] == ["ml_first", *body, "ml_final"]
    # the boundary windows get the 8 ms relay whatever the BODY relay's stop
    for kind in BOUNDARY:
        assert lists[kind] == [f"{s}@{kind}" for s in ALG_STAGES[RELAY[8]]] + [
            "fallback"
        ]
    by_name = {e.name: e for e in entries}
    first = by_name["ml_first"].decoder.config  # type: ignore[union-attr]
    final = by_name["ml_final"].decoder.config  # type: ignore[union-attr]
    assert (first.accept_margin, final.accept_margin) == (5.0, None)
    assert [by_name[name].batch_size for name in body] == [256] * 5 + [32] * (
        len(body) - 5
    )


@pytest.mark.usefixtures("fakes")
def test_ml_only_window_lossy_runs_ml_alone_on_the_body_and_bp_on_the_boundaries(
    window_context: WindowContext,
) -> None:
    # Arrange
    cfg = composed(
        ["cascade=ml_only_window_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    # Act
    entries = build.cascade(cfg, window_context)
    # Assert
    lists = _by_kind(entries)
    assert lists[WindowKind.BODY] == ["ml"]
    for kind in BOUNDARY:
        assert lists[kind] == [f"{s}@{kind}" for s in ALG_STAGES[RELAY[8]]] + [
            "fallback"
        ]
    by_name = {e.name: e for e in entries}
    # the boundary relay runs at 32 from its stage index 5 on, as on a body
    assert by_name["LR2of9_c480@prologue"].batch_size == 256
    assert by_name["LR2of9_c960@epilogue"].batch_size == 32
    assert by_name["ml"].decoder.config.accept_margin is None  # type: ignore[union-attr]
    fallback = by_name["fallback"].decoder.config  # type: ignore[union-attr]
    assert [s.name for s in fallback.cascade.decoder.stages][-1] == "ip"


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("cascade", "names", "margins"),
    [
        ("ml_only_full_shot_lossy", ["ml_first", "ml_final"], [5.0, None]),
        (
            "ml5_relay1ms_ml_full_shot_lossy",
            ["ml_first", *ALG_STAGES["loss_relay_vote_1ms_2026_11"], "ml_final"],
            [5.0, None],
        ),
        (
            "ml5_relay2ms_ml_full_shot_lossy",
            ["ml_first", *ALG_STAGES["loss_relay_vote_2ms_2026_11"], "ml_final"],
            [5.0, None],
        ),
        (
            "ml5_relay4ms_ml_full_shot_lossy",
            ["ml_first", *ALG_STAGES["loss_relay_vote_4ms_2026_11"], "ml_final"],
            [5.0, None],
        ),
        (
            "ml5_relay8ms_ml_full_shot_lossy",
            ["ml_first", *ALG_STAGES["loss_relay_vote_8ms_2026_11"], "ml_final"],
            [5.0, None],
        ),
        (
            "bp_relay1ms_ml_full_shot_lossy",
            [*ALG_STAGES["loss_relay_vote_1ms_2026_11"], "ml"],
            [None],
        ),
        (
            "bp_relay8ms_ml_full_shot_lossy",
            [*ALG_STAGES["loss_relay_vote_8ms_2026_11"], "ml"],
            [None],
        ),
    ],
)
def test_each_full_shot_cascade_builds_its_stages_ml_margins_and_batch_sizes(
    shot_context: FullShotContext,
    cascade: str,
    names: list[str],
    margins: list[float | None],
) -> None:
    # Arrange
    cfg = composed(
        [f"cascade={cascade}", "data=gross144_prod_onebit4_r12_dep1e-3_lossy_X"]
    )
    # Act
    entries = build.cascade(cfg, shot_context)
    # Assert: the 1 ms read and later at 32, ML at 512 on the X checkpoint
    assert [e.name for e in entries] == names
    ml = [e for e in entries if e.name.startswith("ml")]
    assert [e.decoder.config.accept_margin for e in ml] == margins  # type: ignore[union-attr]
    assert all("lossy-memX" in e.decoder.config.checkpoint for e in ml)  # type: ignore[union-attr]
    assert {e.batch_size for e in ml} == {512}
    stages = [e for e in entries if not e.name.startswith("ml")]
    # the stages past the 1 ms read: from position 5 in the relay cascades
    # (reads at 20, 40, 80, 240 and 480 first)
    late = 5
    assert [e.batch_size for e in stages] == [256] * min(len(stages), late) + [32] * (
        len(stages) - late
    )


@pytest.mark.usefixtures("fakes")
def test_cascade_refuses_data_of_another_shape(window_context: WindowContext) -> None:
    cfg = composed(
        ["cascade=ml_only_full_shot_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    with pytest.raises(ValueError, match="shape"):
        build.cascade(cfg, window_context)


@pytest.mark.usefixtures("fakes")
def test_cascade_checks_the_entries(window_context: WindowContext) -> None:
    # Arrange: a cascade with nothing on the body
    cfg = composed(
        ["cascade=ml5_relay1ms_ml_window_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    cfg.cascade.entries = cfg.cascade.entries[:1]
    # Act / Assert
    with pytest.raises(ValueError, match="no entry decodes"):
        build.cascade(cfg, window_context)


def test_device_budget_off_is_none() -> None:
    cfg = OmegaConf.create(
        {"device": {"budget": False, "budget_gb": None, "budget_fraction": 0.85}}
    )
    assert build.device_budget(cfg) is None


class _FakeCuda:
    def __init__(self, reserved: int, total: int) -> None:
        self.reserved, self.total = reserved, total

    def is_available(self) -> bool:
        return True

    def mem_get_info(self) -> tuple[int, int]:
        return 0, self.total

    def memory_reserved(self) -> int:
        return self.reserved


class _FakePool:
    def __init__(self, held: int) -> None:
        self.held = held

    def total_bytes(self) -> int:
        return self.held


@pytest.mark.parametrize(
    "budget_gb, fraction, limit", [(None, 0.5, 50 * 2**30), (12, 0.85, 12 * 2**30)]
)
def test_device_budget_counts_this_process_and_takes_the_limit_from_the_config(
    monkeypatch: pytest.MonkeyPatch,
    budget_gb: float | None,
    fraction: float,
    limit: int,
) -> None:
    # Arrange
    import torch

    cupy = pytest.importorskip("cupy")
    cuda = _FakeCuda(reserved=20 * 2**30, total=100 * 2**30)
    pool = _FakePool(held=10 * 2**30)
    monkeypatch.setattr(torch, "cuda", cuda)
    monkeypatch.setattr(cupy, "get_default_memory_pool", lambda: pool)
    cfg = OmegaConf.create(
        {
            "device": {
                "budget": True,
                "budget_gb": budget_gb,
                "budget_fraction": fraction,
            }
        }
    )
    # Act
    budget = build.device_budget(cfg)
    # Assert
    assert budget is not None
    assert budget.limit_bytes == limit
    assert budget.used_bytes() == 30 * 2**30
    cuda.reserved, pool.held = 5 * 2**30, 1 * 2**30
    assert budget.used_bytes() == 6 * 2**30
    assert torch.OutOfMemoryError in budget.out_of_memory
    assert cupy.cuda.memory.OutOfMemoryError in budget.out_of_memory


def test_device_budget_is_none_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cuda = _FakeCuda(0, 0)
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "cuda", cuda)
    cfg = OmegaConf.create(
        {"device": {"budget": True, "budget_gb": None, "budget_fraction": 0.85}}
    )
    assert build.device_budget(cfg) is None


def test_importing_deploy_sets_the_torch_allocator_to_expandable_segments() -> None:
    import os

    import deploy  # noqa: F401

    assert "expandable_segments:True" in os.environ["PYTORCH_CUDA_ALLOC_CONF"]


@pytest.mark.usefixtures("fakes")
def test_decoder_provenance_names_alg_digests_and_checkpoint_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    checkpoint = tmp_path / "w.pt"
    checkpoint.write_bytes(b"weights")
    source = json.loads((build.ML_CONFIG_DIR / f"{ML_LOSSY_Z}.json").read_text())
    (tmp_path / f"{ML_LOSSY_Z}.json").write_text(
        json.dumps(source | {"checkpoint": str(checkpoint)})
    )
    monkeypatch.setattr(build, "ML_CONFIG_DIR", tmp_path)
    cfg = composed(
        ["cascade=ml5_relay1ms_ml_window_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    # Act
    found = build.decoder_provenance(cfg)
    # Assert
    boundary, ml, body, ml_final, fallback = found
    assert body["config"] == RELAY[1] and body["digest"].startswith("digest:")
    assert body["stages"] == ALG_STAGES[RELAY[1]]
    assert boundary["stages"] == ALG_STAGES[RELAY[8]]
    assert fallback["stages"] == ["BP_P0", "ip"]
    assert ml["config"] == ml_final["config"] == ML_LOSSY_Z
    assert ml["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()


def test_decoder_provenance_records_a_foreign_target_by_name() -> None:
    cfg = OmegaConf.create({"cascade": {"entries": [{"_target_": "x.y", "name": "a"}]}})
    assert build.decoder_provenance(cfg) == [{"target": "x.y"}]


def test_hardware_names_the_host() -> None:
    found = build.hardware()
    assert found["cpus"] >= 1 and "platform" in found and "gpus" in found


class _FakeCounters(_FakeCuda):
    def memory_allocated(self) -> int:
        return 3 * 2**20

    def max_memory_allocated(self) -> int:
        return 7 * 2**20


class _FakeUsedPool(_FakePool):
    def used_bytes(self) -> int:
        return self.held // 2


def test_the_framework_probe_reads_torch_and_cupy_counters_in_mib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    import torch

    cupy = pytest.importorskip("cupy")
    monkeypatch.setattr(torch, "cuda", _FakeCounters(reserved=5 * 2**20, total=0))
    monkeypatch.setattr(cupy, "get_default_memory_pool", lambda: _FakeUsedPool(2**21))
    # Act
    row = build.framework_memory_probe()()
    # Assert
    assert row == {
        "torch_alloc_mib": 3.0,
        "torch_reserved_mib": 5.0,
        "torch_max_alloc_mib": 7.0,
        "cupy_pool_used_mib": 1.0,
        "cupy_pool_total_mib": 2.0,
    }


def test_the_framework_probe_is_empty_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    cuda = _FakeCounters(0, 0)
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "cuda", cuda)
    assert build.framework_memory_probe()() == {}


# launch widths


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("batch", "min_width", "widths"),
    [
        (256, 16, (16, 32, 64, 128, 256)),
        (32, 16, (16, 32)),
        (16, 16, (16,)),
        (8, 16, (8,)),
        (1, 16, (1,)),
        (100, 16, (16, 32, 64, 100)),
        (8, 1, (1, 2, 4, 8)),
    ],
)
def test_alg_stages_give_powers_of_two_of_min_width_then_the_batch_size(
    window_context: WindowContext, batch: int, min_width: int, widths: tuple[int, ...]
) -> None:
    # Act
    (entry,) = build.alg_stages(
        PASSES,
        ["T56a"],
        batch,
        ["body"],
        min_width=min_width,
        frame=_frame(window_context),
    )
    # Assert
    assert entry.widths == widths and entry.batch_size == batch


@pytest.mark.usefixtures("fakes")
def test_alg_stages_late_entries_take_widths_up_to_the_late_batch_size(
    window_context: WindowContext,
) -> None:
    entries = build.alg_stages(
        PASSES, "all", 256, ["body"], frame=_frame(window_context)
    )
    assert [e.widths for e in entries] == [(16, 32, 64, 128, 256)] * 10 + [
        (16, 32)
    ] * 14


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    ("batch", "min_width", "widths"),
    [
        (32, None, (1, 2, 4, 8, 16, 32)),
        (32, 8, (8, 16, 32)),
        (1, None, (1,)),
    ],
)
def test_alg_block_gives_widths_from_min_width_one_by_default(
    window_context: WindowContext,
    batch: int,
    min_width: int | None,
    widths: tuple[int, ...],
) -> None:
    # Arrange
    extra = {} if min_width is None else {"min_width": min_width}
    # Act
    (entry,) = build.alg_block(
        PASSES,
        ["T56a"],
        batch,
        ["body"],
        "block",
        **extra,
        frame=_frame(window_context),
    )
    # Assert
    assert entry.widths == widths


@pytest.mark.usefixtures("fakes")
def test_the_alg_builders_give_full_shot_entries_widths_too(
    shot_context: FullShotContext,
) -> None:
    (entry,) = build.alg_stages(
        PASSES, ["T56a"], 64, ["body"], frame=_frame(shot_context)
    )
    assert entry.widths == (16, 32, 64)


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("shot", [False, True])
def test_ml_stage_keeps_one_width(
    window_context: WindowContext, shot_context: FullShotContext, shot: bool
) -> None:
    if shot:
        (entry,) = build.ml_stage(ML_FULL_Z, 512, frame=_frame(shot_context))
    else:
        (entry,) = build.ml_stage(ML_LOSSY_Z, 256, frame=_frame(window_context))
    assert entry.widths in ((), (entry.batch_size,))


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    "cascade",
    [
        "ml_only_window_lossy",
        "ml5_relay1ms_ml_window_lossy",
        "ml5_relay2ms_ml_window_lossy",
        "ml5_relay4ms_ml_window_lossy",
        "ml5_relay8ms_ml_window_lossy",
    ],
)
def test_a_batch_one_cascade_has_only_entries_of_width_one(
    window_context: WindowContext, cascade: str
) -> None:
    # Arrange
    from deploy import jobs

    cfg = composed([f"cascade={cascade}", "data=gross144_onebit4_r1000_lossy_Z"])
    # Act
    entries = build.cascade(jobs.at_batch_one(cfg), window_context)
    # Assert
    assert {e.batch_size for e in entries} == {1}
    assert {e.widths for e in entries} <= {(), (1,)}


@pytest.mark.usefixtures("fakes")
def test_the_ml5_entries_launch_narrow_except_ml(
    window_context: WindowContext,
) -> None:
    cfg = composed(
        ["cascade=ml5_relay1ms_ml_window_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    by_name = {e.name: e for e in build.cascade(cfg, window_context)}
    assert by_name["LP2of9_c20@body"].widths == (16, 32, 64, 128, 256)
    assert by_name["fallback"].widths == (1, 2, 4, 8, 16, 32)
    assert by_name["ml_first"].widths in ((), (256,))


@pytest.mark.parametrize("min_width", [0, -2])
def test_launch_widths_refuses_a_min_width_below_one(min_width: int) -> None:
    with pytest.raises(ValueError, match="min_width"):
        build.launch_widths(64, min_width)
