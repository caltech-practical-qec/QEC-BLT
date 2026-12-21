"""The configs: strict JSON, the window layout checks, and the shipped files."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ml_decoder.config import (
    FullShotConfig,
    JointWindowConfig,
    ModelSettings,
    RuntimeSettings,
    WindowConfig,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "src" / "ml_decoder" / "configs"


def _window_dict() -> dict[str, object]:
    path = CONFIG_DIR / "window_lp_gross144_final_v1_lossy_memZ_large.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.json")), ids=str)
def test_every_shipped_config_loads(path):
    loaders = {"window": WindowConfig, "joint": JointWindowConfig}
    loader = loaders.get(path.name.split("_")[0], FullShotConfig)

    config = loader.from_json(path)

    assert config.runtime.device in ("cuda", "cpu")


@pytest.mark.parametrize("where", ["top", "nested"])
def test_from_json_refuses_an_unknown_key(tmp_path, where):
    data = _window_dict()
    target = data if where == "top" else data["obs_model"]
    target["dropout"] = 0.1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="dropout"):
        WindowConfig.from_json(path)


def test_from_json_refuses_a_missing_key(tmp_path):
    data = _window_dict()
    del data["runtime"]["compile_mode"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="compile_mode"):
        WindowConfig.from_json(path)


@pytest.mark.parametrize(
    "changes",
    [{"commit_units": 0}, {"buffer_units": 0}, {"window_span": 4}, {"osd_order": -1}],
)
def test_the_window_layout_is_checked(tmp_path, changes):
    config = WindowConfig.from_json(
        CONFIG_DIR / "window_lp_gross144_final_v1_lossy_memZ_large.json"
    )

    with pytest.raises(ValueError):
        dataclasses.replace(config, **changes)


@pytest.mark.parametrize(
    "changes",
    [{"commit_units": 0}, {"buffer_units": 0}, {"window_span": 4}, {"osd_order": -1}],
)
def test_the_joint_window_layout_is_checked(changes):
    config = JointWindowConfig.from_json(
        CONFIG_DIR / "joint_window_lp_gross144_ablation_v1_lossy_memZ_large.json"
    )

    with pytest.raises(ValueError):
        dataclasses.replace(config, **changes)


def test_a_joint_config_refuses_the_two_model_keys(tmp_path):
    data = _window_dict()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="joint_model"):
        JointWindowConfig.from_json(path)


def test_head_dim_is_inferred_or_refused():
    settings = ModelSettings(512, 16, 8, 2.5, "SwiGLU", True, None)

    assert settings.resolved_head_dim == 32
    with pytest.raises(ValueError):
        ModelSettings(512, 12, 8, 2.5, "SwiGLU", True, None)


def test_the_cuda_graph_mode_is_refused_off_a_cuda_device():
    with pytest.raises(ValueError, match="cuda-graph"):
        RuntimeSettings(device="cpu", autocast_bf16=False, compile_mode="cuda-graph")

    assert RuntimeSettings("cuda:1", True, "cuda-graph").compile_mode == "cuda-graph"


_LOADERS = {
    "attn_lp_gross144_final_v1_lossy_memZ_large.json": FullShotConfig,
    "window_lp_gross144_final_v1_lossy_memZ_large.json": WindowConfig,
    "joint_window_lp_gross144_ablation_v1_lossy_memZ_large.json": JointWindowConfig,
}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.json")), ids=str)
def test_every_shipped_config_accepts_every_row(path):
    assert json.loads(path.read_text())["accept_margin"] is None


@pytest.mark.parametrize(("name", "loader"), _LOADERS.items())
@pytest.mark.parametrize("margin", [None, 0.0, 0.05, 3])
def test_a_null_or_finite_non_negative_margin_is_kept(name, loader, margin):
    config = loader.from_json(CONFIG_DIR / name)

    assert dataclasses.replace(config, accept_margin=margin).accept_margin == margin


@pytest.mark.parametrize(("name", "loader"), _LOADERS.items())
@pytest.mark.parametrize("margin", [-0.1, float("inf"), float("nan"), True, "0.1"])
def test_a_negative_infinite_or_non_number_margin_is_refused(name, loader, margin):
    config = loader.from_json(CONFIG_DIR / name)

    with pytest.raises(ValueError, match="accept_margin"):
        dataclasses.replace(config, accept_margin=margin)


@pytest.mark.parametrize(("name", "loader"), _LOADERS.items())
def test_from_json_refuses_a_config_without_a_margin(tmp_path, name, loader):
    data = json.loads((CONFIG_DIR / name).read_text())
    del data["accept_margin"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="accept_margin"):
        loader.from_json(path)
