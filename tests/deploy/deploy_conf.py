"""
Hydra composition of `deploy/conf` for the tests, and the tiny Steane dataset the
end-to-end tests run on.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decoder_eval"))

import eval_datasets  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONF = ROOT / "deploy" / "conf"


def composed(overrides: list[str], extra_dir: Path | None = None) -> DictConfig:
    """`deploy/conf/config.yaml` composed with `overrides` (and one more search dir)."""
    more = [] if extra_dir is None else [f"hydra.searchpath=[file://{extra_dir}]"]
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name="config", overrides=[*overrides, *more])


def write_steane_conf(conf: Path, data_root: Path, shape: str) -> Path:
    """
    A `data/steane_<shape>.yaml` and a matching fake `cascade/fake_<shape>.yaml`
    under `conf`, for the dataset `write_steane_data` writes.
    """
    code = data_root / "steane.npz"
    if not code.exists():
        from qec_atom.codes import steane

        steane().save(code)
    params = dataclasses.asdict(eval_datasets.params())
    params.pop("native_basis")
    data = {
        "code": str(code),
        "shape": shape,
        "params": params,
        "noise": dataclasses.asdict(eval_datasets.LOSSY),
        "path": f"steane/{shape}",
        "num_shots": eval_datasets.SHOTS,
        "seed": eval_datasets.SEED,
        "lookback_blocks": 1,
    }
    fake = (
        "deploy_fakes.window_entries"
        if shape == "stream"
        else "deploy_fakes.shot_entries"
    )
    entries = [
        {"_target_": fake, "name": "first", "seed": 1, "rate": 0.6, "batch_size": 4},
        {"_target_": fake, "name": "last", "seed": 2, "rate": 0.9, "batch_size": 2},
    ]
    if shape == "stream":
        entries[1]["kinds"] = ["body"]
    cascade: dict[str, object] = {"shape": shape, "entries": entries}
    if shape == "stream":
        cascade |= {"commit_units": 1, "buffer_units": 1}
    for group, name, body in (
        ("data", f"steane_{shape}", data),
        ("cascade", f"fake_{shape}", cascade),
    ):
        (conf / group).mkdir(parents=True, exist_ok=True)
        (conf / group / f"{name}.yaml").write_text(yaml.safe_dump(body))
    return conf


def write_steane_data(data_root: Path, shape: str) -> Path:
    """The tiny lossy Steane dataset of `shape` under `data_root/steane/`."""
    if shape == "stream":
        return eval_datasets.write_streams(
            eval_datasets.window_context(eval_datasets.LOSSY),
            data_root / "steane",
            shape,
        )
    return eval_datasets.write_shots(
        eval_datasets.full_shot_context(eval_datasets.LOSSY),
        data_root / "steane",
        shape,
    )
