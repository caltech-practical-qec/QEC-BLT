"""
`deploy.jobs` in process: eval ranks, latency, datagen and provenance on the tiny
Steane datasets, with fake `_target_` decoders (`deploy_fakes`).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from deploy_conf import (
    ROOT,
    composed,
    eval_datasets,
    write_steane_conf,
    write_steane_data,
)
from omegaconf import DictConfig, OmegaConf

from decoder_eval.data import open_streams
from decoder_eval.results import read_shard
from deploy import build, jobs


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A data root holding both tiny datasets, and a config dir naming them."""
    root = tmp_path_factory.mktemp("site")
    data_root, conf = root / "data", root / "conf"
    for shape in ("stream", "full_shot"):
        write_steane_data(data_root, shape)
        write_steane_conf(conf, data_root, shape)
    return data_root, conf


def _cfg(site: tuple[Path, Path], shape: str, *more: str) -> DictConfig:
    data_root, conf = site
    return composed(
        [
            f"data=steane_{shape}",
            f"cascade=fake_{shape}",
            f"data_root={data_root}",
            "device.budget=false",
            *more,
        ],
        conf,
    )


def test_two_eval_ranks_write_shards_and_the_second_reduces(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream", "job.progress=false")
    # Act
    first = jobs.eval_rank(cfg, 0, 2, tmp_path)
    summary = jobs.eval_rank(cfg, 1, 2, tmp_path)
    # Assert
    shards = sorted(tmp_path.glob("shard_*.npz"))
    assert [p.name for p in shards] == [
        "shard_0000_of_0002_part_0000_of_0001.npz",
        "shard_0001_of_0002_part_0000_of_0001.npz",
    ]
    assert first is None or first == summary
    assert summary is not None
    assert (tmp_path / "summary.json").is_file()
    result = read_shard(shards[1])
    assert result.entries == ("first", "last")
    assert len(result.index) == eval_datasets.SHOTS // 2


@pytest.mark.parametrize(
    ("shape", "job", "override", "expected"),
    [
        ("stream", "eval", "job.num_eval=4", 4.0),
        ("full_shot", "eval", "job.num_eval=4", 4.0),
        ("stream", "latency", "job.warmup_streams=1", 4.0),
        ("stream", "eval", "job.patience=2.5", 2.5),
        ("full_shot", "eval", "job.patience=null", None),
    ],
)
def test_the_job_patience_reaches_the_cascade(
    site: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    job: str,
    override: str,
    expected: float | None,
) -> None:
    # Arrange
    seen: list[object] = []
    name = "run_stream_parts" if shape == "stream" else "run_full_shot_parts"
    runner = getattr(jobs, name)

    def recording(*args: object, **kw: object) -> object:
        seen.append(kw["patience"])
        return runner(*args, **kw)

    monkeypatch.setattr(jobs, name, recording)
    cfg = _cfg(site, shape, f"job={job}", "job.num_eval=4", override)
    # Act
    if job == "latency":
        jobs.latency(cfg, tmp_path)
    else:
        jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    assert seen == [expected]


def test_eval_rank_takes_the_first_num_eval_items(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    cfg = _cfg(site, "stream", "job.num_eval=5")
    jobs.eval_rank(cfg, 0, 1, tmp_path)
    (shard,) = tmp_path.glob("shard_*.npz")
    assert read_shard(shard).index.tolist() == list(range(5))


def test_a_num_eval_above_the_dataset_size_decodes_the_dataset_once(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream", f"job.num_eval={eval_datasets.SHOTS + 3}")
    # Act
    summary = jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    (shard,) = tmp_path.glob("shard_*.npz")
    assert read_shard(shard).index.tolist() == list(range(eval_datasets.SHOTS))
    assert jobs.num_items(cfg) == eval_datasets.SHOTS
    assert summary is not None and summary["num_streams"] == eval_datasets.SHOTS


@pytest.mark.parametrize(
    "override",
    [
        f"data.num_shots={eval_datasets.SHOTS - 1}",
        f"data.seed={eval_datasets.SEED + 1}",
    ],
)
def test_a_dataset_of_another_size_or_seed_than_its_config_is_refused(
    site: tuple[Path, Path], tmp_path: Path, override: str
) -> None:
    # Arrange: the dataset at the config's path was sampled with the config's
    # num_shots and seed; the config now names others
    cfg = _cfg(site, "stream", override)
    key = override.split("=")[0]
    # Act, Assert
    with pytest.raises(ValueError, match=key):
        jobs.eval_rank(cfg, 0, 1, tmp_path)
    assert not list(tmp_path.glob("shard_*.npz"))


def test_a_run_from_eval_start_decodes_the_items_an_earlier_run_left(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: the first 5 full shots in one run, every shot in another
    whole = jobs.eval_rank(_cfg(site, "full_shot"), 0, 1, tmp_path / "whole")
    first = jobs.eval_rank(
        _cfg(site, "full_shot", "job.num_eval=5"), 0, 1, tmp_path / "first"
    )
    assert whole is not None and first is not None
    total = whole["num_streams"]
    # Act: the rest on two ranks, into a directory of its own
    cfg = _cfg(site, "full_shot", "job.eval_start=5")
    assert jobs.eval_rank(cfg, 0, 2, tmp_path / "rest") is None
    rest = jobs.eval_rank(cfg, 1, 2, tmp_path / "rest")
    # Assert: the two runs hold every item once, under its index in the dataset
    assert rest is not None
    assert jobs.num_items(cfg) == rest["num_streams"] == total - 5
    indices = [
        np.concatenate(
            [read_shard(p).index for p in sorted((tmp_path / d).glob("shard_*.npz"))]
        )
        for d in ("first", "rest")
    ]
    assert indices[0].tolist() == list(range(5))
    assert indices[1].tolist() == list(range(5, total))
    failed = [
        np.load(tmp_path / d / "failed_shots.npz")["index"]
        for d in ("first", "rest", "whole")
    ]
    assert np.concatenate(failed[:2]).tolist() == failed[2].tolist()
    assert (
        first["ler"]["block_errors"] + rest["ler"]["block_errors"]
        == whole["ler"]["block_errors"]
    )


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
def test_eval_rank_reports_the_rates_per_round_at_the_data_config_s_rounds(
    site: tuple[Path, Path], tmp_path: Path, shape: str
) -> None:
    # Arrange
    cfg = _cfg(site, shape, "job.progress=false")
    rounds = int(cfg.data.params.num_rounds)
    # Act
    summary = jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    assert summary is not None
    assert summary["num_rounds"] == rounds == eval_datasets.ROUNDS
    ler = summary["ler"]
    assert 0 < ler["block_errors"] < ler["num_shots"]
    assert ler["ler_per_round"] == pytest.approx(
        1 - (1 - ler["ler"]) ** (1 / rounds), rel=1e-12
    )


def test_eval_rank_decodes_full_shots(site: tuple[Path, Path], tmp_path: Path) -> None:
    cfg = _cfg(site, "full_shot")
    summary = jobs.eval_rank(cfg, 0, 1, tmp_path)
    assert summary is not None
    (shard,) = tmp_path.glob("shard_*.npz")
    assert read_shard(shard).accept.shape == (eval_datasets.SHOTS, 1)


def test_at_batch_one_sets_every_width_to_one(site: tuple[Path, Path]) -> None:
    # Arrange
    cfg = composed(["cascade=ml5_relay1ms_ml_window_lossy"])
    # Act
    one = jobs.at_batch_one(cfg)
    # Assert
    alg_stages = [s for s in one.cascade.entries if s._target_.endswith("alg_stages")]
    assert alg_stages
    assert all(spec.batch_size == 1 for spec in one.cascade.entries)
    assert [spec.get("late_batch_size") for spec in alg_stages] == [1] * len(alg_stages)
    assert cfg.cascade.entries[0].batch_size == 256
    assert "late_batch_size" not in cfg.cascade.entries[0]


def test_latency_writes_per_entry_statistics_of_a_batch_one_run(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream", "job=latency", "job.num_eval=6", "job.warmup_streams=1")
    # Act
    stats = jobs.latency(cfg, tmp_path)
    # Assert
    saved = json.loads((tmp_path / "latency.json").read_text())
    assert saved == json.loads(json.dumps(stats))
    assert set(saved["entries"]) <= {"first", "last"}
    assert saved["windows"]["count"] > 0


def test_datagen_writes_a_dataset_open_streams_accepts(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(
        site,
        "stream",
        "job=datagen",
        f"data_root={tmp_path}",
        "data.num_shots=4",
        "job.num_workers=1",
    )
    # Act
    path = jobs.datagen(cfg)
    # Assert
    assert path == tmp_path / "steane" / "stream"
    meta = json.loads((path / "meta.json").read_text())
    assert meta["seed"] == eval_datasets.SEED
    streams = open_streams(
        path, eval_datasets.window_context(eval_datasets.LOSSY), 1, 1
    )
    assert len(streams) == 4
    with pytest.raises(FileExistsError):
        jobs.datagen(cfg)


def test_provenance_records_config_git_decoders_hardware_and_seed(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream")
    # Act
    path = jobs.write_provenance(cfg, tmp_path)
    # Assert
    record = json.loads(path.read_text())
    assert path == tmp_path / "provenance.json"
    assert record["config"]["data"]["path"] == "steane/stream"
    assert len(record["git"]["repository"]) == 40
    assert len(record["git"]["qec_atom"]) == 40
    assert [d["target"] for d in record["decoders"]] == [
        "deploy_fakes.window_entries"
    ] * 2
    assert record["dataset_seed"] == eval_datasets.SEED
    assert record["hardware"]["cpus"] >= 1
    assert record["qec_atom_import"] == jobs.qec_atom_import(ROOT)
    assert record["versions"]["numpy"] == np.__version__
    assert set(record["versions"]) == {*build.VERSIONED, "torch_cuda"}
    meta = jobs.dataset_path(cfg) / "meta.json"
    assert (
        record["dataset_meta_sha256"] == hashlib.sha256(meta.read_bytes()).hexdigest()
    )
    assert record["dataset_sampled_by"] is None


def test_the_dataset_record_holds_what_its_datagen_recorded(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: a copy of the dataset with the record a sharded datagen leaves
    cfg = _cfg(site, "stream")
    copy = tmp_path / "data" / cfg.data.path
    shutil.copytree(jobs.dataset_path(cfg), copy)
    identity = {"sampler_kind": "stream_tableau", "code": {"qec_atom": "b" * 40}}
    (copy / jobs.PLAN_RECORD).write_text(json.dumps({"seed": 1, "identity": identity}))
    moved = OmegaConf.merge(cfg, {"data_root": str(tmp_path / "data")})
    # Act
    record = jobs.dataset_record(moved)
    # Assert
    assert record["dataset_sampled_by"] == identity
    assert (
        record["dataset_meta_sha256"] == jobs.dataset_record(cfg)["dataset_meta_sha256"]
    )


def test_qec_atom_import_tells_the_submodule_from_another_tree(tmp_path: Path) -> None:
    # Arrange: the checkout whose QEC-Atom/ holds the imported package, and one
    # whose QEC-Atom/ does not
    import qec_atom

    package = Path(inspect.getfile(qec_atom)).resolve().parent
    holder = tmp_path / "holder"
    (holder / "QEC-Atom").parent.mkdir()
    (holder / "QEC-Atom").symlink_to(package.parent, target_is_directory=True)
    # Act, Assert
    assert jobs.qec_atom_import(holder) == {"from_submodule": True}
    assert jobs.qec_atom_import(tmp_path) == {
        "from_submodule": False,
        "path": str(package),
    }


def test_provenance_records_the_ranks_hardware_in_rank_order(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream")
    ranks = [{"gpus": ["H100"], "rank": 0}, {"gpus": ["H200"], "rank": 1}]
    # Act
    path = jobs.write_provenance(cfg, tmp_path, rank_hardware=ranks)
    # Assert
    record = json.loads(path.read_text())
    assert record["rank_hardware"] == ranks
    assert record["hardware"]["cpus"] >= 1


def test_provenance_without_rank_hardware_has_no_rank_hardware_key(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream")
    # Act
    record = json.loads(jobs.write_provenance(cfg, tmp_path).read_text())
    # Assert
    assert "rank_hardware" not in record


def _head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_a_local_provenance_holds_the_checkout_shas_with_source_checkout(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "stream")
    # Act
    record = json.loads(jobs.write_provenance(cfg, tmp_path).read_text())
    # Assert
    assert record["git"] == {
        **jobs.read_git(ROOT),
        "source": "checkout",
    }
    assert record["git"]["repository"] == _head(ROOT)
    assert record["git"]["qec_atom"] == _head(ROOT / "QEC-Atom")
    assert isinstance(record["git"]["repository_dirty"], bool)


def test_read_git_gives_nones_outside_a_checkout(tmp_path: Path) -> None:
    assert jobs.read_git(tmp_path) == {
        "repository": None,
        "repository_dirty": None,
        "qec_atom": None,
    }


def _one_commit_checkout(path: Path) -> None:
    """A git checkout at `path` with one commit."""

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(
            ["git", "-C", str(path), *identity, *args],
            capture_output=True,
            check=True,
        )

    git("init", "-q")
    (path / "file").write_text("x")
    git("add", "file")
    git("commit", "-q", "-m", "one")


def test_read_git_gives_nones_for_a_directory_inside_another_checkout(
    tmp_path: Path,
) -> None:
    # Arrange: a copy of the repository with no .git of its own, unpacked inside
    # another checkout
    _one_commit_checkout(tmp_path)
    copy = tmp_path / "qec-blt"
    (copy / "QEC-Atom").mkdir(parents=True)
    # Act
    record = jobs.read_git(copy)
    # Assert: git answers for the checkout around it, which is no record of it
    assert record == {"repository": None, "repository_dirty": None, "qec_atom": None}


def test_read_git_gives_no_qec_atom_sha_when_the_submodule_is_not_checked_out(
    tmp_path: Path,
) -> None:
    # Arrange: a checkout with one commit and an empty QEC-Atom directory, as a
    # clone without its submodules leaves it
    _one_commit_checkout(tmp_path)
    (tmp_path / "QEC-Atom").mkdir()
    # Act
    record = jobs.read_git(tmp_path)
    # Assert: git answers for the repository around the directory, which is no
    # record of QEC-Atom
    assert record["repository"] == _head(tmp_path)
    assert record["qec_atom"] is None


def test_a_container_provenance_holds_the_submitted_record_and_runs_no_git(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def _no_git(*args: object) -> None:
        raise AssertionError("git was called in the container")

    monkeypatch.setattr(jobs, "_git", _no_git)
    monkeypatch.setattr(jobs.subprocess, "run", _no_git)
    submitted = {"repository": "a" * 40, "repository_dirty": True, "qec_atom": "b" * 40}
    # Act
    path = jobs.write_provenance(_cfg(site, "stream"), tmp_path, git=submitted)
    # Assert
    record = json.loads(path.read_text())
    assert record["git"] == {**submitted, "source": "submission"}


@pytest.fixture(autouse=True)
def _license_variable_as_before() -> Iterator[None]:
    """
    Restore `GRB_LICENSE_FILE` after each test, unset included.

    `jobs.apply_license` writes `os.environ` directly, which `monkeypatch.delenv`
    of an unset variable does not undo.
    """
    before = os.environ.get("GRB_LICENSE_FILE")
    yield
    if before is None:
        os.environ.pop("GRB_LICENSE_FILE", None)
    else:
        os.environ["GRB_LICENSE_FILE"] = before


def test_the_gurobi_license_of_the_config_reaches_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    monkeypatch.delenv("GRB_LICENSE_FILE", raising=False)
    cfg = composed([f"gurobi_license={tmp_path / 'gurobi.lic'}"])
    # Act
    jobs.apply_license(cfg)
    # Assert
    assert os.environ["GRB_LICENSE_FILE"] == str(tmp_path / "gurobi.lic")


def test_no_license_leaves_the_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRB_LICENSE_FILE", raising=False)
    for var in WLS_VALUES:
        monkeypatch.delenv(var, raising=False)
    jobs.apply_license(composed([]))
    assert "GRB_LICENSE_FILE" not in os.environ


WLS_VALUES = {
    "GRB_WLSACCESSID": "fake-access-0000",
    "GRB_WLSSECRET": "fake-secret-1111",
    "GRB_LICENSEID": "424242",
}


def test_a_wls_license_in_the_environment_becomes_a_private_license_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    monkeypatch.delenv("GRB_LICENSE_FILE", raising=False)
    for var, value in WLS_VALUES.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(jobs.tempfile, "tempdir", str(tmp_path / "private"))
    (tmp_path / "private").mkdir()
    run_dir = tmp_path / "run"
    cfg = composed([f"hydra.run.dir={run_dir}"])
    # Act
    with caplog.at_level("DEBUG"):
        jobs.apply_license(cfg)
    # Assert
    path = Path(os.environ["GRB_LICENSE_FILE"])
    assert path.parent == tmp_path / "private"
    assert path.read_text() == (
        "WLSACCESSID=fake-access-0000\nWLSSECRET=fake-secret-1111\nLICENSEID=424242\n"
    )
    assert path.stat().st_mode & 0o777 == 0o600
    assert not run_dir.exists() or not list(run_dir.rglob("*.lic"))
    assert all(value not in caplog.text for value in WLS_VALUES.values())


def test_a_configured_license_path_wins_over_the_wls_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var, value in WLS_VALUES.items():
        monkeypatch.setenv(var, value)
    monkeypatch.delenv("GRB_LICENSE_FILE", raising=False)
    jobs.apply_license(composed([f"gurobi_license={tmp_path / 'g.lic'}"]))
    assert os.environ["GRB_LICENSE_FILE"] == str(tmp_path / "g.lic")


def test_a_partial_wls_license_names_the_missing_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRB_LICENSE_FILE", raising=False)
    monkeypatch.setenv("GRB_WLSACCESSID", "fake-access-0000")
    monkeypatch.delenv("GRB_WLSSECRET", raising=False)
    monkeypatch.delenv("GRB_LICENSEID", raising=False)
    with pytest.raises(RuntimeError, match="GRB_WLSSECRET.*GRB_LICENSEID") as info:
        jobs.apply_license(composed([]))
    assert "fake-access-0000" not in str(info.value)


def test_the_shards_of_three_ranks_cover_the_dataset_once(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    cfg = _cfg(site, "stream")
    for rank in range(3):
        jobs.eval_rank(cfg, rank, 3, tmp_path)
    index = np.concatenate(
        [read_shard(p).index for p in sorted(tmp_path.glob("shard_*"))]
    )
    assert sorted(index.tolist()) == list(range(eval_datasets.SHOTS))
