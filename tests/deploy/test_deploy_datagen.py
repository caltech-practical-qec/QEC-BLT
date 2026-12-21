"""
`deploy.datagen`: the sharded, resumable datagen in process on the tiny Steane
contexts. The dataset it writes must equal `save_precomputed_dataset`'s for the same
shard count and seed: this pins its use of QEC-Atom's private writer functions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from deploy_conf import composed, eval_datasets, write_steane_conf
from omegaconf import DictConfig
from qec_atom.data import LmdbDataset, save_precomputed_dataset
from qec_atom.data.lmdb_writer import _shard_seeds, plan_shard_shots

from deploy import build, datagen

SHOTS = 7
SHARD_SHOTS = 3
#: ceil(SHOTS / SHARD_SHOTS): the shard count `save_precomputed_dataset` gets
#: from `num_workers`
SHARDS = 3
#: what a clean submission passes to `drive`: the commit that samples
CODE = {"qec_atom": "a" * 40, "dirty": False}


@pytest.fixture(scope="module")
def conf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("conf")
    (root / "codes").mkdir()
    for shape in ("stream", "full_shot"):
        write_steane_conf(root / "conf", root / "codes", shape)
    return root / "conf"


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """`save_precomputed_dataset`'s datasets of both shapes, SHARDS shards each."""
    root = tmp_path_factory.mktemp("reference")
    sources = {
        "stream": eval_datasets.window_context(eval_datasets.LOSSY),
        "full_shot": eval_datasets.full_shot_context(eval_datasets.LOSSY).circuit,
    }
    return {
        shape: save_precomputed_dataset(
            source,
            shape,
            SHOTS,
            root,
            seed=eval_datasets.SEED,
            num_workers=SHARDS,
        )
        for shape, source in sources.items()
    }


def _cfg(conf: Path, data_root: Path, shape: str = "stream", *more: str) -> DictConfig:
    return composed(
        [
            "job=datagen",
            f"data=steane_{shape}",
            f"data_root={data_root}",
            f"data.num_shots={SHOTS}",
            f"job.shard_shots={SHARD_SHOTS}",
            *more,
        ],
        conf,
    )


def _in_process(
    cfg: DictConfig, fail: Sequence[int] = (), calls: list[int] | None = None
) -> datagen.Sampler:
    """A sampler that writes each shard here; the shards in `fail` fail."""

    def sample(shards: Sequence[datagen.Shard]) -> list[int]:
        failed = []
        for shard in shards:
            if calls is not None:
                calls.append(shard.shard_id)
            if shard.shard_id in fail:
                failed.append(shard.shard_id)
            else:
                datagen.sample_shard(cfg, shard)
        return failed

    return sample


def _entries(path: Path) -> list[tuple[np.ndarray, ...]]:
    with LmdbDataset(path) as dataset:
        rows = []
        for i in range(len(dataset)):
            inputs, target = dataset[i]
            rows.append(
                (inputs.meas_lost, inputs.det_values, inputs.det_dirty, target.obs)
            )
        return rows


def _assert_same_dataset(path: Path, reference: Path) -> None:
    assert (path / "meta.json").read_text() == (reference / "meta.json").read_text()
    ours, theirs = _entries(path), _entries(reference)
    assert len(ours) == len(theirs) == SHOTS
    for row, expected in zip(ours, theirs, strict=True):
        for field, want in zip(row, expected, strict=True):
            np.testing.assert_array_equal(field, want)


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
def test_the_dataset_equals_save_precomputed_datasets_for_the_same_shards_and_seed(
    conf: Path, reference: dict[str, Path], tmp_path: Path, shape: str
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path, shape)
    # Act
    path = datagen.drive(cfg, _in_process(cfg))
    # Assert
    assert path == tmp_path / "steane" / shape
    _assert_same_dataset(path, reference[shape])


def test_the_plan_takes_the_shards_and_seeds_of_qec_atom(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path, "stream", "data.num_shots=10", "job.shard_shots=4")
    layout = datagen.describe(cfg.data)
    # Act
    plan = datagen.plan(cfg, layout)
    # Assert
    shots = plan_shard_shots(10, layout.entry_size, math.ceil(10 / 4))
    assert plan.shard_shots == shots == (4, 3, 3)
    assert plan.shard_seeds == tuple(_shard_seeds(eval_datasets.SEED, 3)[1])
    assert [s.num_shots for s in plan.shards()] == [4, 3, 3]
    assert plan.disk_bytes >= 10 * layout.entry_size


@pytest.mark.parametrize("per_entry", [1, 40_000_000])
def test_the_shard_count_of_a_dataset_plans_its_shards_again(
    conf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_entry: int
) -> None:
    # Arrange: every size up to 40 items under every shard_shots, with the byte
    # cap of a shard out of reach and with a cap of two items a shard
    monkeypatch.setattr(datagen, "bytes_per_entry", lambda entry_size: per_entry)
    cfg = _cfg(conf, tmp_path)
    layout = datagen.describe(cfg.data)

    def plan(num_shots: int, shard_shots: int) -> datagen.Plan:
        cfg.data.num_shots, cfg.job.shard_shots = num_shots, shard_shots
        return datagen.plan(cfg, layout)

    for num_shots in range(1, 41):
        for shard_shots in range(1, num_shots + 2):
            first = plan(num_shots, shard_shots)
            # Act: only the number of shards is known, as from `meta.json`
            second = plan(num_shots, math.ceil(num_shots / len(first.shard_shots)))
            # Assert
            assert second.shard_shots == first.shard_shots
            assert second.shard_seeds == first.shard_seeds


def test_the_probe_of_a_long_stream_entry_stays_under_its_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: a 1e6-round lossy gross stream is about 58.5 MB
    entry = 58_500_000
    calls: list[tuple[int, int]] = []

    def probe(entry_size: int, samples: int) -> int:
        calls.append((entry_size, samples))
        return entry_size + 4096

    monkeypatch.setattr(datagen, "estimate_bytes_per_entry", probe)
    # Act
    shots = datagen.split_shards(7, entry, 1)
    # Assert: one stream per 100 MB shard, from a probe of a few entries
    assert shots == (1,) * 7
    ((size, samples),) = set(calls)
    assert size == entry
    assert datagen.PROBE_MIN_SAMPLES <= samples
    assert samples * entry <= datagen.PROBE_BYTES


def test_the_probe_of_a_short_entry_is_qec_atom_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    samples: list[int] = []
    monkeypatch.setattr(
        datagen,
        "estimate_bytes_per_entry",
        lambda entry_size, n: samples.append(n) or entry_size,
    )
    # Act
    datagen.bytes_per_entry(58_500)
    # Assert: QEC-Atom's own sample count, so the split is plan_shard_shots's
    assert samples == [datagen._PROBE_SAMPLES]


def test_a_failed_shard_leaves_no_meta_and_the_rerun_samples_only_it(
    conf: Path, reference: dict[str, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    calls: list[int] = []
    # Act
    with pytest.raises(RuntimeError, match=r"shard\(s\) failed: \[1\]"):
        datagen.drive(cfg, _in_process(cfg, fail=[1]))
    path = datagen.drive(cfg, _in_process(cfg, calls=calls))
    # Assert
    assert calls == [1]
    _assert_same_dataset(path, reference["stream"])


def test_a_shard_cut_short_by_its_container_is_removed_and_written_again(
    conf: Path, reference: dict[str, Path], tmp_path: Path
) -> None:
    # Arrange: shard 2 died mid-copy (file shorter than its record says) and
    # shard 0 died before its record
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[0, 1, 2]))
    path = tmp_path / "steane" / "stream"
    datagen.sample_shard(cfg, datagen.plan(cfg, datagen.describe(cfg.data)).shards()[2])
    shard = path / "data_00002.mdb"
    shard.write_bytes(shard.read_bytes()[:4096])
    (path / "data_00000.mdb").write_bytes(b"\xff" * 8192)
    calls: list[int] = []
    # Act
    datagen.drive(cfg, _in_process(cfg, calls=calls))
    # Assert
    assert calls == [0, 1, 2]
    _assert_same_dataset(path, reference["stream"])


def test_a_complete_dataset_returns_at_once(
    conf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    datagen.drive(cfg, _in_process(cfg))

    def refuse(*args: object) -> None:
        raise AssertionError("a complete dataset needs no context")

    monkeypatch.setattr(build, "context", refuse)
    # Act
    path = datagen.drive(cfg, refuse)  # type: ignore[arg-type]
    # Assert
    assert (path / "meta.json").exists()


@pytest.mark.parametrize(
    "change", ["data.num_shots=8", "job.shard_shots=2", "data.seed=8"]
)
def test_a_rerun_with_another_plan_is_refused_and_says_what_to_do(
    conf: Path, tmp_path: Path, change: str
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]))
    other = _cfg(conf, tmp_path, "stream", change)
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="delete") as error:
        datagen.drive(other, _in_process(other, calls=calls))
    assert str(tmp_path / "steane" / "stream") in str(error.value)
    assert calls == []


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
def test_a_rerun_under_another_noise_is_refused_and_samples_nothing(
    conf: Path, tmp_path: Path, shape: str
) -> None:
    # Arrange: shard 1 failed; the rerun's two-qubit noise is another one, which
    # keeps the plan and the entry size, and `meta.json` would name the rerun's
    # circuit alone
    cfg = _cfg(conf, tmp_path, shape)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]))
    other = _cfg(conf, tmp_path, shape, "data.noise.p_dep_two=0.3")
    assert datagen.plan(other, datagen.describe(other.data)).record() == (
        datagen.plan(cfg, datagen.describe(cfg.data)).record()
    )
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="another experiment_sha256") as error:
        datagen.drive(other, _in_process(other, calls=calls))
    assert f"delete {tmp_path / 'steane' / shape}" in str(error.value)
    assert calls == []
    assert not (tmp_path / "steane" / shape / "meta.json").exists()


def test_a_rerun_from_another_qec_atom_commit_is_refused(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]), code=CODE)
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="another code") as error:
        datagen.drive(
            cfg, _in_process(cfg, calls=calls), code=CODE | {"qec_atom": "b" * 40}
        )
    assert "a" * 40 in str(error.value) and "b" * 40 in str(error.value)
    assert calls == []


def test_a_rerun_from_the_same_clean_commit_samples_only_the_missing_shard(
    conf: Path, reference: dict[str, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]), code=CODE)
    calls: list[int] = []
    # Act
    path = datagen.drive(cfg, _in_process(cfg, calls=calls), code=dict(CODE))
    # Assert
    assert calls == [1]
    _assert_same_dataset(path, reference["stream"])


@pytest.mark.parametrize(
    ("first", "rerun"), [(True, True), (False, True), (None, None)]
)
def test_a_dirty_checkout_does_not_continue_a_dataset(
    conf: Path, tmp_path: Path, first: bool | None, rerun: bool | None
) -> None:
    # Arrange: a dirty checkout's commit does not say what samples, whether the
    # shards on disk came from one (first) or the rerun does; a git record that
    # could not read the dirty flag (None) counts as dirty
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]), code=CODE | {"dirty": first})
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="delete"):
        datagen.drive(cfg, _in_process(cfg, calls=calls), code=CODE | {"dirty": rerun})
    assert calls == []


def test_a_rerun_under_another_stim_version_is_refused(
    conf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: stim's samplers can draw other shots in another version
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]), code=CODE)
    monkeypatch.setattr(datagen.stim, "__version__", "0.0.0")
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="another stim"):
        datagen.drive(cfg, _in_process(cfg, calls=calls), code=CODE)
    assert calls == []


def test_shards_whose_plan_record_names_no_identity_are_not_continued(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange: a plan record that holds no identity
    cfg = _cfg(conf, tmp_path)
    with pytest.raises(RuntimeError):
        datagen.drive(cfg, _in_process(cfg, fail=[1]))
    record = tmp_path / "steane" / "stream" / datagen.PLAN_RECORD
    old = json.loads(record.read_text())
    del old["identity"]
    record.write_text(json.dumps(old))
    calls: list[int] = []
    # Act / Assert
    with pytest.raises(ValueError, match="did not record what it sampled"):
        datagen.drive(cfg, _in_process(cfg, calls=calls))
    assert calls == []


def test_the_identity_follows_the_experiment_and_what_samples(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange
    def of(*more: str, shape: str = "stream", **code: object) -> dict[str, object]:
        layout = datagen.describe(_cfg(conf, tmp_path, shape, *more).data)
        return datagen.identity(layout, code or None)

    base = of()
    # Assert: the same config twice, then each thing that changes a shot
    assert of() == base
    assert base["code"] is None
    assert len(str(base["experiment_sha256"])) == 64
    assert of("data.num_shots=8", "data.seed=8") == base
    assert (
        of("data.noise.p_loss_two=0.3")["experiment_sha256"]
        != (base["experiment_sha256"])
    )
    assert (
        of("data.params.num_rounds=16")["experiment_sha256"]
        != (base["experiment_sha256"])
    )
    assert of(shape="full_shot")["sampler_kind"] != base["sampler_kind"]
    assert of(**CODE)["code"] == CODE


def test_shards_without_a_plan_record_are_refused(conf: Path, tmp_path: Path) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    path = tmp_path / "steane" / "stream"
    path.mkdir(parents=True)
    (path / "data_00000.mdb").write_bytes(b"\0")
    # Act / Assert
    with pytest.raises(ValueError, match="no plan record"):
        datagen.drive(cfg, _in_process(cfg))


def test_the_plan_record_and_shard_records_are_beside_the_shards(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    # Act
    path = datagen.drive(cfg, _in_process(cfg))
    # Assert
    record = json.loads((path / datagen.PLAN_RECORD).read_text())
    assert record["num_shots"] == SHOTS
    assert record["shard_shots"] == [3, 2, 2]
    assert record["seed"] == eval_datasets.SEED
    assert record["identity"] == datagen.identity(datagen.describe(cfg.data))
    assert sorted(p.name for p in (path / datagen.SHARD_RECORDS).iterdir()) == [
        f"shard_{k:05d}.json" for k in range(SHARDS)
    ]


def test_a_reader_of_more_shards_than_it_keeps_open_reads_every_entry(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange: one item per shard, more shards than the reader keeps open
    cfg = _cfg(conf, tmp_path, "stream", "job.shard_shots=1")
    path = datagen.drive(cfg, _in_process(cfg))
    max_open = 2
    # Act
    with LmdbDataset(path, max_open_shards=max_open) as dataset:
        obs = [dataset[i][1].obs for i in range(len(dataset))]
        held = dataset.open_shards
    # Assert
    assert len(json.loads((path / "meta.json").read_text())["shard_sizes"]) == SHOTS
    assert held == max_open
    assert len(obs) == SHOTS
    assert all(
        o.shape == (1, eval_datasets.window_context(eval_datasets.LOSSY).code.k)
        for o in obs
    )


def test_a_group_of_shards_is_sampled_in_one_process_per_shard(
    conf: Path, reference: dict[str, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    path = tmp_path / "steane" / "stream"
    failed: list[int] = []

    def first_two(shards: Sequence[datagen.Shard]) -> list[int]:
        failed.extend(datagen.sample_group(cfg, shards[:2], processes=2))
        return [s.shard_id for s in shards[2:]]

    # Act
    with pytest.raises(RuntimeError, match=r"\[2\]"):
        datagen.drive(cfg, first_two)
    # Assert
    assert failed == []
    assert sorted(p.name for p in path.glob("*.mdb")) == [
        "data_00000.mdb",
        "data_00001.mdb",
    ]
    calls: list[int] = []
    datagen.drive(cfg, _in_process(cfg, calls=calls))
    assert calls == [2]
    _assert_same_dataset(path, reference["stream"])


def test_a_shard_that_raises_in_its_group_is_named_and_the_others_finish(
    conf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: processes=1 runs here, where the patch reaches
    cfg = _cfg(conf, tmp_path)
    shards = datagen.plan(cfg, datagen.describe(cfg.data)).shards()
    real = datagen.sample_shard

    def flaky(cfg: DictConfig, shard: datagen.Shard) -> dict[str, int]:
        if shard.shard_id == 0:
            raise RuntimeError("out of memory")
        return real(cfg, shard)

    monkeypatch.setattr(datagen, "sample_shard", flaky)
    # Act
    failed = datagen.sample_group(cfg, shards, processes=1)
    # Assert
    assert failed == [0]
    path = tmp_path / "steane" / "stream"
    assert sorted(p.name for p in path.glob("*.mdb")) == [
        "data_00001.mdb",
        "data_00002.mdb",
    ]


def test_groups_cut_the_shards_into_runs_of_at_most_size() -> None:
    shards = [datagen.Shard(k, 1, k) for k in range(5)]
    groups = datagen.groups(shards, 2)
    assert [[s.shard_id for s in g] for g in groups] == [[0, 1], [2, 3], [4]]


def test_drive_commits_the_plan_before_sampling_and_reloads_before_the_meta(
    conf: Path, tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(conf, tmp_path)
    events: list[str] = []
    inner = _in_process(cfg)

    def sample(shards: Sequence[datagen.Shard]) -> list[int]:
        events.append("sample")
        return inner(shards)

    # Act
    datagen.drive(
        cfg,
        sample,
        reload=lambda: events.append("reload"),
        commit=lambda: events.append("commit"),
    )
    # Assert
    assert events == ["commit", "sample", "reload", "commit"]
