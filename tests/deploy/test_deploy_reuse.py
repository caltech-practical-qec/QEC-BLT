"""
`deploy.reuse` and `deploy.keys.entry_keys`: a full-shot eval takes the leading
entries of its cascade from a finished sibling run and decodes only the shots
they rejected (fake decoders on the tiny Steane dataset, CPU).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from deploy_conf import composed, eval_datasets, write_steane_conf, write_steane_data
from deploy_fakes import install
from omegaconf import DictConfig
from qec_atom.experiment import FullShotContext

from decoder_eval.acceptance import ACCEPTANCE, read_acceptance
from decoder_eval.results import read_shard
from deploy import build, jobs, keys, reuse
from deploy import main as deploy_main

ITEMS = 12
GIT: jobs.GitRecord = {
    "repository": "a" * 40,
    "repository_dirty": False,
    "qec_atom": "b" * 40,
}
#: cascade name -> (seed, accept rate) of its entries; `lead`, `follow`, `long`
#: and `same` start alike
CASCADES = {
    "lead": [(1, 0.5), (2, 0.4), (3, 0.5), (4, 0.9)],
    "follow": [(1, 0.5), (2, 0.4), (7, 0.5), (8, 0.9)],
    "long": [(1, 0.5), (2, 0.4), (3, 0.5), (9, 0.5), (8, 0.9)],
    "same": [(1, 0.5), (2, 0.4), (3, 0.5), (4, 0.9)],
    "other": [(5, 0.5), (2, 0.4), (3, 0.5)],
}
OUTCOME = ("ler", "post_selected", "unaccepted_streams", "silently_wrong_streams")
FROM_SUBMODULE = {"from_submodule": True}


@pytest.fixture(autouse=True)
def _qec_atom_from_the_submodule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report `qec_atom` as imported from the submodule, which reuse requires."""
    monkeypatch.setattr(jobs, "qec_atom_import", lambda root: dict(FROM_SUBMODULE))


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A data root with the tiny datasets, and a config dir with `CASCADES`."""
    root = tmp_path_factory.mktemp("reuse_site")
    data_root, conf = root / "data", root / "conf"
    for shape in ("stream", "full_shot"):
        write_steane_data(data_root, shape)
        write_steane_conf(conf, data_root, shape)
    _write_cascades(conf)
    return data_root, conf


def _write_cascades(conf: Path) -> None:
    """`CASCADES` as cascade configs under `conf`."""
    for name, entries in CASCADES.items():
        specs = [
            {
                "_target_": "deploy_fakes.shot_entries",
                "name": f"{name}{i}",
                "seed": seed,
                "rate": rate,
                "batch_size": 4,
            }
            for i, (seed, rate) in enumerate(entries)
        ]
        body = {"shape": "full_shot", "entries": specs}
        (conf / "cascade" / f"{name}.yaml").write_text(yaml.safe_dump(body))


def _cfg(site: tuple[Path, Path], cascade: str, *more: str) -> DictConfig:
    data_root, conf = site
    shape = "stream" if cascade == "fake_stream" else "full_shot"
    return composed(
        [
            f"data=steane_{shape}",
            f"cascade={cascade}",
            f"data_root={data_root}",
            "device.budget=false",
            "job.progress=false",
            "profile.enabled=false",
            f"job.num_eval={ITEMS}",
            "job.reuse=true",
            *more,
        ],
        conf,
    )


def _launch(
    cfg: DictConfig, run_dir: Path, world: int = 1, git: jobs.GitRecord = GIT
) -> dict[str, object]:
    """What a launcher does: look up, size, write the provenance, run the ranks."""
    source = reuse.find(cfg, run_dir, git)
    if source is not None:
        cfg, world = reuse.sized(cfg, source, world)
    jobs.write_provenance(cfg, run_dir, git)
    summary = None
    for rank in range(world):
        summary = jobs.eval_rank(cfg, rank, world, run_dir)
    assert summary is not None
    return summary


def _decoded(run_dir: Path) -> list[int]:
    """The items the run's shards hold per-item arrays of."""
    shards = [read_shard(path) for path in sorted(run_dir.glob("shard_*.npz"))]
    return sorted(int(i) for shard in shards for i in shard.index)


def _edit_provenance(run_dir: Path, path: list[str], value: object) -> None:
    file = run_dir / jobs.PROVENANCE
    record = json.loads(file.read_text())
    node = record
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    file.write_text(json.dumps(record))


def test_a_follower_decodes_only_what_the_shared_prefix_rejected(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "group" / "lead")
    alone = _launch(_cfg(site, "follow"), tmp_path / "apart" / "follow")
    # Act
    summary = _launch(_cfg(site, "follow"), tmp_path / "group" / "follow")
    # Assert
    record = read_acceptance(tmp_path / "group" / "lead" / ACCEPTANCE)
    rejected = record.fallback_index[
        (record.fallback_entry >= 2) | (record.fallback_entry < 0)
    ]
    assert 0 < len(rejected) < ITEMS
    assert _decoded(tmp_path / "group" / "follow") == rejected.tolist()
    assert summary["reused_items"] == ITEMS - len(rejected)
    for key in OUTCOME:
        assert summary[key] == alone[key], key
    for name in ("failed_shots.npz", ACCEPTANCE):
        assert (tmp_path / "group" / "follow" / name).read_bytes() == (
            tmp_path / "apart" / "follow" / name
        ).read_bytes()
    chosen = json.loads((tmp_path / "group" / "follow" / jobs.PROVENANCE).read_text())
    assert chosen["config"]["reused"] == {
        "source": str(tmp_path / "group" / "lead"),
        "prefix": 2,
    }
    assert alone["reused_items"] == 0


def test_the_prefix_stops_one_entry_short_of_the_followers_cascade(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: `same` is `lead` under other names
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    # Act
    source = reuse.find(_cfg(site, "same"), tmp_path / "same", GIT)
    summary = _launch(_cfg(site, "same"), tmp_path / "same")
    # Assert
    assert source is not None and source.prefix == len(CASCADES["same"]) - 1
    lead = json.loads((tmp_path / "lead" / "summary.json").read_text())
    for key in OUTCOME:
        assert summary[key] == lead[key], key


def test_the_longest_prefix_wins_and_a_tie_goes_to_the_first_name(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: `long` shares 3 entries with `lead` and `same`, 2 with `follow`
    for name in ("follow", "lead", "same"):
        _launch(_cfg(site, name, "job.reuse=false"), tmp_path / name)
    # Act
    source = reuse.find(_cfg(site, "long"), tmp_path / "long", GIT)
    # Assert
    assert source is not None
    assert (source.run_dir, source.prefix) == (str(tmp_path / "lead"), 3)
    record = read_acceptance(tmp_path / "lead" / ACCEPTANCE)
    assert source.rejected == record.rejected(3)


def test_a_cascade_with_another_first_entry_reuses_nothing(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "other"), tmp_path / "other", GIT) is None


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["git", "repository"], "c" * 40),
        (["git", "qec_atom"], "c" * 40),
        (["git", "repository_dirty"], True),
        (["config", "job", "num_eval"], ITEMS - 1),
        (["config", "job", "eval_start"], 1),
        (["config", "data", "seed"], 1),
        (["config", "data_root"], "/elsewhere"),
        (["dataset_meta_sha256"], "0" * 64),
        (["qec_atom_import"], {"from_submodule": False, "path": "/elsewhere/qec_atom"}),
        (["entry_keys"], []),
    ],
)
def test_a_run_of_another_commit_dataset_or_dirty_tree_is_not_reused(
    site: tuple[Path, Path], tmp_path: Path, path: list[str], value: object
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is not None
    # Act
    _edit_provenance(tmp_path / "lead", path, value)
    # Assert
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is None


@pytest.mark.parametrize(
    ("path", "value"),
    [
        # the source's items start past the follower's first, which its
        # acceptance record would hold nothing for
        (["config", "job", "eval_start"], 4),
        (["config", "cascade", "shape"], "stream"),
    ],
)
def test_a_run_from_another_first_item_or_of_another_shape_is_not_reused(
    site: tuple[Path, Path], tmp_path: Path, path: list[str], value: object
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is not None
    # Act
    _edit_provenance(tmp_path / "lead", path, value)
    # Assert
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is None


def test_a_follower_starting_past_the_source_s_first_item_reuses_nothing(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: both runs stop at item ITEMS; the follower starts at item 4
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    later = _cfg(site, "follow", "job.eval_start=4")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is not None
    # Act
    source = reuse.find(later, tmp_path / "follow", GIT)
    # Assert
    assert source is None


@pytest.mark.parametrize("missing", ["summary.json", ACCEPTANCE, jobs.PROVENANCE])
def test_an_unfinished_run_is_not_reused(
    site: tuple[Path, Path], tmp_path: Path, missing: str
) -> None:
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    (tmp_path / "lead" / missing).unlink()
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is None


@pytest.mark.parametrize(
    "git",
    [
        GIT | {"repository_dirty": True},
        GIT | {"repository": None},
        GIT | {"repository_dirty": None},
    ],
)
def test_a_dirty_or_unrecorded_tree_reuses_nothing(
    site: tuple[Path, Path], tmp_path: Path, git: jobs.GitRecord
) -> None:
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", git) is None


def test_reuse_is_off_by_default_and_for_streams_and_other_jobs(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    run_dir = tmp_path / "follow"
    assert composed([]).job.reuse is False
    assert reuse.find(_cfg(site, "follow", "job.reuse=false"), run_dir, GIT) is None
    assert reuse.find(_cfg(site, "fake_stream"), run_dir, GIT) is None
    latency = composed(["job=latency", "cascade=ml_only_full_shot_lossy"])
    assert reuse.find(latency, run_dir, GIT) is None


def test_an_attempt_that_wrote_shards_keeps_its_first_choice(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange: `follow` first ran with no finished sibling, `long` with `lead`
    _launch(_cfg(site, "follow"), tmp_path / "follow")
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    _launch(_cfg(site, "long"), tmp_path / "long")
    _launch(_cfg(site, "same", "job.reuse=false"), tmp_path / "a_same")
    # Act
    kept_none = reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT)
    kept = reuse.find(_cfg(site, "long"), tmp_path / "long", GIT)
    fresh = reuse.find(_cfg(site, "follow"), tmp_path / "follow_again", GIT)
    # Assert: `a_same` ties with `lead` and sorts first, but `long` chose `lead`;
    # a new attempt of `follow` would take the finished `follow`
    assert kept_none is None
    assert kept is not None and kept.run_dir == str(tmp_path / "lead")
    assert fresh is not None
    assert (fresh.run_dir, fresh.prefix) == (str(tmp_path / "follow"), 3)


@pytest.mark.parametrize(
    ("rejected", "world", "part_items", "ranks", "scaled"),
    [
        (3, 8, 2, 2, 8),
        (1, 8, 5, 1, 60),
        (ITEMS, 4, 3, 4, 3),
        (0, 4, 3, 1, ITEMS),
        (3, 8, None, 2, None),
    ],
)
def test_ranks_and_parts_scale_with_the_share_left_to_decode(
    site: tuple[Path, Path],
    rejected: int,
    world: int,
    part_items: int | None,
    ranks: int,
    scaled: int | None,
) -> None:
    # Arrange
    cfg = _cfg(site, "follow", f"job.part_items={part_items or 'null'}")
    source = reuse.Source("/runs/lead", 2, rejected)
    # Act
    new, new_world = reuse.sized(cfg, source, world)
    # Assert
    assert new_world == ranks
    assert new.job.part_items == scaled
    assert new.reused == {"source": "/runs/lead", "prefix": 2}
    assert cfg.reused is None and cfg.job.part_items == part_items


def test_a_follower_takes_the_ranks_the_job_names_for_a_reusing_run(
    site: tuple[Path, Path],
) -> None:
    # Arrange: BP on the rejected shots costs far more than their share of the
    # shots says, so a launcher that knows the cost names the ranks
    cfg = _cfg(site, "follow", "job.part_items=4", "job.reuse_containers=3")
    source = reuse.Source("/runs/lead", 2, 2)
    # Act
    new, new_world = reuse.sized(cfg, source, 8)
    # Assert: the parts still scale with the share
    assert new_world == 3
    assert new.job.part_items == 4 * jobs.num_items(cfg) // 2


def test_a_follower_in_parts_resumes_from_its_written_parts(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: two ranks, parts of 2 items before scaling; rank 0 alone first
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    whole = _launch(_cfg(site, "follow"), tmp_path / "whole")
    cfg = _cfg(site, "follow", "job.part_items=1")
    run_dir = tmp_path / "follow"
    source = reuse.find(cfg, run_dir, GIT)
    assert source is not None
    sized, _ = reuse.sized(cfg, source, 1)
    jobs.write_provenance(sized, run_dir, GIT)
    assert jobs.eval_rank(sized, 0, 2, run_dir) is None
    first = {p.name: p.read_bytes() for p in run_dir.glob("shard_*.npz")}
    # Act: the relaunch looks up again, then runs both ranks
    again = reuse.find(cfg, run_dir, GIT)
    assert again == source
    summary = None
    for rank in range(2):
        summary = jobs.eval_rank(sized, rank, 2, run_dir)
    # Assert: rank 0's shards were kept, and the result is the one-part result
    assert summary is not None
    assert len(first) > 1
    assert all((run_dir / name).read_bytes() == blob for name, blob in first.items())
    for key in OUTCOME:
        assert summary[key] == whole[key], key
    assert (run_dir / ACCEPTANCE).read_bytes() == (
        tmp_path / "whole" / ACCEPTANCE
    ).read_bytes()


def test_the_prefix_decoders_are_never_loaded(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    built: list[list[object]] = []
    cascade = build.cascade

    def recording(cfg: DictConfig, context: object) -> list[object]:
        built.append(cascade(cfg, context))  # type: ignore[arg-type]
        return built[-1]

    monkeypatch.setattr(jobs.build, "cascade", recording)
    # Act
    _launch(_cfg(site, "follow"), tmp_path / "follow")
    # Assert
    (entries,) = built
    loads = [entry.decoder.loads for entry in entries]  # type: ignore[attr-defined]
    assert loads[:2] == [0, 0] and all(n == 1 for n in loads[2:])


def test_the_local_launcher_looks_up_a_run_to_reuse(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: a clean checkout
    monkeypatch.setattr(jobs, "read_git", lambda root: dict(GIT))
    lead, follow = tmp_path / "lead", tmp_path / "follow"
    assert deploy_main.launch_local(_cfg(site, "lead"), lead) == 0
    # Act
    code = deploy_main.launch_local(_cfg(site, "follow"), follow)
    # Assert
    assert code == 0
    summary = json.loads((follow / "summary.json").read_text())
    record = json.loads((follow / jobs.PROVENANCE).read_text())
    assert 0 < summary["reused_items"] < ITEMS
    assert record["config"]["reused"] == {"source": str(lead), "prefix": 2}
    assert record["git"]["source"] == "checkout"
    assert json.loads((lead / "summary.json").read_text())["reused_items"] == 0


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)


@pytest.fixture(scope="module")
def shot_context() -> FullShotContext:
    """A full-shot context to build cascades of fake decoders on."""
    return eval_datasets.full_shot_context(eval_datasets.LOSSY)


def _keys(cascade: str, *more: str) -> list[object]:
    data = "data=gross144_prod_onebit4_r12_dep1e-3_lossy_X"
    return keys.entry_keys(composed([f"cascade={cascade}", data, *more]))


@pytest.mark.usefixtures("fakes")
def test_the_shipped_full_shot_cascades_share_the_keys_of_their_common_entries() -> (
    None
):
    # Act
    short, long = (
        _keys("ml5_relay1ms_ml_full_shot_lossy"),
        _keys("ml5_relay8ms_ml_full_shot_lossy"),
    )
    ml_only = _keys("ml_only_full_shot_lossy")
    bp_first = _keys("bp_relay8ms_ml_full_shot_lossy")
    # Assert: one key per entry; ML5, then the config's 6 or 9 stages, then
    # the final ML
    assert (len(short), len(long), len(ml_only), len(bp_first)) == (8, 11, 2, 10)
    # the ML entries are shared, the first and the final
    assert short[0] == long[0] == ml_only[0]
    assert short[7] == long[10] == ml_only[1] != short[0]
    # a relay stage's key names its config: two depths share no BP entry
    assert not [key for key in short[1:7] if key in long[1:10]]
    # BP first runs the 8 ms config's stages under the keys ML first gives them
    assert bp_first[:9] == long[1:10] and bp_first[9] == long[10]
    assert json.loads(json.dumps(long)) == long


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize(
    "override",
    [
        "cascade.entries.0.accept_margin=4.0",
        "cascade.entries.0.batch_size=256",
        "+cascade.entries.0.runtime={compile_mode:null}",
        "data=gross144_prod_onebit4_r12_dep1e-3_lossy_Z",
    ],
)
def test_an_ml_key_holds_the_margin_the_width_the_runtime_and_the_config_name(
    override: str,
) -> None:
    base = _keys("ml5_relay1ms_ml_full_shot_lossy")
    changed = _keys("ml5_relay1ms_ml_full_shot_lossy", override)
    assert changed[0] != base[0]
    assert changed[1:7] == base[1:7]


def _own_ml_files(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The shipped ML configs copied under `root`, each naming `root`'s own small
    checkpoint and gauge files, with `deploy.build` reading them from there.
    """
    configs = root / "configs"
    configs.mkdir()
    for path in build.ML_CONFIG_DIR.glob("*.json"):
        raw = json.loads(path.read_text())
        raw["checkpoint"] = "checkpoint.pt"
        if raw.get("readout_gauge_fixing") is not None:
            raw["readout_gauge_fixing"] = "gauge.npz"
        (configs / path.name).write_text(json.dumps(raw))
    (root / "checkpoint.pt").write_bytes(b"weights")
    (root / "gauge.npz").write_bytes(b"gauge")
    monkeypatch.setattr(build, "ML_CONFIG_DIR", configs)
    monkeypatch.setattr(build, "REPO_ROOT", root)


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("changed", ["checkpoint", "gauge", "config"])
def test_an_ml_key_changes_with_the_content_of_its_config_checkpoint_and_gauge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    # Arrange: one config name, its three files under a root of their own
    _own_ml_files(tmp_path, monkeypatch)
    base = _keys("ml5_relay1ms_ml_full_shot_lossy")
    config = tmp_path / "configs" / f"{base[0]['config']}.json"
    # Act: a file changes, its name and every path stay
    if changed == "config":
        raw = json.loads(config.read_text())
        raw["model"]["num_layers"] += 1
        config.write_text(json.dumps(raw))
    else:
        file = {"checkpoint": "checkpoint.pt", "gauge": "gauge.npz"}[changed]
        (tmp_path / file).write_bytes(b"other bytes")
    found = _keys("ml5_relay1ms_ml_full_shot_lossy")
    # Assert: both ML entries' keys change, no BP entry's does
    assert found[0]["config"] == base[0]["config"]
    assert found[0] != base[0] and found[7] != base[7]
    assert found[1:7] == base[1:7]


FULL_SHOT_CASCADES = sorted(
    path.stem
    for path in (build.REPO_ROOT / "deploy" / "conf" / "cascade").glob("*.yaml")
    if yaml.safe_load(path.read_text())["shape"] == "full_shot"
)


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("auto", [False, True], ids=["as_shipped", "margins_auto"])
@pytest.mark.parametrize("cascade", FULL_SHOT_CASCADES)
def test_an_ml_key_holds_the_margin_its_built_decoder_accepts_at(
    shot_context: FullShotContext,
    monkeypatch: pytest.MonkeyPatch,
    cascade: str,
    auto: bool,
) -> None:
    # Arrange: the checkpoints' hashes do not decide a margin
    monkeypatch.setattr(build, "_sha256", lambda path: f"sha256 of {path.name}")
    specs = composed([f"cascade={cascade}"]).cascade.entries
    ml = [i for i, spec in enumerate(specs) if spec._target_.endswith(".ml_stage")]
    margins = [f"++cascade.entries.{i}.accept_margin=auto" for i in ml] if auto else []
    cfg = composed(
        [
            f"cascade={cascade}",
            "data=gross144_prod_onebit4_r12_dep1e-3_lossy_X",
            *margins,
        ]
    )
    # Act
    found = keys.entry_keys(cfg)
    entries = build.cascade(cfg, shot_context)
    # Assert
    assert len(found) == len(entries)
    pairs = [
        (key["accept_margin"], entry.decoder.config.accept_margin)  # type: ignore[attr-defined]
        for key, entry in zip(found, entries, strict=True)
        if "accept_margin" in key
    ]
    assert len(pairs) == len(ml) > 0
    assert [key for key, _ in pairs] == [built for _, built in pairs]


def test_a_key_of_a_builder_of_another_module_is_its_spec_without_the_name(
    site: tuple[Path, Path],
) -> None:
    found = keys.entry_keys(_cfg(site, "lead"))
    assert found[0] == {
        "_target_": "deploy_fakes.shot_entries",
        "seed": 1,
        "rate": 0.5,
        "batch_size": 4,
    }
    assert found[:2] == keys.entry_keys(_cfg(site, "follow"))[:2]


def test_a_reused_run_reads_no_shot_the_prefix_accepted(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    read: list[int] = []
    shot_targets = jobs.run_full_shot_parts.__globals__["shot_targets"]

    def recording(dataset: object, ids: np.ndarray) -> np.ndarray:
        read.extend(int(i) for i in ids)
        return shot_targets(dataset, ids)  # type: ignore[no-any-return]

    monkeypatch.setitem(jobs.run_full_shot_parts.__globals__, "shot_targets", recording)
    # Act
    _launch(_cfg(site, "follow"), tmp_path / "follow")
    # Assert
    assert sorted(read) == _decoded(tmp_path / "follow")
    assert len(read) < ITEMS


def test_a_dataset_sampled_again_with_another_split_is_another_dataset(
    tmp_path: Path,
) -> None:
    # Arrange: a lead on a dataset in two shards
    data_root, conf = tmp_path / "data", tmp_path / "conf"
    write_steane_data(data_root, "full_shot")
    write_steane_conf(conf, data_root, "full_shot")
    _write_cascades(conf)
    site = (data_root, conf)
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is not None
    path = jobs.dataset_path(_cfg(site, "follow"))
    meta = json.loads((path / "meta.json").read_text())
    # Act: the same path, seed and size, in three shards. They are sampled
    # beside the dataset and moved into its place: a shard of the old dataset
    # can still be open in this process, and the writer's workers inherit it.
    beside = tmp_path / "again"
    jobs.save_precomputed_dataset(
        build.context(_cfg(site, "follow").data).circuit,
        path.name,
        int(meta["num_shots"]),
        beside,
        seed=int(meta["seed"]),
        num_workers=3,
    )
    shutil.rmtree(path)
    shutil.move(beside / path.name, path)
    # Assert: another split, so other shots at an index, and nothing is reused
    again = json.loads((path / "meta.json").read_text())
    assert again["seed"] == meta["seed"]
    assert again["shard_sizes"] != meta["shard_sizes"]
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is None


def test_a_host_that_imports_qec_atom_from_elsewhere_reuses_nothing(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _launch(_cfg(site, "lead"), tmp_path / "lead")
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is not None
    # Act: the sha in the git record no longer describes the import
    elsewhere = {"from_submodule": False, "path": "/elsewhere/qec_atom"}
    monkeypatch.setattr(jobs, "qec_atom_import", lambda root: elsewhere)
    # Assert
    assert reuse.find(_cfg(site, "follow"), tmp_path / "follow", GIT) is None


def test_the_provenance_of_a_run_holds_the_dataset_it_read(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    cfg = _cfg(site, "lead")
    meta = jobs.dataset_path(cfg) / "meta.json"
    # Act
    _launch(cfg, tmp_path / "lead")
    # Assert
    record = json.loads((tmp_path / "lead" / jobs.PROVENANCE).read_text())
    assert (
        record["dataset_meta_sha256"] == hashlib.sha256(meta.read_bytes()).hexdigest()
    )
