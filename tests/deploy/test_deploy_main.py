"""
`deploy.main`: the local launcher end to end through the real entry point, rank
subprocesses, and the Modal launcher's refusal without a person at a terminal.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from deploy_conf import ROOT, composed, write_steane_conf, write_steane_data

from deploy import main as deploy_main
from deploy.checkpoints import Action, CheckpointFile

PYTHONPATH = os.pathsep.join(
    str(ROOT / p) for p in ("src", ".", "tests/deploy", "tests/decoder_eval")
)
MODAL_ARGS = [
    "launcher=modal",
    "data=gross144_onebit4_r1000_lossy_Z",
    "cascade=ml5_relay1ms_ml_window_lossy",
]
GIT = {"repository": "a" * 40, "repository_dirty": False, "qec_atom": "b" * 40}
#: a short sampling interval, so the tiny runs take several samples
INTERVAL = "profile.interval_s=0.05"
_HOST_GIT = deploy_main.jobs.read_git(ROOT)
#: a test of the host's own git record, which a copy of the tree without a
#: checkout of its own (a source archive) does not have
needs_git_record = pytest.mark.skipif(
    _HOST_GIT["repository"] is None or _HOST_GIT["qec_atom"] is None,
    reason="the tree is not a git checkout of its own with its QEC-Atom submodule",
)


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("site")
    data_root, conf = root / "data", root / "conf"
    write_steane_data(data_root, "stream")
    write_steane_conf(conf, data_root, "stream")
    return data_root, conf


def _main(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """`python -m deploy.main args` with no terminal on stdin."""
    return subprocess.run(
        [sys.executable, "-m", "deploy.main", *args],
        cwd=cwd,
        env=os.environ | {"PYTHONPATH": PYTHONPATH},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _steane_args(site: tuple[Path, Path], run_dir: Path, *more: str) -> list[str]:
    data_root, conf = site
    return [
        "data=steane_stream",
        "cascade=fake_stream",
        f"data_root={data_root}",
        "device.budget=false",
        "job.progress=false",
        f"hydra.searchpath=[file://{conf}]",
        f"hydra.run.dir={run_dir}",
        *more,
    ]


@pytest.mark.slow
def test_eval_on_two_ranks_through_the_entry_point_writes_shards_summary_and_provenance(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    run_dir = tmp_path / "run"
    # Act
    done = _main(_steane_args(site, run_dir, "job=eval", "launcher.gpus=[0,1]"))
    # Assert
    assert done.returncode == 0, done.stderr
    shards = sorted(p.name for p in run_dir.glob("shard_*.npz"))
    assert shards == [
        "shard_0000_of_0002_part_0000_of_0001.npz",
        "shard_0001_of_0002_part_0000_of_0001.npz",
    ]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert provenance["config"]["launcher"]["gpus"] == [0, 1]
    assert (run_dir / ".hydra" / "config.yaml").is_file()
    assert {p.name for p in run_dir.glob("rank*.log")} == {"rank0.log", "rank1.log"}


@pytest.mark.slow
def test_eval_on_two_ranks_writes_a_resource_profile_per_rank_and_their_merge(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    run_dir = tmp_path / "run"
    # Act
    done = _main(
        _steane_args(site, run_dir, "job=eval", "launcher.gpus=[0,1]", INTERVAL)
    )
    # Assert
    assert done.returncode == 0, done.stderr
    names = sorted(p.name for p in run_dir.glob("resources_*.json"))
    assert names == [
        "resources_0000_of_0002.json",
        "resources_0001_of_0002.json",
        "resources_summary.json",
    ]
    rank = json.loads((run_dir / names[1]).read_text())
    assert rank["meta"]["rank"] == 1 and rank["meta"]["world"] == 2
    assert "proc_cpu_pct" in rank["summary"]
    merged = json.loads((run_dir / "resources_summary.json").read_text())
    assert merged["ranks"] == 2
    assert merged["columns"]["proc_rss_mib"]["ranks"] == 2


def _in_process(
    site: tuple[Path, Path],
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *more: str,
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["deploy.main", *_steane_args(site, run_dir, *more)]
    )
    deploy_main.main()


def test_eval_with_profiling_off_writes_no_resource_file(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_process(site, tmp_path, monkeypatch, "job=eval", "profile.enabled=false")
    assert (tmp_path / "summary.json").is_file()
    assert not list(tmp_path.glob("resources_*"))


def test_latency_writes_no_resource_file_by_default(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_process(
        site,
        tmp_path,
        monkeypatch,
        "job=latency",
        "job.num_eval=2",
        "job.warmup_streams=1",
    )
    assert (tmp_path / "latency.json").is_file()
    assert not list(tmp_path.glob("resources_*"))


def test_latency_with_profiling_on_writes_a_resource_file(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_process(
        site,
        tmp_path,
        monkeypatch,
        "job=latency",
        "job.num_eval=2",
        "job.warmup_streams=1",
        "profile.enabled=true",
        INTERVAL,
    )
    record = json.loads((tmp_path / "resources_0000_of_0001.json").read_text())
    assert record["meta"]["job"] == "latency"


@pytest.mark.slow
def test_latency_through_the_entry_point_writes_latency_json(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    done = _main(
        _steane_args(
            site, run_dir, "job=latency", "job.num_eval=4", "job.warmup_streams=1"
        )
    )
    assert done.returncode == 0, done.stderr
    assert json.loads((run_dir / "latency.json").read_text())["windows"]["count"] > 0


def test_eval_in_process_through_main(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    run_dir = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["deploy.main", *_steane_args(site, run_dir, "job=eval")]
    )
    # Act
    deploy_main.main()
    # Assert
    assert (run_dir / "shard_0000_of_0001_part_0000_of_0001.npz").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "provenance.json").is_file()


def test_the_same_command_with_the_same_run_dir_resumes_from_the_written_parts(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    run_dir = tmp_path / "run"
    args = _steane_args(site, run_dir, "job=eval", "job.part_items=5")
    monkeypatch.setattr(sys, "argv", ["deploy.main", *args])
    deploy_main.main()
    summary = (run_dir / "summary.json").read_bytes()
    (run_dir / "summary.json").unlink()

    def refuse(data: object) -> None:
        raise AssertionError("a finished rank built its context again")

    monkeypatch.setattr(deploy_main.jobs.build, "context", refuse)
    # Act
    deploy_main.main()
    # Assert
    assert len(list(run_dir.glob("shard_0000_of_0001_part_*_of_0003.npz"))) == 3
    assert (run_dir / "summary.json").read_bytes() == summary


def test_rank_commands_give_each_rank_its_rank_and_the_parent_run_dir(
    tmp_path: Path,
) -> None:
    # Act
    commands = deploy_main.rank_commands(
        [
            "job=eval",
            "rank=0",
            "world=1",
            "launcher.gpus=[3,5]",
            "hydra.searchpath=[file:///x]",
        ],
        tmp_path,
        [3, 5],
    )
    # Assert
    assert len(commands) == 2
    second = commands[1]
    assert second[1:3] == ["-m", "deploy.main"]
    assert "rank=1" in second and "world=2" in second and "launcher.gpus=null" in second
    assert "rank=0" not in second and "launcher.gpus=[3,5]" not in second
    assert f"hydra.run.dir={tmp_path}" in second
    assert "hydra.searchpath=[file:///x]" in second


def test_rank_commands_hand_the_reuse_choice_to_every_rank(tmp_path: Path) -> None:
    # Arrange: the parent found a run to reuse and scaled its parts
    cfg = composed(["job.part_items=40"])
    cfg.reused = {"source": str(tmp_path / "a run"), "prefix": 2}
    extra = deploy_main._reuse_overrides(cfg)
    # Act
    commands = deploy_main.rank_commands(
        ["job=eval", "job.part_items=5", "job.reuse=true"], tmp_path, [0, 1], extra
    )
    # Assert: the parent's part_items is replaced, and the overrides compose
    for command in commands:
        assert "job.part_items=5" not in command and "job.part_items=40" in command
        assert "job.reuse=true" in command
    rank_cfg = composed([o for o in commands[0][3:] if not o.startswith("hydra.")])
    assert rank_cfg.reused == {"source": str(tmp_path / "a run"), "prefix": 2}
    assert rank_cfg.job.part_items == 40 and rank_cfg.world == 2
    assert deploy_main._reuse_overrides(composed([])) == []


@needs_git_record
def test_the_modal_launcher_refuses_without_a_terminal(tmp_path: Path) -> None:
    # Act
    done = _main([*MODAL_ARGS, f"hydra.run.dir={tmp_path}"])
    # Assert
    assert done.returncode == deploy_main.REFUSED
    assert "Modal app" in done.stdout
    assert "interactive terminal" in done.stdout + done.stderr
    assert not list(tmp_path.glob("*.json"))


class _Terminal:
    def isatty(self) -> bool:
        return True


def _no_files(cfg: object) -> list[object]:
    return []


def _fake_modal_app(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_files: object = _no_files,
    git: dict[str, object] | None = GIT,
) -> list[tuple[object, Path, object]]:
    """
    Replace `deploy.modal_app` by a stand-in that records `submit` calls, and the
    host's git record by `git` (None: the host's own).
    """
    if git is not None:
        monkeypatch.setattr(deploy_main.jobs, "read_git", lambda root: dict(git))
    calls: list[tuple[object, Path, object]] = []
    module = types.ModuleType("deploy.modal_app")
    module.submit = lambda cfg, run_dir, git: calls.append((cfg, run_dir, git))  # type: ignore[attr-defined]
    module.checkpoint_files = checkpoint_files  # type: ignore[attr-defined]
    module.uploads = []  # type: ignore[attr-defined]
    module.upload_checkpoints = module.uploads.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deploy.modal_app", module)
    import deploy

    monkeypatch.setattr(deploy, "modal_app", module, raising=False)
    return calls


@pytest.mark.parametrize(
    "answer, code, submitted", [("yes", 0, 1), ("y", 1, 0), ("", 1, 0)]
)
def test_the_modal_launcher_submits_only_on_a_typed_yes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    answer: str,
    code: int,
    submitted: int,
) -> None:
    # Arrange
    calls = _fake_modal_app(monkeypatch)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    cfg = composed(MODAL_ARGS)
    # Act
    result = deploy_main.launch(cfg, tmp_path)
    # Assert
    assert result == code
    assert len(calls) == submitted


def test_the_modal_launcher_lists_the_checkpoint_files_before_the_question(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Arrange
    upload = CheckpointFile("a.pt", tmp_path / "a.pt", 4, Action.UPLOAD)
    _fake_modal_app(monkeypatch, lambda cfg: [upload])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    seen: list[str] = []
    monkeypatch.setattr(
        "builtins.input", lambda prompt: seen.append(capsys.readouterr().out) or "no"
    )
    # Act
    deploy_main.launch(composed(MODAL_ARGS), tmp_path)
    # Assert
    assert "a.pt (4 bytes): will be uploaded" in seen[0]


def test_the_modal_launcher_refuses_a_locally_missing_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    def missing(cfg: object) -> list[object]:
        raise FileNotFoundError("checkpoint files missing locally: ['x.pt']")

    calls = _fake_modal_app(monkeypatch, missing)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    # Act
    code = deploy_main.launch(composed(MODAL_ARGS), tmp_path)
    # Assert
    assert code == deploy_main.REFUSED
    assert calls == []
    assert "x.pt" in caplog.text and "not submitted" in caplog.text


def _no_question(prompt: str) -> str:
    raise AssertionError("a confirmed launch must not ask")


@pytest.mark.parametrize(
    "bypass", ["+launcher.yes=true", "+yes=true", "+launcher.confirm=yes"]
)
@pytest.mark.parametrize("terminal", [True, False])
def test_the_modal_launcher_has_no_bypass_but_launcher_confirmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bypass: str, terminal: bool
) -> None:
    # Arrange: pytest's stdin is no terminal
    calls = _fake_modal_app(monkeypatch)
    if terminal:
        monkeypatch.setattr(sys, "stdin", _Terminal())
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "no")
    # Act
    code = deploy_main.launch(composed([*MODAL_ARGS, bypass]), tmp_path)
    # Assert: at a terminal the question is asked, without one the launch refuses
    assert calls == []
    if terminal:
        assert (code, asked) == (deploy_main.FAILED, ["Type yes to submit: "])
    else:
        assert (code, asked) == (deploy_main.REFUSED, [])


def test_launcher_confirmed_is_false_by_default() -> None:
    assert composed(MODAL_ARGS).launcher.confirmed is False


def test_a_confirmed_modal_launch_submits_without_a_terminal_or_a_question(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Arrange: pytest's stdin is no terminal
    upload = CheckpointFile("a.pt", tmp_path / "a.pt", 4, Action.UPLOAD)
    calls = _fake_modal_app(monkeypatch, lambda cfg: [upload])
    monkeypatch.setattr("builtins.input", _no_question)
    cfg = composed([*MODAL_ARGS, "launcher.confirmed=true"])
    # Act
    code = deploy_main.launch(cfg, tmp_path)
    # Assert
    assert code == 0
    assert len(calls) == 1
    out = capsys.readouterr().out
    assert "Modal app" in out and "a.pt (4 bytes): will be uploaded" in out


def test_a_confirmed_modal_launch_still_refuses_a_locally_missing_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing(cfg: object) -> list[object]:
        raise FileNotFoundError("checkpoint files missing locally: ['x.pt']")

    calls = _fake_modal_app(monkeypatch, missing)
    cfg = composed([*MODAL_ARGS, "launcher.confirmed=true"])
    assert deploy_main.launch(cfg, tmp_path) == deploy_main.REFUSED
    assert calls == []


UPLOAD_ARGS = [*MODAL_ARGS, "job=upload"]


@pytest.mark.parametrize(
    "answer, code, uploaded", [("yes", 0, 1), ("no", deploy_main.FAILED, 0)]
)
def test_job_upload_uploads_the_listed_files_on_a_yes_and_submits_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    answer: str,
    code: int,
    uploaded: int,
) -> None:
    # Arrange
    upload = CheckpointFile("a.pt", tmp_path / "a.pt", 4, Action.UPLOAD)
    calls = _fake_modal_app(monkeypatch, lambda cfg: [upload])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    # Act
    result = deploy_main.launch(composed(UPLOAD_ARGS), tmp_path)
    # Assert
    assert result == code
    assert calls == []
    assert sys.modules["deploy.modal_app"].uploads == [[upload]] * uploaded  # type: ignore[attr-defined]
    out = capsys.readouterr().out
    assert "job upload" in out and "starts no container" in out
    assert "a.pt (4 bytes): will be uploaded" in out


def test_job_upload_needs_a_terminal_unless_confirmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    _fake_modal_app(monkeypatch)
    monkeypatch.setattr("builtins.input", _no_question)
    # Act
    refused = deploy_main.launch(composed(UPLOAD_ARGS), tmp_path)
    confirmed = deploy_main.launch(
        composed([*UPLOAD_ARGS, "launcher.confirmed=true"]), tmp_path
    )
    # Assert
    assert refused == deploy_main.REFUSED
    assert confirmed == 0
    assert sys.modules["deploy.modal_app"].uploads == [[]]  # type: ignore[attr-defined]


def test_job_upload_on_the_local_launcher_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code = deploy_main.launch(composed(["job=upload"]), tmp_path)
    assert code == deploy_main.REFUSED
    assert "job=upload" in caplog.text and "launcher=modal" in caplog.text
    assert not list(tmp_path.iterdir())


@pytest.fixture
def small_entries(monkeypatch: pytest.MonkeyPatch) -> int:
    """`deploy.datagen.describe` with 10-byte entries and no context build."""
    from deploy import datagen

    layout = datagen.Layout("circuit", True, "tableau", 8, 8, 1, 10)
    monkeypatch.setattr(datagen, "describe", lambda data: layout)
    return layout.entry_size


def test_the_modal_plan_names_function_gpu_containers_and_items(
    tmp_path: Path, small_entries: int
) -> None:
    eval_plan = deploy_main.modal_plan(
        composed([*MODAL_ARGS, "job.num_eval=100"]), tmp_path, GIT
    )
    gen_plan = deploy_main.modal_plan(
        composed([*MODAL_ARGS, "job=datagen"]), tmp_path, GIT
    )
    assert "GPU H100, 8 containers" in eval_plan and "100 items" in eval_plan
    assert "function datagen (driver) maps datagen_shards" in gen_plan
    assert "4096 items" in gen_plan


@pytest.mark.parametrize("job", ["eval", "datagen"])
def test_the_modal_plan_names_the_data_volume(
    tmp_path: Path, small_entries: int, job: str
) -> None:
    # Arrange
    cfg = composed([*MODAL_ARGS, f"job={job}", "launcher.data_volume=eval-data"])
    # Act
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    # Assert
    assert f"data {cfg.data.path} on the Volume eval-data: 4096 items" in plan


def test_the_datagen_plan_states_shards_workers_size_and_worst_case_cpu_hours(
    tmp_path: Path, small_entries: int
) -> None:
    # Arrange
    from qec_atom.data.lmdb_writer import estimate_bytes_per_entry

    cfg = composed([*MODAL_ARGS, "job=datagen", "data.num_shots=100000"])
    # Act
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    # Assert
    disk = 100000 * estimate_bytes_per_entry(small_entries)
    assert "276 shards of at most 363 streams" in plan
    assert "9 worker containers of 32 CPUs and 32768 MiB" in plan
    assert "at most 9 at once (launcher.datagen_containers 64), 288 CPUs" in plan
    assert f"{disk / 1e9:.3g} GB on disk" in plan
    assert "worst case 9 containers x 32 CPUs x 24 h x (1 + 3 retries)" in plan
    assert "= 27648 CPU-hours" in plan


def test_the_modal_plan_shows_the_timeout_and_the_worst_case_gpu_hours(
    tmp_path: Path, small_entries: int
) -> None:
    cfg = composed([*MODAL_ARGS, "launcher.timeout_s=7200", "launcher.gpu=H200"])
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    gen_plan = deploy_main.modal_plan(
        composed([*MODAL_ARGS, "job=datagen", "launcher.timeout_s=7200"]),
        tmp_path,
        GIT,
    )
    assert "timeout 7200 s (2 h) per container" in plan
    assert (
        "worst case 8 containers x 2 h x (1 + 3 retries) = 64 GPU-hours of H200" in plan
    )
    assert "timeout 7200 s (2 h)" in gen_plan and "GPU-hours" not in gen_plan


@pytest.mark.parametrize(
    ("more", "expected"),
    [
        (["launcher.retries=0"], "does not retry"),
        (["job.part_items=64"], "parts of 64 items"),
        ([], "one part"),
        (["launcher.checkpoint_s=90"], "checkpoint saved every 90 s"),
        (["launcher.checkpoint_s=inf"], "checkpoint saved every inf s"),
    ],
)
def test_the_modal_plan_says_how_a_rank_resumes(
    tmp_path: Path, more: list[str], expected: str
) -> None:
    plan = deploy_main.modal_plan(composed([*MODAL_ARGS, *more]), tmp_path, GIT)
    assert "resumes from its written parts" in plan
    assert expected in plan


def test_the_modal_plan_says_when_a_finished_run_may_be_reused(tmp_path: Path) -> None:
    plain = deploy_main.modal_plan(composed(MODAL_ARGS), tmp_path, GIT)
    reusing = deploy_main.modal_plan(
        composed([*MODAL_ARGS, "job.reuse=true"]), tmp_path, GIT
    )
    assert "job.reuse" not in plain
    assert "job.reuse" in reusing and "fewer containers" in reusing


def test_the_modal_plan_shows_both_shas_and_warns_of_a_dirty_tree(
    tmp_path: Path,
) -> None:
    # Arrange
    cfg = composed(MODAL_ARGS)
    # Act
    clean = deploy_main.modal_plan(cfg, tmp_path, GIT)
    dirty = deploy_main.modal_plan(cfg, tmp_path, GIT | {"repository_dirty": True})
    # Assert
    for plan in (clean, dirty):
        assert "a" * 40 in plan and "b" * 40 in plan
    assert "clean" in clean and "DIRTY" not in clean
    assert "DIRTY" in dirty and "uncommitted changes" in dirty


@needs_git_record
def test_the_modal_launcher_passes_the_host_git_record_to_submit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    calls = _fake_modal_app(monkeypatch, git=None)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    # Act
    deploy_main.launch(composed(MODAL_ARGS), tmp_path)
    # Assert
    ((_, _, git),) = calls
    assert git == deploy_main.jobs.read_git(ROOT)
    assert len(git["repository"]) == 40 and len(git["qec_atom"]) == 40


def test_the_modal_launcher_refuses_without_a_git_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    calls = _fake_modal_app(monkeypatch, git=None)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    monkeypatch.setattr(deploy_main.jobs, "_git", lambda *args: None)
    # Act
    code = deploy_main.launch(composed(MODAL_ARGS), tmp_path)
    # Assert
    assert code == deploy_main.REFUSED
    assert calls == []
    assert "no git record" in caplog.text and "not submitted" in caplog.text
    assert "Modal app" not in capsys.readouterr().out


def test_an_unknown_launcher_is_refused(tmp_path: Path) -> None:
    cfg = composed([])
    cfg.launcher.name = "slurm"
    with pytest.raises(ValueError, match="slurm"):
        deploy_main.launch(cfg, tmp_path)


def test_the_local_path_imports_no_modal(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    args = _steane_args(site, tmp_path / "run", "job=eval")
    code = (
        "import sys\n"
        f"sys.argv = ['deploy.main', *{args!r}]\n"
        "from deploy.main import main\n"
        "main()\n"
        "assert 'modal' not in sys.modules, 'modal was imported'\n"
        "print('no modal')\n"
    )
    # Act
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": PYTHONPATH},
        capture_output=True,
        text=True,
        timeout=600,
    )
    # Assert
    assert done.returncode == 0, done.stderr
    assert "no modal" in done.stdout
    assert len(list((tmp_path / "run").glob("shard_*"))) == 1


def test_a_failed_rank_fails_the_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    class _Proc:
        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            self.code = 3 if "rank=1" in command else 0

        def wait(self) -> int:
            return self.code

    hydra_cfg = types.SimpleNamespace(
        overrides=types.SimpleNamespace(task=["job=eval"], hydra=[])
    )
    monkeypatch.setattr(deploy_main.HydraConfig, "get", staticmethod(lambda: hydra_cfg))
    monkeypatch.setattr(deploy_main.subprocess, "Popen", _Proc)
    monkeypatch.setattr(
        deploy_main.jobs, "write_provenance", lambda cfg, run_dir: run_dir
    )
    cfg = composed(["launcher.gpus=[0,1]"])
    # Act / Assert
    assert deploy_main.launch(cfg, tmp_path) == deploy_main.FAILED


def test_the_parent_of_the_rank_processes_reduces_at_the_data_config_s_rounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange: every rank exits cleanly
    class _Proc:
        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            pass

        def wait(self) -> int:
            return 0

    hydra_cfg = types.SimpleNamespace(
        overrides=types.SimpleNamespace(task=["job=eval"], hydra=[])
    )
    monkeypatch.setattr(deploy_main.HydraConfig, "get", staticmethod(lambda: hydra_cfg))
    monkeypatch.setattr(deploy_main.subprocess, "Popen", _Proc)
    monkeypatch.setattr(
        deploy_main.jobs, "write_provenance", lambda cfg, run_dir: run_dir
    )
    monkeypatch.setattr(deploy_main.jobs, "num_items", lambda cfg: 64)
    reduced: list[dict[str, object]] = []

    def reduce(run_dir: Path, **kw: object) -> dict[str, object]:
        reduced.append(kw)
        return {}

    monkeypatch.setattr(deploy_main, "reduce", reduce)
    cfg = composed(["launcher.gpus=[0,1]", "job.eval_start=8"])
    # Act
    code = deploy_main.launch(cfg, tmp_path)
    # Assert
    assert code == 0
    rounds = int(cfg.data.params.num_rounds)
    assert reduced == [{"num_items": 64, "num_rounds": rounds, "first_item": 8}]


def test_datagen_runs_in_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        deploy_main.jobs, "datagen", lambda cfg: calls.append("datagen")
    )
    monkeypatch.setattr(
        deploy_main.jobs, "write_provenance", lambda cfg, run_dir: run_dir
    )
    assert deploy_main.launch(composed(["job=datagen"]), tmp_path) == 0
    assert calls == ["datagen"]


@pytest.mark.parametrize("gpu", ["H100:8", "h100:2", "A100-80GB:4"])
def test_the_modal_launcher_refuses_more_than_one_gpu_per_container(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    gpu: str,
) -> None:
    # Arrange: a rank decodes on one device, so the other GPUs would idle
    calls = _fake_modal_app(monkeypatch)
    monkeypatch.setattr("builtins.input", _no_question)
    cfg = composed([*MODAL_ARGS, "launcher.confirmed=true", f"launcher.gpu={gpu}"])
    # Act
    code = deploy_main.launch(cfg, tmp_path)
    # Assert
    assert code == deploy_main.REFUSED
    assert calls == []
    assert "launcher.containers" in caplog.text and "not submitted" in caplog.text
    assert "Modal app" not in capsys.readouterr().out


@pytest.mark.parametrize("gpu", ["H100", "H100:1"])
def test_the_modal_launcher_accepts_one_gpu_per_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpu: str
) -> None:
    calls = _fake_modal_app(monkeypatch, lambda cfg: [])
    cfg = composed([*MODAL_ARGS, "launcher.confirmed=true", f"launcher.gpu={gpu}"])
    assert deploy_main.launch(cfg, tmp_path) == 0
    assert len(calls) == 1
