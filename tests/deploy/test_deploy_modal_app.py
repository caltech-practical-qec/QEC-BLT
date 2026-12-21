"""
`deploy.modal_app` with `modal` replaced by a local stand-in: the functions run in
this process, and nothing reaches Modal.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import signal
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from deploy_conf import composed, write_steane_conf
from omegaconf import OmegaConf

MODAL_ARGS = [
    "launcher=modal",
    "data=gross144_onebit4_r1000_lossy_Z",
    "cascade=ml5_relay1ms_ml_window_lossy",
]
GIT = {"repository": "a" * 40, "repository_dirty": True, "qec_atom": "b" * 40}
SIGNALS = (signal.SIGINT, signal.SIGTERM)


class _Chain:
    """An `Image` whose every builder method returns itself."""

    def __getattr__(self, name: str) -> Callable[..., _Chain]:
        return lambda *args, **kwargs: self


class _Volume:
    def __init__(self, name: str) -> None:
        self.name, self.commits, self.reloads = name, 0, 0
        self.files: dict[str, int] = {}
        self.uploads: list[tuple[Path, str, bool]] = []

    def listdir(self, path: str, recursive: bool = False) -> list[object]:
        return [types.SimpleNamespace(path=n, size=s) for n, s in self.files.items()]

    @contextlib.contextmanager
    def batch_upload(self, force: bool = False) -> Iterator[object]:
        def put(local: Path, remote: str) -> None:
            self.uploads.append((local, remote, force))

        yield types.SimpleNamespace(put_file=put)

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        self.reloads += 1


class _Function:
    """A Modal function that runs locally and records how it was called."""

    def __init__(self, fn: Callable[..., object], options: dict[str, object]) -> None:
        self.fn, self.options = fn, options
        self.remote_calls: list[tuple[object, ...]] = []
        self.option_calls: list[dict[str, object]] = []

    def __call__(self, *args: object) -> object:
        return self.fn(*args)

    def remote(self, *args: object) -> object:
        self.remote_calls.append(args)
        return self.fn(*args)

    def map(
        self, *columns: list[object], return_exceptions: bool = False
    ) -> Iterator[object]:
        for row in zip(*columns, strict=True):
            try:
                yield self.fn(*row)
            except Exception as error:
                if not return_exceptions:
                    raise
                yield error

    def with_options(self, **options: object) -> _Function:
        self.option_calls.append(options)
        clone = _Function(self.fn, self.options | options)
        clone.remote_calls = self.remote_calls
        return clone


class _App:
    def __init__(self, name: str, image: object) -> None:
        self.name, self.runs = name, 0
        self.detached: list[bool] = []

    def function(
        self, **options: object
    ) -> Callable[[Callable[..., object]], _Function]:
        return lambda fn: _Function(fn, options)

    @contextlib.contextmanager
    def run(self, detach: bool = False) -> Iterator[None]:
        self.runs += 1
        self.detached.append(detach)
        yield


def _fake_modal() -> types.ModuleType:
    modal = types.ModuleType("modal")
    modal.App = _App  # type: ignore[attr-defined]
    modal.Image = types.SimpleNamespace(micromamba=lambda **kw: _Chain())  # type: ignore[attr-defined]
    modal.Volume = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_name=lambda name, **kw: _Volume(name)
    )
    modal.Secret = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_name=lambda name, **kw: ("secret", name)
    )
    modal.enable_output = contextlib.nullcontext  # type: ignore[attr-defined]
    return modal


def _stub_checkpoints(config_dir: Path, local: Path) -> None:
    """A 4-byte stand-in for every file a shipped ML config names."""
    for config in config_dir.glob("*.json"):
        raw = json.loads(config.read_text())
        for key in ("checkpoint", "readout_gauge_fixing"):
            if raw.get(key):
                path = local / Path(raw[key]).relative_to("checkpoints")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"ckpt")


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "modal", _fake_modal())
    monkeypatch.delitem(sys.modules, "deploy.modal_app", raising=False)
    monkeypatch.delenv("DECODE_DATA_VOLUME", raising=False)
    module = importlib.import_module("deploy.modal_app")
    local = tmp_path / "local_checkpoints"
    _stub_checkpoints(module.build.ML_CONFIG_DIR, local)
    monkeypatch.setattr(module, "LOCAL_CHECKPOINTS", local)
    yield module
    sys.modules.pop("deploy.modal_app", None)


def test_the_remote_config_moves_data_and_run_dir_onto_the_volumes(
    app: types.ModuleType,
) -> None:
    # Arrange
    cfg = composed(MODAL_ARGS)
    # Act
    text = app.remote_config(cfg, Path("runs/eval/x/y/stamp"), GIT)
    # Assert
    remote = OmegaConf.create(text)
    assert remote.data_root == "/data"
    assert remote.run_dir == "/runs/eval/x/y/stamp"
    assert remote.cascade.entries[-2].config.endswith("memZ_large")
    assert (
        app.remote_config(cfg, Path("/elsewhere/stamp"), GIT).count("/runs/stamp") == 1
    )


def test_the_remote_config_keeps_an_absolute_run_dir_below_run_root_on_the_volume(
    app: types.ModuleType,
) -> None:
    # Arrange: Hydra hands the launcher an absolute run directory
    cfg = composed(MODAL_ARGS)
    run_dir = Path.cwd() / cfg.run_root / "sweeps" / "tag" / "data_x" / "cascade_y"
    # Act
    remote = OmegaConf.create(app.remote_config(cfg, run_dir, GIT))
    # Assert
    assert remote.run_dir == "/runs/sweeps/tag/data_x/cascade_y"


@pytest.mark.parametrize("override, detach", [([], False), (["true"], True)])
def test_submit_detaches_the_app_only_when_the_launcher_says_so(
    app: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    override: list[str],
    detach: bool,
) -> None:
    # Arrange
    monkeypatch.setattr(
        app.orchestrate, "fn", lambda *a: {"summary": None, "files": {}}
    )
    args = [*MODAL_ARGS, *(f"launcher.detach={o}" for o in override)]
    # Act
    app.submit(composed(args), Path("runs/s"), GIT)
    # Assert
    assert app.app.detached == [detach]


def test_run_decodes_one_rank_and_commits(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    calls: list[tuple[int, int, str]] = []
    monkeypatch.setattr(
        app.jobs,
        "eval_rank",
        lambda cfg, r, w, d, on_part, checkpoint: calls.append((r, w, d)),
    )
    text = app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT)
    # Act
    app.run(text, 2, 4)
    # Assert
    assert calls == [(2, 4, "/runs/a")]
    assert app.runs_volume.commits == 1


def test_orchestrate_maps_every_rank_and_reduces_from_the_run_s_first_item(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    ranks: list[int] = []
    monkeypatch.setattr(
        app.jobs, "eval_rank", lambda cfg, r, w, d, on_part, checkpoint: ranks.append(r)
    )
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git, rank_hardware=None: d
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4096)
    monkeypatch.setattr(
        app,
        "reduce",
        lambda d, num_items, num_rounds, first_item: {
            "items": num_items,
            "rounds": num_rounds,
            "first": first_item,
        },
    )
    cfg = composed([*MODAL_ARGS, "job.eval_start=96"])
    text = app.remote_config(cfg, Path("runs/a"), GIT)
    # Act
    out = app.orchestrate(text, 3, "H200")
    # Assert: the reduce is told where the run starts in its dataset, and the
    # rounds of a stream the data config names
    assert ranks == [0, 1, 2]
    rounds = int(cfg.data.params.num_rounds)
    assert out["summary"] == {"items": 4096, "rounds": rounds, "first": 96}
    # one by each rank before it decodes, one by orchestrate before it reduces
    assert app.runs_volume.reloads == 3 + 1


def test_latency_runs_one_rank_and_skips_the_reduce(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(app.jobs, "latency", lambda cfg, d: calls.append(d))
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git, rank_hardware=None: d
    )
    text = app.remote_config(
        composed([*MODAL_ARGS, "job=latency"]), Path("runs/l"), GIT
    )
    assert app.orchestrate(text, 1, "H100")["summary"] is None
    assert calls == ["/runs/l"]


def test_run_returns_the_hardware_of_its_container(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr(
        app.jobs, "eval_rank", lambda cfg, r, w, d, on_part, checkpoint: None
    )
    monkeypatch.setattr(app.build, "hardware", lambda: {"gpus": ["H100"]})
    text = app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT)
    # Act
    hardware = app.run(text, 0, 1)
    # Assert
    assert hardware == {"gpus": ["H100"]}


@pytest.mark.parametrize(("job", "world"), [("eval", 3), ("latency", 1)])
def test_orchestrate_rewrites_the_provenance_with_the_ranks_hardware_and_commits(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, job: str, world: int
) -> None:
    # Arrange
    events: list[object] = []
    monkeypatch.setattr(
        app.jobs, "eval_rank", lambda cfg, r, w, d, on_part, checkpoint: None
    )
    monkeypatch.setattr(app.jobs, "latency", lambda cfg, d: None)
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: None
    )
    monkeypatch.setattr(app.resources, "merge", lambda d: None)
    monkeypatch.setattr(app.run, "fn", lambda text, r, w: {"gpus": ["H200"], "rank": r})
    monkeypatch.setattr(
        app.jobs,
        "write_provenance",
        lambda cfg, d, git, rank_hardware=None: events.append(rank_hardware),
    )
    monkeypatch.setattr(app.runs_volume, "commit", lambda: events.append("commit"))
    cfg = composed([*MODAL_ARGS, f"job={job}"])
    text = app.remote_config(cfg, Path("runs/p"), GIT)
    # Act
    app.orchestrate(text, world, "H200")
    # Assert
    ranks = [{"gpus": ["H200"], "rank": r} for r in range(world)]
    assert events[:2] == [None, "commit"]
    assert events[-2:] == [ranks, "commit"]


def test_orchestrate_gives_fewer_ranks_the_run_it_found_to_reuse(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: 1024 of 4096 shots are left to decode
    rank_calls: list[tuple[str, int, int]] = []
    written: list[object] = []
    source = app.reuse.Source("/runs/tag/data/lead", 6, 1024)
    monkeypatch.setattr(app.reuse, "find", lambda cfg, run_dir, git: source)
    monkeypatch.setattr(
        app.run, "fn", lambda text, r, w: rank_calls.append((text, r, w))
    )
    monkeypatch.setattr(
        app.jobs,
        "write_provenance",
        lambda cfg, d, git, rank_hardware=None: written.append(cfg.reused),
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4096)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: None
    )
    monkeypatch.setattr(app.resources, "merge", lambda d: None)
    cfg = composed([*MODAL_ARGS, "job.part_items=100", "job.reuse=true"])
    # Act
    app.orchestrate(
        app.remote_config(cfg, Path("runs/tag/data/follow"), GIT), 8, "H100"
    )
    # Assert
    assert [(r, w) for _, r, w in rank_calls] == [(0, 2), (1, 2)]
    chosen = {"source": "/runs/tag/data/lead", "prefix": 6}
    assert written == [chosen, chosen]
    for text, _, _ in rank_calls:
        rank_cfg, git = app._load(text)
        assert rank_cfg.reused == chosen and rank_cfg.job.part_items == 400
        assert git == GIT and rank_cfg.run_dir == "/runs/tag/data/follow"


def test_orchestrate_without_a_run_to_reuse_leaves_the_ranks_as_submitted(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    rank_calls: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        app.run, "fn", lambda text, r, w: rank_calls.append((text, r, w))
    )
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git, rank_hardware=None: d
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4096)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: None
    )
    monkeypatch.setattr(app.resources, "merge", lambda d: None)
    text = app.remote_config(
        composed([*MODAL_ARGS, "job.reuse=true"]), Path("r/a"), GIT
    )
    # Act
    app.orchestrate(text, 3, "H100")
    # Assert
    assert [(t, r, w) for t, r, w in rank_calls] == [(text, r, 3) for r in range(3)]


@pytest.mark.parametrize(
    "job, function, args",
    [
        ("eval", "orchestrate", (8, "H100")),
        ("latency", "orchestrate", (1, "H100")),
        ("datagen", "datagen", ()),
    ],
)
def test_submit_starts_the_app_and_calls_the_job_function_remotely(
    app: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    job: str,
    function: str,
    args: tuple[object, ...],
) -> None:
    # Arrange
    target = getattr(app, function)
    out = {"summary": None, "files": {}} if function == "orchestrate" else None
    monkeypatch.setattr(target, "fn", lambda *a: out)
    # Act
    app.submit(composed([*MODAL_ARGS, f"job={job}"]), Path("runs/s"), GIT)
    # Assert
    assert app.app.runs == 1
    (call,) = target.remote_calls
    assert call[1:] == args


def test_the_submitted_record_reaches_orchestrate_and_every_rank_unchanged(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    rank_yamls: list[str] = []
    written: list[object] = []
    monkeypatch.setattr(app.run, "fn", lambda text, r, w: rank_yamls.append(text))
    monkeypatch.setattr(
        app.jobs,
        "write_provenance",
        lambda cfg, d, git, rank_hardware=None: written.append(git),
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: None
    )
    # Act
    app.submit(composed(MODAL_ARGS), Path("runs/s"), GIT)
    # Assert
    (call,) = app.orchestrate.remote_calls
    assert OmegaConf.create(call[0])[app.GIT_KEY] == GIT
    assert written == [GIT, GIT]
    assert len(rank_yamls) == 8
    assert all(OmegaConf.create(t)[app.GIT_KEY] == GIT for t in rank_yamls)


def test_datagen_writes_the_submitted_record(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[object] = []
    monkeypatch.setattr(app.sharded, "drive", lambda cfg, *a, **kw: Path("/data/x"))
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git: written.append(git)
    )
    app.submit(composed([*MODAL_ARGS, "job=datagen"]), Path("runs/g"), GIT)
    assert written == [GIT]


def test_the_container_config_drops_the_record_key(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[object] = []
    monkeypatch.setattr(
        app.jobs,
        "eval_rank",
        lambda cfg, r, w, d, on_part, checkpoint: configs.append(cfg),
    )
    app.run(app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT), 0, 1)
    assert app.GIT_KEY not in configs[0]


def _remote_run_dir(tmp_path: Path) -> Path:
    """A stand-in for the run directory on the runs Volume, with every kind of file."""
    remote = tmp_path / "volume"
    remote.mkdir()
    for name in (
        "summary.json",
        "provenance.json",
        "resources_0000_of_0002.json",
        "resources_0001_of_0002.json",
        "resources_summary.json",
        "latency.json",
    ):
        (remote / name).write_text(f'{{"name": "{name}", "summary": {{}}}}\n')
    (remote / "failed_shots.npz").write_bytes(b"\0" * 16)
    (remote / "shard_0000_of_0002_part_0000_of_0001.npz").write_bytes(b"\0" * 16)
    (remote / "resources_0000_of_0002.txt").write_text("not json")
    return remote


def test_orchestrate_returns_the_small_json_files_of_the_run(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    remote = _remote_run_dir(tmp_path)
    (remote / "latency.json").write_text(" " * (app.MAX_COPY_BYTES + 1))
    monkeypatch.setattr(
        app.jobs, "eval_rank", lambda cfg, r, w, d, on_part, checkpoint: None
    )
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git, rank_hardware=None: d
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: {"n": 4}
    )
    cfg = composed([*MODAL_ARGS, f"launcher.remote_run_root={remote}"])
    text = app.remote_config(cfg, Path("."), GIT)
    # Act
    out = app.orchestrate(text, 2, "H100")
    # Assert
    assert sorted(out["files"]) == [
        "provenance.json",
        "resources_0000_of_0002.json",
        "resources_0001_of_0002.json",
        "resources_summary.json",
        "summary.json",
    ]
    assert out["files"]["provenance.json"] == (
        '{"name": "provenance.json", "summary": {}}\n'
    )
    merged = json.loads(out["files"]["resources_summary.json"])
    assert merged == {"ranks": 2, "columns": {}}


def test_submit_writes_the_returned_files_into_the_local_run_dir(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    files = {"summary.json": "{}\n", "resources_summary.json": '{"ranks": 2}\n'}
    monkeypatch.setattr(
        app.orchestrate, "fn", lambda *a: {"summary": {}, "files": files}
    )
    local = tmp_path / "runs" / "eval" / "stamp"
    # Act
    app.submit(composed(MODAL_ARGS), local, GIT)
    # Assert
    assert sorted(p.name for p in local.iterdir()) == sorted(files)
    assert (local / "resources_summary.json").read_text() == '{"ranks": 2}\n'


def test_submit_keeps_a_returned_name_inside_the_run_dir(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        app.orchestrate,
        "fn",
        lambda *a: {"summary": None, "files": {"../escape.json": "{}"}},
    )
    local = tmp_path / "run"
    app.submit(composed(MODAL_ARGS), local, GIT)
    assert [p.name for p in local.iterdir()] == ["escape.json"]
    assert not (tmp_path / "escape.json").exists()


@pytest.mark.parametrize("retries", [0, 5])
def test_the_launcher_retries_reach_run(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, retries: int
) -> None:
    _quiet_orchestrate(app, monkeypatch)
    cfg = composed([*MODAL_ARGS, f"launcher.retries={retries}"])
    app.orchestrate(app.remote_config(cfg, Path("runs/a"), GIT), 1, "H100")
    (options,) = app.run.option_calls
    assert options["retries"] == retries


def test_run_reloads_the_volume_first_and_commits_after_every_part(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    events: list[str] = []
    monkeypatch.setattr(app.runs_volume, "reload", lambda: events.append("reload"))
    monkeypatch.setattr(app.runs_volume, "commit", lambda: events.append("commit"))

    def eval_rank(
        cfg: object,
        r: int,
        w: int,
        d: str,
        on_part: Callable[[], object],
        checkpoint: object,
    ) -> None:
        for _ in range(3):
            events.append("part")
            on_part()

    monkeypatch.setattr(app.jobs, "eval_rank", eval_rank)
    text = app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT)
    # Act
    app.run(text, 0, 1)
    # Assert
    assert events == ["reload", *["part", "commit"] * 3, "commit"]


def test_run_checkpoints_into_the_run_dir_and_leaves_the_signals_alone(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    seen: dict[str, object] = {}

    def eval_rank(
        cfg: object,
        r: int,
        w: int,
        d: str,
        on_part: Callable[[], object],
        checkpoint: object,
    ) -> None:
        seen["checkpoint"] = checkpoint
        seen["handlers"] = [signal.getsignal(s) for s in SIGNALS]

    monkeypatch.setattr(app.jobs, "eval_rank", eval_rank)
    before = [signal.getsignal(s) for s in SIGNALS]
    cfg = composed([*MODAL_ARGS, "launcher.checkpoint_s=90"])
    # Act
    app.run(app.remote_config(cfg, Path("runs/a"), GIT), 2, 4)
    # Assert
    checkpoint = seen["checkpoint"]
    assert str(checkpoint.path) == "/runs/a/checkpoint_0002_of_0004.npz"  # type: ignore[attr-defined]
    assert checkpoint.period_s == 90.0  # type: ignore[attr-defined]
    assert checkpoint.on_save == app.runs_volume.commit  # type: ignore[attr-defined]
    # a preempted rank gets no signal in time to act on: nothing is caught
    assert seen["handlers"] == before


def test_the_default_checkpoint_period_is_five_minutes() -> None:
    assert composed(MODAL_ARGS).launcher.checkpoint_s == 300


def test_run_commits_the_runs_volume_when_the_job_raises(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kw: object) -> None:
        raise RuntimeError("decode failed")

    monkeypatch.setattr(app.jobs, "eval_rank", fail)
    text = app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT)
    with pytest.raises(RuntimeError):
        app.run(text, 0, 1)
    assert app.runs_volume.commits == 1


def test_the_image_ignores_notes_and_caches_dem_maps_on_the_runs_volume(
    app: types.ModuleType,
) -> None:
    assert "notes" in app.IGNORED
    assert app.IMAGE_ENV["QEC_DEM_CACHE"] == "/runs/dem_maps"


def test_the_image_caches_torch_and_cupy_compilations_on_the_runs_volume(
    app: types.ModuleType,
) -> None:
    assert app.IMAGE_ENV["TORCHINDUCTOR_CACHE_DIR"] == "/runs/compile_cache/inductor"
    assert app.IMAGE_ENV["CUPY_CACHE_DIR"] == "/runs/compile_cache/cupy"


def test_the_image_ships_no_host_built_binary_and_builds_for_any_x86_64_v3_cpu(
    app: types.ModuleType,
) -> None:
    # host-built extensions carry the host's CPU flags and glibc
    assert {"**/*.so", "**/build", "**/*.egg-info"} <= set(app.IGNORED)
    assert "-march=native" not in app.KERNEL_BUILD
    assert "-march=x86-64-v3" in app.KERNEL_BUILD
    assert "build-essential" in app.APT_PACKAGES


def test_every_wheel_of_the_image_is_pinned(app: types.ModuleType) -> None:
    assert all("==" in wheel for wheel in app.WHEELS)
    # cupy's CUDA 12 libraries are not torch's CUDA 13 ones: `ctk` installs them
    assert any(wheel.startswith("cupy-cuda12x[ctk]==") for wheel in app.WHEELS)


MEMZ_FILES = [
    "epoch100-ema/gross144-final-v1-window-lossy-memZ-large.pt",
    "readout_gauge_window_onebit4_memZ.npz",
]


def test_the_containers_mount_the_checkpoint_volume_at_the_repo_checkpoints(
    app: types.ModuleType,
) -> None:
    volume = app.VOLUMES["/root/qec-blt/checkpoints"]
    assert volume.name == "qec-blt-checkpoints"
    assert "checkpoints" in app.IGNORED
    assert app.run.options["volumes"] is app.VOLUMES


def test_the_data_volume_is_the_shipped_one_unless_the_environment_names_another(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    default = app.VOLUMES["/data"].name
    monkeypatch.setenv("DECODE_DATA_VOLUME", "eval-data")
    monkeypatch.delitem(sys.modules, "deploy.modal_app")
    # Act
    named = importlib.import_module("deploy.modal_app")
    # Assert: the image hands the name to the containers, which import the module
    assert default == "qec-blt-eval-data"
    assert "DECODE_DATA_VOLUME" not in app.IMAGE_ENV
    assert named.VOLUMES["/data"].name == "eval-data"
    assert named.IMAGE_ENV["DECODE_DATA_VOLUME"] == "eval-data"
    assert named.datagen_shards.options["volumes"] is named.VOLUMES


def test_submit_refuses_a_config_that_names_another_data_volume_than_the_mounted_one(
    app: types.ModuleType,
) -> None:
    # Arrange: the key alone does not move the mount, the environment does
    cfg = composed([*MODAL_ARGS, "launcher.data_volume=eval-data"])
    # Act, Assert
    with pytest.raises(ValueError, match="DECODE_DATA_VOLUME"):
        app.submit(cfg, Path("runs/s"), GIT)
    assert app.app.runs == 0
    assert composed(MODAL_ARGS).launcher.data_volume == "qec-blt-eval-data"


def test_orchestrate_runs_on_a_nonpreemptible_instance(app: types.ModuleType) -> None:
    # a preempted orchestrator cancels its map: every rank stops without a save
    assert app.orchestrate.options["nonpreemptible"] is True
    assert not app.run.options.get("nonpreemptible")


def test_the_datagen_driver_runs_on_a_nonpreemptible_instance(
    app: types.ModuleType,
) -> None:
    # a preempted driver cancels its map: every worker loses its uncommitted group
    assert app.datagen.options["nonpreemptible"] is True
    assert not app.datagen_shards.options.get("nonpreemptible")


@pytest.mark.parametrize(
    "cascade, names",
    [
        ("ml_only_window_lossy", MEMZ_FILES),
        ("ml5_relay4ms_ml_window_lossy", MEMZ_FILES),
    ],
)
def test_the_needed_files_are_the_checkpoint_and_gauge_file_of_the_ml_entries(
    app: types.ModuleType, cascade: str, names: list[str]
) -> None:
    files = app.checkpoint_files(composed([*MODAL_ARGS, f"cascade={cascade}"]))
    assert [f.name for f in files] == names
    assert all(f.local == app.LOCAL_CHECKPOINTS / f.name for f in files)


def test_submit_uploads_only_the_missing_and_the_changed_files(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr(
        app.orchestrate, "fn", lambda *a: {"summary": None, "files": {}}
    )
    app.checkpoint_volume.files = {MEMZ_FILES[0]: 4, "unrelated.pt": 9}
    # Act
    app.submit(composed(MODAL_ARGS), Path("runs/s"), GIT)
    app.checkpoint_volume.files = {MEMZ_FILES[0]: 4, MEMZ_FILES[1]: 5}
    app.submit(composed(MODAL_ARGS), Path("runs/s"), GIT)
    # Assert
    local = app.LOCAL_CHECKPOINTS / MEMZ_FILES[1]
    assert app.checkpoint_volume.uploads == [
        (local, f"/{MEMZ_FILES[1]}", False),
        (local, f"/{MEMZ_FILES[1]}", True),
    ]


def test_submit_uploads_nothing_when_the_volume_holds_every_file(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        app.orchestrate, "fn", lambda *a: {"summary": None, "files": {}}
    )
    app.checkpoint_volume.files = dict.fromkeys(MEMZ_FILES, 4)
    app.submit(composed(MODAL_ARGS), Path("runs/s"), GIT)
    assert app.checkpoint_volume.uploads == []


def test_submit_refuses_a_locally_missing_file_before_starting(
    app: types.ModuleType,
) -> None:
    (app.LOCAL_CHECKPOINTS / MEMZ_FILES[1]).unlink()
    with pytest.raises(FileNotFoundError, match=MEMZ_FILES[1]):
        app.submit(composed(MODAL_ARGS), Path("runs/s"), GIT)
    assert app.app.runs == 0
    assert app.checkpoint_volume.uploads == []


def test_the_remote_config_carries_no_host_license(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRB_LICENSE_FILE", "/host/gurobi.lic")
    text = app.remote_config(composed(MODAL_ARGS), Path("runs/a"), GIT)
    assert OmegaConf.create(text).gurobi_license is None


def _quiet_orchestrate(app: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app.run, "fn", lambda text, r, w: None)
    monkeypatch.setattr(
        app.jobs, "write_provenance", lambda cfg, d, git, rank_hardware=None: d
    )
    monkeypatch.setattr(app.jobs, "num_items", lambda cfg: 4)
    monkeypatch.setattr(
        app, "reduce", lambda d, num_items, num_rounds, first_item: None
    )


def test_orchestrate_gives_run_the_gpu_and_the_configured_limits(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _quiet_orchestrate(app, monkeypatch)
    args = [
        *MODAL_ARGS,
        "launcher.timeout_s=3600",
        "launcher.cpus=4",
        "launcher.gurobi_secret=null",
    ]
    text = app.remote_config(composed(args), Path("runs/a"), GIT)
    # Act
    app.orchestrate(text, 2, "H200")
    # Assert
    assert app.run.option_calls == [
        {"gpu": "H200", "timeout": 3600, "cpu": 4.0, "memory": 32768, "retries": 3}
    ]


def test_the_gurobi_secret_reaches_run_by_default(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _quiet_orchestrate(app, monkeypatch)
    cfg = composed(MODAL_ARGS)
    app.orchestrate(app.remote_config(cfg, Path("runs/a"), GIT), 1, "H100")
    (options,) = app.run.option_calls
    assert options["secrets"] == [("secret", "gurobi-wls")]


@pytest.mark.parametrize(
    "job, function, options",
    [
        ("eval", "orchestrate", {"timeout": 7200}),
        ("datagen", "datagen", {"timeout": 7200}),
    ],
)
def test_submit_calls_the_job_function_with_the_configured_timeout(
    app: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    job: str,
    function: str,
    options: dict[str, object],
) -> None:
    target = getattr(app, function)
    out = {"summary": None, "files": {}} if function == "orchestrate" else None
    monkeypatch.setattr(target, "fn", lambda *a: out)
    cfg = composed([*MODAL_ARGS, f"job={job}", "launcher.timeout_s=7200"])
    app.submit(cfg, Path("runs/s"), GIT)
    assert target.option_calls == [options]


DATAGEN_ARGS = [*MODAL_ARGS, "job=datagen"]


def _shards(count: int) -> list[object]:
    from deploy.datagen import Shard

    return [Shard(k, 3, 100 + k) for k in range(count)]


def _driving(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, count: int
) -> list[object]:
    """`drive` hands `count` shards to its sampler and records the failed ids."""
    failed: list[object] = []

    def drive(
        cfg: object, sample: object, reload: object, commit: object, code: object
    ) -> Path:
        failed.append(list(sample(_shards(count))))  # type: ignore[operator]
        reload()  # type: ignore[operator]
        commit()  # type: ignore[operator]
        return Path("/data/x")

    monkeypatch.setattr(app.sharded, "drive", drive)
    monkeypatch.setattr(app.jobs, "write_provenance", lambda cfg, d, git: d)
    return failed


def _ids(group: object) -> list[int]:
    return [s.shard_id for s in group]  # type: ignore[attr-defined]


def test_the_datagen_driver_maps_groups_of_datagen_cpus_shards_and_commits_each(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    failed = _driving(app, monkeypatch, 5)
    groups: list[tuple[list[int], int]] = []

    def sample_group(cfg: object, shards: object, processes: int) -> list[int]:
        groups.append((_ids(shards), processes))
        return []

    monkeypatch.setattr(app.sharded, "sample_group", sample_group)
    cfg = composed([*DATAGEN_ARGS, "launcher.datagen_cpus=2"])
    text = app.remote_config(cfg, Path("runs/g"), GIT)
    # Act
    assert app.datagen(text) == "/data/x"
    # Assert
    assert groups == [([0, 1], 2), ([2, 3], 2), ([4], 2)]
    assert failed == [[]]
    # one per worker container, one by the driver
    assert app.data_volume.commits == 3 + 1
    assert app.data_volume.reloads == 3 + 1


def test_the_datagen_driver_names_the_submissions_qec_atom_commit_and_dirty_flag(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the dataset's identity: a later attempt from another commit, or from a dirty
    # checkout, does not continue these shards
    codes: list[object] = []
    monkeypatch.setattr(
        app.sharded, "drive", lambda cfg, *a, code, **kw: codes.append(code) or "/d"
    )
    monkeypatch.setattr(app.jobs, "write_provenance", lambda cfg, d, git: d)
    clean = GIT | {"repository_dirty": False}
    app.datagen(app.remote_config(composed(DATAGEN_ARGS), Path("runs/g"), clean))
    app.datagen(app.remote_config(composed(DATAGEN_ARGS), Path("runs/g"), GIT))
    assert codes == [
        {"qec_atom": "b" * 40, "dirty": False},
        {"qec_atom": "b" * 40, "dirty": True},
    ]


def test_a_failed_group_or_shard_fails_the_driver_only_after_the_others_ran(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: the container of shards 0 and 1 dies; shard 5 fails in its group
    failed = _driving(app, monkeypatch, 6)
    sampled: list[list[int]] = []

    def sample_group(cfg: object, shards: object, processes: int) -> list[int]:
        if 1 in _ids(shards):
            raise RuntimeError("container died")
        sampled.append(_ids(shards))
        return [k for k in _ids(shards) if k == 5]

    monkeypatch.setattr(app.sharded, "sample_group", sample_group)
    cfg = composed([*DATAGEN_ARGS, "launcher.datagen_cpus=2"])
    text = app.remote_config(cfg, Path("runs/g"), GIT)
    # Act
    app.datagen(text)
    # Assert
    assert sampled == [[2, 3], [4, 5]]
    assert failed == [[0, 1, 5]]


def test_the_shard_workers_get_the_launcher_limits_and_retries(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _driving(app, monkeypatch, 2)
    monkeypatch.setattr(app.sharded, "sample_group", lambda cfg, shards, n: [])
    cfg = composed(
        [
            *DATAGEN_ARGS,
            "launcher.datagen_containers=40",
            "launcher.datagen_cpus=4",
            "launcher.datagen_memory_mb=4096",
            "launcher.retries=2",
            "launcher.timeout_s=3600",
        ]
    )
    # Act
    app.datagen(app.remote_config(cfg, Path("runs/g"), GIT))
    # Assert
    assert app.datagen_shards.option_calls == [
        {
            "cpu": 4.0,
            "memory": 4096,
            "retries": 2,
            "timeout": 3600,
            "max_containers": 40,
        }
    ]


def test_the_shard_worker_defaults_give_one_gib_per_sampling_process() -> None:
    launcher = composed(DATAGEN_ARGS).launcher
    assert (launcher.datagen_cpus, launcher.datagen_memory_mb) == (32, 32768)
    assert launcher.datagen_containers == 64


def test_the_driver_writes_a_real_dataset_through_the_local_stand_in(
    app: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    conf, codes = tmp_path / "conf", tmp_path / "codes"
    codes.mkdir()
    write_steane_conf(conf, codes, "stream")
    monkeypatch.setattr(app.jobs, "write_provenance", lambda cfg, d, git: d)
    cfg = composed(
        [
            "launcher=modal",
            "job=datagen",
            "data=steane_stream",
            "data.num_shots=5",
            "job.shard_shots=2",
            "launcher.datagen_cpus=2",
            f"launcher.remote_data_root={tmp_path / 'volume'}",
        ],
        conf,
    )
    # Act
    path = app.datagen(app.remote_config(cfg, Path("runs/g"), GIT))
    # Assert
    meta = json.loads((Path(path) / "meta.json").read_text())
    assert meta["shard_sizes"] == [2, 2, 1]


def test_the_image_pins_every_library_a_run_records_the_version_of(
    app: types.ModuleType,
) -> None:
    # Arrange: the distribution names the image installs at a fixed version
    pinned = {
        wheel.split("==")[0].split("[")[0]
        for wheel in [*app.WHEELS, app.TORCH_WHEEL]
        if "==" in wheel
    }
    # Act, Assert: a library whose version a run records floats in no paper run
    assert set(app.build.VERSIONED) <= pinned
