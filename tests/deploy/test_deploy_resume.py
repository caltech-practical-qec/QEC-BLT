"""
`deploy.jobs.eval_rank` in parts: one shard per part, a rerun skips the parts that
exist, a rank stopped inside a part continues from its checkpoint, and the
per-shot results do not depend on the part size (fake decoders, CPU).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from deploy_conf import composed, write_steane_conf, write_steane_data
from omegaconf import DictConfig

from decoder_eval.checkpoint import Checkpointer, RunState, checkpoint_name
from decoder_eval.results import RankResult, read_shard, shard_name, write_shard
from deploy import jobs

ITEMS = 10
PART_ITEMS = 3


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A data root holding both tiny datasets, and a config dir naming them."""
    root = tmp_path_factory.mktemp("resume_site")
    data_root, conf = root / "data", root / "conf"
    for shape in ("stream", "full_shot"):
        write_steane_data(data_root, shape)
        write_steane_conf(conf, data_root, shape)
    return data_root, conf


def _cfg(
    site: tuple[Path, Path], shape: str = "stream", part_items: int | None = 3
) -> DictConfig:
    data_root, conf = site
    return composed(
        [
            f"data=steane_{shape}",
            f"cascade=fake_{shape}",
            f"data_root={data_root}",
            "device.budget=false",
            "job.progress=false",
            "profile.enabled=false",
            f"job.num_eval={ITEMS}",
            f"job.part_items={'null' if part_items is None else part_items}",
        ],
        conf,
    )


def _per_shot(run_dir: Path) -> bytes:
    """Every shard's index, pred, target and accept, in index order, as bytes."""
    shards = [read_shard(path) for path in sorted(run_dir.glob("shard_*.npz"))]
    index = np.concatenate([r.index for r in shards])
    order = np.argsort(index, kind="stable")
    return (
        b"".join(
            np.concatenate([getattr(r, key) for r in shards])[order].tobytes()
            for key in ("pred", "target", "accept")
        )
        + index[order].tobytes()
    )


def _run_all(cfg: DictConfig, run_dir: Path, world: int) -> dict[str, object] | None:
    summary = None
    for rank in range(world):
        summary = jobs.eval_rank(cfg, rank, world, run_dir)
    return summary


def _record_parts(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Record the items of every part the runners are asked to decode."""
    seen: list[list[int]] = []
    for name in ("run_stream_parts", "run_full_shot_parts"):
        runner = getattr(jobs, name)

        def recording(
            entries: object,
            data: object,
            parts: list[range],
            _runner: Callable[..., Iterator[RankResult]] = runner,
            **kw: object,
        ) -> Iterator[RankResult]:
            seen.extend(list(p) for p in parts)
            return _runner(entries, data, parts, **kw)

        monkeypatch.setattr(jobs, name, recording)
    return seen


def _no_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(data: object) -> None:
        raise AssertionError("the context was built")

    monkeypatch.setattr(jobs.build, "context", refuse)


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
@pytest.mark.parametrize("world", [1, 2])
def test_per_shot_does_not_depend_on_the_part_size(
    site: tuple[Path, Path], tmp_path: Path, shape: str, world: int
) -> None:
    # Act
    whole = _run_all(_cfg(site, shape, None), tmp_path / "whole", world)
    split = _run_all(_cfg(site, shape, PART_ITEMS), tmp_path / "split", world)
    # Assert
    assert whole is not None and split is not None
    assert _per_shot(tmp_path / "whole") == _per_shot(tmp_path / "split")
    assert split["entries"].keys() == whole["entries"].keys()  # type: ignore[attr-defined]
    assert len(split["rank_wall_seconds"]) == world  # type: ignore[arg-type]


def test_a_rank_writes_one_shard_per_part_named_by_part_and_count(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Act
    jobs.eval_rank(_cfg(site), 0, 1, tmp_path)
    # Assert
    names = sorted(p.name for p in tmp_path.glob("shard_*.npz"))
    assert names == [shard_name(0, 1, p, 4) for p in range(4)]
    assert [len(read_shard(tmp_path / n).index) for n in names] == [3, 3, 3, 1]


def test_an_interrupted_rank_resumes_with_only_its_missing_parts(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    cfg = _cfg(site)
    clean = tmp_path / "clean"
    jobs.eval_rank(cfg, 0, 1, clean)
    written = 0

    def failing(*args: object, **kw: object) -> Path:
        nonlocal written
        if written == 2:
            raise RuntimeError("preempted")
        written += 1
        return write_shard(*args, **kw)  # type: ignore[arg-type]

    run_dir = tmp_path / "run"
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "write_shard", failing)
        with pytest.raises(RuntimeError, match="preempted"):
            jobs.eval_rank(cfg, 0, 1, run_dir)
    seen = _record_parts(monkeypatch)
    # Act
    summary = jobs.eval_rank(cfg, 0, 1, run_dir)
    # Assert
    assert seen == [[6, 7, 8], [9]]
    assert summary is not None
    assert _per_shot(run_dir) == _per_shot(clean)


class _Stopping(Checkpointer):
    """
    Saves after every launch, kills the run after its `stop_at`-th save, and
    records what it loaded.
    """

    def __init__(self, path: Path, stop_at: int = 0) -> None:
        super().__init__(path, 0.0)
        self.stop_at, self.steps = stop_at, 0
        self.loaded: list[RunState | None] = []

    def load(self, index: object, entries: object) -> RunState | None:
        self.loaded.append(super().load(index, entries))  # type: ignore[arg-type]
        return self.loaded[-1]

    def step(self, snapshot: Callable[[], RunState]) -> None:
        self.steps += 1
        super().step(snapshot)
        if self.steps == self.stop_at:
            raise RuntimeError("preempted")


@pytest.mark.parametrize("shape", ["stream", "full_shot"])
def test_a_rank_stopped_inside_a_part_continues_from_its_checkpoint(
    site: tuple[Path, Path], tmp_path: Path, shape: str
) -> None:
    # Arrange
    cfg = _cfg(site, shape, part_items=6)
    clean, run_dir = tmp_path / "clean", tmp_path / "run"
    jobs.eval_rank(cfg, 0, 1, clean)
    first_part = len(read_shard(clean / shard_name(0, 1, 0, 2)).launches)
    path = run_dir / checkpoint_name(0, 1)
    with pytest.raises(RuntimeError, match="preempted"):
        jobs.eval_rank(
            cfg, 0, 1, run_dir, checkpoint=_Stopping(path, stop_at=first_part + 1)
        )
    written = sorted(p.name for p in run_dir.glob("*.npz"))
    again = _Stopping(path)
    # Act
    summary = jobs.eval_rank(cfg, 0, 1, run_dir, checkpoint=again)
    # Assert
    assert written == [path.name, shard_name(0, 1, 0, 2)]
    (state,) = again.loaded
    assert state is not None and state.index.tolist() == [6, 7, 8, 9]
    assert summary is not None and not path.exists()
    assert _per_shot(run_dir) == _per_shot(clean)


def test_a_rank_whose_later_parts_were_deleted_decodes_only_those(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    cfg = _cfg(site)
    jobs.eval_rank(cfg, 0, 1, tmp_path)
    before = _per_shot(tmp_path)
    for part in (1, 3):
        (tmp_path / shard_name(0, 1, part, 4)).unlink()
    seen = _record_parts(monkeypatch)
    # Act
    jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    assert seen == [[3, 4, 5], [9]]
    assert _per_shot(tmp_path) == before


def test_a_rank_with_nothing_left_builds_nothing_and_reduces(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    cfg = _cfg(site)
    first = jobs.eval_rank(cfg, 0, 1, tmp_path)
    _no_build(monkeypatch)
    # Act
    again = jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    assert first is not None and again == first


@pytest.mark.parametrize("damage", ["garbage", "other items"])
def test_a_part_file_that_is_not_its_part_is_logged_and_decoded_again(
    site: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    # Arrange
    cfg = _cfg(site)
    jobs.eval_rank(cfg, 0, 1, tmp_path)
    before = _per_shot(tmp_path)
    target = tmp_path / shard_name(0, 1, 2, 4)
    if damage == "garbage":
        target.write_bytes(b"not a shard")
    else:
        target.write_bytes((tmp_path / shard_name(0, 1, 0, 4)).read_bytes())
    seen = _record_parts(monkeypatch)
    # Act
    with caplog.at_level(logging.INFO, logger="deploy.jobs"):
        jobs.eval_rank(cfg, 0, 1, tmp_path)
    # Assert
    assert seen == [[6, 7, 8]]
    assert target.name in caplog.text and "again" in caplog.text
    assert caplog.text.count("skipped") == 3
    assert _per_shot(tmp_path) == before


def test_on_part_runs_after_each_part_is_written(
    site: tuple[Path, Path], tmp_path: Path
) -> None:
    # Arrange
    counts: list[int] = []

    def on_part() -> None:
        counts.append(len(list(tmp_path.glob("shard_*.npz"))))

    # Act
    jobs.eval_rank(_cfg(site), 0, 1, tmp_path, on_part=on_part)
    jobs.eval_rank(_cfg(site), 0, 1, tmp_path, on_part=on_part)
    # Assert
    assert counts == [1, 2, 3, 4]


def test_a_directory_of_another_part_count_is_refused_before_decoding(
    site: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs.eval_rank(_cfg(site, part_items=3), 0, 1, tmp_path)
    _no_build(monkeypatch)
    with pytest.raises(ValueError, match="part counts"):
        jobs.eval_rank(_cfg(site, part_items=4), 0, 1, tmp_path)
