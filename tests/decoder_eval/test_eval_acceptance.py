"""
The sparse acceptance record of a full-shot run and its reuse
(`decoder_eval.acceptance`, `decoder_eval.results`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eval_fakes import FakeFullShotDecoder, FakeShots

from decoder_eval.acceptance import ACCEPTANCE, Acceptance, read_acceptance
from decoder_eval.cascade import Entry, run_full_shot
from decoder_eval.results import RankResult, rebase, reduce, write_shard

SHOTS = 60
PARTS = [range(0, 25), range(25, 60)]
#: the summary keys that describe what was decoded, not how
OUTCOME = ("ler", "post_selected", "unaccepted_streams", "silently_wrong_streams")


def _entries(seeds: list[int], rates: list[float]) -> list[Entry]:
    return [
        Entry(f"e{seed}", FakeFullShotDecoder(seed, rate), 4)
        for seed, rate in zip(seeds, rates, strict=True)
    ]


def _run(run_dir: Path, entries: list[Entry]) -> dict[str, object]:
    """Decode every part with the whole cascade, write its shard and reduce."""
    shots = FakeShots(SHOTS)
    for p, items in enumerate(PARTS):
        result = run_full_shot(entries, shots, items)
        write_shard(run_dir, 0, 1, result, part=p, parts=len(PARTS))
    summary = reduce(run_dir, num_items=SHOTS, num_rounds=3)
    assert summary is not None
    return summary


def _run_reusing(
    run_dir: Path, entries: list[Entry], source: Path, prefix: int
) -> dict[str, object]:
    """Decode what `source`'s first `prefix` entries rejected with the rest."""
    record = read_acceptance(source / ACCEPTANCE)
    names = tuple(e.name for e in entries)
    shots = FakeShots(SHOTS)
    for p, items in enumerate(PARTS):
        todo, reused = record.part(items, prefix)
        tail = run_full_shot(entries[prefix:], shots, todo)
        write_shard(
            run_dir,
            0,
            1,
            rebase(tail, names, prefix),
            part=p,
            parts=len(PARTS),
            reused=reused,
        )
    summary = reduce(run_dir, num_items=SHOTS, num_rounds=3)
    assert summary is not None
    return summary


def _whole(run_dir: Path) -> RankResult:
    """One uncached run of the four-entry source cascade."""
    _run(run_dir, _entries([1, 2, 3, 4], [0.5, 0.4, 0.5, 0.6]))
    result = run_full_shot(
        _entries([1, 2, 3, 4], [0.5, 0.4, 0.5, 0.6]), FakeShots(SHOTS), range(SHOTS)
    )
    return result


def test_reduce_writes_the_shots_the_first_entry_rejected_with_their_entry(
    tmp_path: Path,
) -> None:
    # Act
    result = _whole(tmp_path)
    record = read_acceptance(tmp_path / ACCEPTANCE)
    # Assert
    accept = result.accept[:, 0]
    fell = accept != 0
    assert 0 < fell.sum() < SHOTS
    assert record.entries == ("e1", "e2", "e3", "e4")
    assert record.fallback_index.tolist() == result.index[fell].tolist()
    assert record.fallback_entry.tolist() == accept[fell].tolist()
    assert record.fallback_entry.dtype == np.int8
    wrong = (result.pred != result.target).any(axis=1)
    assert record.failed.tolist() == result.index[wrong].tolist()


def test_reduce_writes_the_same_acceptance_bytes_every_time(tmp_path: Path) -> None:
    _whole(tmp_path)
    first = (tmp_path / ACCEPTANCE).read_bytes()
    reduce(tmp_path, num_items=SHOTS, num_rounds=3)
    assert (tmp_path / ACCEPTANCE).read_bytes() == first


def test_a_part_decodes_the_shots_the_prefix_rejected_and_reuses_the_rest() -> None:
    # Arrange: of shots 10..19, 11 fell to entry 1, 13 to entry 2, 15 to none
    record = Acceptance(
        entries=("a", "b", "c"),
        fallback_index=np.array([3, 11, 13, 15, 40], dtype=np.int64),
        fallback_entry=np.array([1, 1, 2, -1, 2], dtype=np.int8),
        failed=np.array([10, 13, 15, 44], dtype=np.int64),
    )
    # Act
    todo, reused = record.part(range(10, 20), prefix=2)
    # Assert
    assert todo.tolist() == [13, 15]
    assert reused.items == range(10, 20) and reused.prefix == 2
    assert reused.fallback_index.tolist() == [11]
    assert reused.fallback_entry.tolist() == [1]
    assert reused.failed.tolist() == [10]
    assert record.rejected(2) == 3


@pytest.mark.parametrize("prefix", [0, 4])
def test_a_part_refuses_a_prefix_outside_the_records_entries(prefix: int) -> None:
    record = Acceptance(
        entries=("a", "b", "c"),
        fallback_index=np.zeros(0, dtype=np.int64),
        fallback_entry=np.zeros(0, dtype=np.int8),
        failed=np.zeros(0, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="prefix"):
        record.part(range(4), prefix)


@pytest.mark.parametrize("prefix", [1, 2])
def test_a_run_that_reuses_a_prefix_reduces_to_the_run_that_decodes_everything(
    tmp_path: Path, prefix: int
) -> None:
    # Arrange: the source and the follower share entries 1 and 2
    seeds, rates = [1, 2, 7, 8], [0.5, 0.4, 0.5, 0.7]
    _run(tmp_path / "source", _entries([1, 2, 3, 4], [0.5, 0.4, 0.5, 0.6]))
    alone = _run(tmp_path / "alone", _entries(seeds, rates))
    entries = _entries(seeds, rates)
    # Act
    reusing = _run_reusing(tmp_path / "reusing", entries, tmp_path / "source", prefix)
    # Assert
    for key in OUTCOME:
        assert reusing[key] == alone[key], key
    for name, stats in alone["entries"].items():  # type: ignore[attr-defined]
        for key in ("windows_seen", "windows_accepted"):
            assert reusing["entries"][name][key] == stats[key], (name, key)  # type: ignore[index]
    for name in ("failed_shots.npz", ACCEPTANCE):
        assert (tmp_path / "reusing" / name).read_bytes() == (
            tmp_path / "alone" / name
        ).read_bytes(), name
    assert all(not e.decoder.widths for e in entries[:prefix])  # type: ignore[union-attr]
    decoded = len(read_acceptance(tmp_path / "source" / ACCEPTANCE).fallback_index)
    if prefix == 1:
        assert reusing["reused_items"] == SHOTS - decoded
    assert 0 < reusing["reused_items"] < SHOTS and alone["reused_items"] == 0
    for name in [e.name for e in entries[:prefix]]:
        assert reusing["entries"][name]["launches"] == 0  # type: ignore[index]


def test_a_run_that_reused_a_prefix_is_itself_a_source(tmp_path: Path) -> None:
    # Arrange: a chain, each run reusing the one before
    first = _entries([1, 2, 3], [0.5, 0.4, 0.5])
    second = _entries([1, 2, 5], [0.5, 0.4, 0.6])
    third = _entries([1, 2, 5, 9], [0.5, 0.4, 0.6, 0.5])
    _run(tmp_path / "first", first)
    _run_reusing(tmp_path / "second", second, tmp_path / "first", 2)
    alone = _run(tmp_path / "alone", _entries([1, 2, 5, 9], [0.5, 0.4, 0.6, 0.5]))
    # Act
    chained = _run_reusing(tmp_path / "third", third, tmp_path / "second", 3)
    # Assert
    for key in OUTCOME:
        assert chained[key] == alone[key], key
    assert (tmp_path / "third" / ACCEPTANCE).read_bytes() == (
        tmp_path / "alone" / ACCEPTANCE
    ).read_bytes()
    assert not any(e.decoder.widths for e in third[:3])  # type: ignore[union-attr]


def test_a_windowed_run_writes_no_acceptance_record(tmp_path: Path) -> None:
    # Arrange: two windows per item
    result = RankResult(
        index=np.arange(4, dtype=np.int64),
        pred=np.zeros((4, 2), dtype=bool),
        target=np.zeros((4, 2), dtype=bool),
        accept=np.zeros((4, 2), dtype=np.int8),
        launches=run_full_shot(_entries([1], [1.0]), FakeShots(1), [0]).launches[:0],
        entries=("a",),
        wall_seconds=1.0,
    )
    write_shard(tmp_path, 0, 1, result)
    # Act
    summary = reduce(tmp_path, num_items=4, num_rounds=3)
    # Assert
    assert summary is not None and summary["reused_items"] == 0
    assert not (tmp_path / ACCEPTANCE).exists()


def test_reduce_without_a_record_in_every_shard_writes_no_acceptance(
    tmp_path: Path,
) -> None:
    # Arrange: one shard without the record
    _whole(tmp_path)
    (tmp_path / ACCEPTANCE).unlink()
    old = next(iter(sorted(tmp_path.glob("shard_*.npz"))))
    with np.load(old) as shard:
        kept = {k: shard[k] for k in shard.files if "fallback" not in k}
    kept.pop("reduce_reused")
    np.savez(old, **kept)
    # Act
    summary = reduce(tmp_path, num_items=SHOTS, num_rounds=3)
    # Assert
    assert summary is not None and summary["reused_items"] == 0
    assert not (tmp_path / ACCEPTANCE).exists()
