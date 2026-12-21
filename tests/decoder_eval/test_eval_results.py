"""Rank shards and their reduction (`decoder_eval.results`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from decoder_eval.results import (
    LAUNCH_DTYPE,
    RankResult,
    rank_shards,
    read_shard,
    reduce,
    shard_name,
    write_shard,
)


def _launches(rows: list[tuple[int, str, int, int, float, bool, float]]) -> np.ndarray:
    return np.array([(*r, 0, 0) for r in rows], dtype=LAUNCH_DTYPE)


def _result(index: list[int], wall: float = 2.0) -> RankResult:
    """
    Four streams of three windows: stream 0 right and accepted, 1 wrong and
    accepted (silently wrong), 2 wrong with an unaccepted window, 3 right with one.
    """
    n = len(index)
    pred = np.zeros((n, 2), dtype=bool)
    target = np.zeros((n, 2), dtype=bool)
    accept = np.zeros((n, 3), dtype=np.int8)
    for r, i in enumerate(index):
        if i % 4 in (1, 2):
            pred[r, 0] = True
        if i % 4 in (2, 3):
            accept[r, 1] = -1
        if i % 4 == 0:
            accept[r, 2] = 1
    launches = _launches(
        [
            (0, "body", 3, 4, 0.5, True, 1.5),
            (0, "body", 4, 4, 0.25, False, 0.0),
            (1, "epilogue", 1, 2, 0.125, True, 0.5),
        ]
    )
    return RankResult(
        index=np.array(index, dtype=np.int64),
        pred=pred,
        target=target,
        accept=accept,
        launches=launches,
        entries=("bp", "ml"),
        wall_seconds=wall,
    )


def test_write_shard_names_rank_world_part_and_parts_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    # Act
    path = write_shard(tmp_path, 1, 3, _result([4, 5]), part=2, parts=5)
    one = write_shard(tmp_path, 0, 3, _result([0, 1]))
    # Assert
    assert path == tmp_path / "shard_0001_of_0003_part_0002_of_0005.npz"
    assert one == tmp_path / shard_name(0, 3, 0, 1)
    assert one.name == "shard_0000_of_0003_part_0000_of_0001.npz"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([path.name, one.name])


@pytest.mark.parametrize(("part", "parts"), [(2, 2), (-1, 2), (0, 0)])
def test_write_shard_refuses_a_part_outside_its_count(
    tmp_path: Path, part: int, parts: int
) -> None:
    with pytest.raises(ValueError, match="part"):
        write_shard(tmp_path, 0, 1, _result([0]), part=part, parts=parts)


def test_a_shard_reads_back_as_the_result(tmp_path: Path) -> None:
    result = _result([4, 5, 6])
    back = read_shard(write_shard(tmp_path, 0, 1, result))
    assert back.entries == result.entries and back.wall_seconds == result.wall_seconds
    for field in ("index", "pred", "target", "accept", "launches"):
        assert np.array_equal(getattr(back, field), getattr(result, field)), field


def test_reduce_waits_for_every_shard(tmp_path: Path) -> None:
    assert reduce(tmp_path, num_items=8, num_rounds=10) is None
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    assert reduce(tmp_path, num_items=8, num_rounds=10) is None
    assert not (tmp_path / "summary.json").exists()


def test_reduce_writes_the_same_bytes_every_time(tmp_path: Path) -> None:
    # Arrange
    write_shard(tmp_path, 1, 2, _result([4, 5, 6, 7], wall=3.0))
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    # Act
    first = reduce(tmp_path, num_items=8, num_rounds=10)
    names = ("failed_shots.npz", "summary.json")
    blobs = [(tmp_path / n).read_bytes() for n in names]
    second = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert
    assert first == second
    assert blobs == [(tmp_path / n).read_bytes() for n in names]
    assert json.loads(blobs[1]) == first
    assert not (tmp_path / "per_shot.npz").exists()


def test_reduce_lists_the_failed_shots_in_index_order(tmp_path: Path) -> None:
    # Arrange: rank 1 first, so the shots with a block error arrive out of order
    write_shard(tmp_path, 1, 2, _result([4, 5, 6, 7]))
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert: _result's shots 1 and 2 of every 4 are wrong
    assert summary is not None
    with np.load(tmp_path / "failed_shots.npz") as failed:
        index = failed["index"]
    assert index.dtype == np.int64
    assert index.tolist() == [1, 2, 5, 6]
    assert len(index) == summary["ler"]["block_errors"]


def test_reduce_lists_the_unaccepted_windows_by_stream_then_window(
    tmp_path: Path,
) -> None:
    # Arrange: rank 1 first; stream 6 gets a second unaccepted window, its last
    late = _result([4, 5, 6, 7])
    late.accept[2, 2] = -1
    write_shard(tmp_path, 1, 2, late)
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert: _result's streams 2 and 3 of every 4 have window 1 unaccepted
    assert summary is not None
    with np.load(tmp_path / "unaccepted_shots.npz") as record:
        index, window, num_windows = (
            record["index"],
            record["window"],
            int(record["num_windows"]),
        )
    assert (index.dtype, window.dtype) == (np.int64, np.int32)
    assert index.tolist() == [2, 3, 6, 6, 7]
    assert window.tolist() == [1, 1, 1, 2, 1]
    assert num_windows == 3
    assert len(set(index.tolist())) == summary["unaccepted_streams"]


def test_reduce_writes_the_unaccepted_record_with_the_same_bytes_every_time(
    tmp_path: Path,
) -> None:
    # Arrange
    write_shard(tmp_path, 0, 1, _result([0, 1, 2, 3]))
    # Act
    reduce(tmp_path, num_items=4, num_rounds=10)
    first = (tmp_path / "unaccepted_shots.npz").read_bytes()
    reduce(tmp_path, num_items=4, num_rounds=10)
    # Assert
    assert first == (tmp_path / "unaccepted_shots.npz").read_bytes()


def test_reduce_without_the_windows_in_every_shard_writes_no_unaccepted_record(
    tmp_path: Path,
) -> None:
    # Arrange: one shard without the record
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    write_shard(tmp_path, 1, 2, _result([4, 5, 6, 7]))
    old = tmp_path / shard_name(0, 2)
    with np.load(old) as shard:
        kept = {k: shard[k] for k in shard.files if "unaccepted" not in k}
    np.savez(old, **kept)
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert
    assert summary is not None and summary["unaccepted_streams"] == 4
    assert not (tmp_path / "unaccepted_shots.npz").exists()


def test_reduce_reads_only_the_partial_reduction_of_each_shard(tmp_path: Path) -> None:
    # Arrange: the shards lose every per-shot and per-launch array
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    write_shard(tmp_path, 1, 2, _result([4, 5, 6, 7], wall=3.0))
    expected = reduce(tmp_path, num_items=8, num_rounds=10)
    dropped = {"index", "pred", "target", "accept", "launches"}
    for path in tmp_path.glob("shard_*.npz"):
        with np.load(path) as shard:
            kept = {k: shard[k] for k in shard.files if k not in dropped}
        np.savez(path, **kept)
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert
    assert summary == expected


def test_reduce_reports_the_rates_and_the_entries(tmp_path: Path) -> None:
    # Arrange
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    write_shard(tmp_path, 1, 2, _result([4, 5, 6, 7], wall=3.0))
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert
    assert summary is not None
    assert summary["ler"]["num_shots"] == 8 and summary["ler"]["block_errors"] == 4
    assert summary["ler"]["ler_lower"] < 0.5 < summary["ler"]["ler_upper"]
    assert 0 < summary["ler"]["ler_per_round"] < 0.5
    post = summary["post_selected"]
    assert (post["num_shots"], post["block_errors"], post["discarded"]) == (4, 2, 4)
    assert summary["unaccepted_streams"] == 4
    assert summary["silently_wrong_streams"] == 2
    # the JSON file sorts its keys, so the cascade order is stated apart
    assert summary["entry_order"] == ["bp", "ml"]
    bp, ml = summary["entries"]["bp"], summary["entries"]["ml"]
    assert (bp["windows_seen"], bp["windows_accepted"]) == (14, 18)
    assert (ml["windows_seen"], ml["windows_accepted"]) == (2, 2)
    assert ml["cold_launches"] == 2
    assert bp["seconds"] == pytest.approx(1.5)
    assert bp["load_seconds"] == pytest.approx(3.0)
    assert summary["wall_seconds"] == 3.0
    assert summary["windows_per_second"] == pytest.approx(24 / 3.0)
    assert summary["padding_share"] == pytest.approx(1 - 16 / 20)


#: the normal quantile of a two-sided 95% interval
Z95 = 1.959963984540054


def _wilson95(errors: int, shots: int) -> tuple[float, float]:
    """The 95% Wilson score interval of `errors / shots`, for 0 < errors < shots."""
    p = errors / shots
    scale = 1 + Z95**2 / shots
    centre = (p + Z95**2 / (2 * shots)) / scale
    half = Z95 * math.sqrt(p * (1 - p) / shots + Z95**2 / (4 * shots**2)) / scale
    return centre - half, centre + half


def _per_round(rate: float, rounds: int) -> float:
    """A stream's rate as a rate per round: each round fails alike and alone."""
    return 1 - (1 - rate) ** (1 / rounds)


def _counted(index: list[int], wrong: set[int], unaccepted: set[int]) -> RankResult:
    """
    `_result`'s streams of three windows, `wrong` with a wrong observable and
    `unaccepted` with window 1 unaccepted.
    """
    result = _result(index)
    for r, i in enumerate(index):
        result.pred[r] = [i in wrong, False]
        result.accept[r] = [0, -1 if i in unaccepted else 0, 0]
    return result


def test_reduce_reports_every_rate_at_95_percent_and_the_run_s_rounds(
    tmp_path: Path,
) -> None:
    # Arrange: 10 streams of 12 rounds; 3 wrong, 3 unaccepted, 1 of the 7
    # accepted wrong
    wrong, unaccepted = {1, 4, 6}, {4, 6, 9}
    write_shard(tmp_path, 0, 2, _counted([0, 1, 2, 3, 4], wrong, unaccepted))
    write_shard(tmp_path, 1, 2, _counted([5, 6, 7, 8, 9], wrong, unaccepted))
    rounds = 12
    # Act
    summary = reduce(tmp_path, num_items=10, num_rounds=rounds)
    # Assert
    assert summary is not None
    assert summary["num_rounds"] == rounds
    for key, errors, shots in (("ler", 3, 10), ("post_selected", 1, 7)):
        rate = summary[key]
        lower, upper = _wilson95(errors, shots)
        expected = {
            "num_shots": shots,
            "block_errors": errors,
            "ler": errors / shots,
            "ler_lower": lower,
            "ler_upper": upper,
            "ler_per_round": _per_round(errors / shots, rounds),
            "ler_per_round_lower": _per_round(lower, rounds),
            "ler_per_round_upper": _per_round(upper, rounds),
        }
        for name, value in expected.items():
            assert rate[name] == pytest.approx(value, rel=1e-12, abs=0), (key, name)


@pytest.mark.parametrize(
    ("second", "match"),
    [
        ([4, 5, 6, 6], "indices"),
        ([4, 5, 6], "indices"),
        ([3, 4, 5, 6, 7], "indices"),
        ([4, 5, 7, 8], "indices"),
        # a repeat that keeps both of the run's bounds
        ([4, 5, 6, 7, 7], "indices"),
    ],
)
def test_reduce_refuses_shards_that_do_not_cover_the_dataset_once(
    tmp_path: Path, second: list[int], match: str
) -> None:
    write_shard(tmp_path, 0, 2, _result([0, 1, 2, 3]))
    write_shard(tmp_path, 1, 2, _result(second))
    with pytest.raises(ValueError, match=match):
        reduce(tmp_path, num_items=8, num_rounds=10)


def test_reduce_takes_shards_of_a_run_that_starts_past_the_first_item(
    tmp_path: Path,
) -> None:
    # Arrange: a run of the dataset's items 4 to 11
    write_shard(tmp_path, 0, 2, _result([4, 5, 6, 7]))
    write_shard(tmp_path, 1, 2, _result([8, 9, 10, 11]))
    # Act
    summary = reduce(tmp_path, num_items=8, num_rounds=10, first_item=4)
    # Assert
    assert summary is not None and summary["num_streams"] == 8
    with pytest.raises(ValueError, match="indices"):
        reduce(tmp_path, num_items=8, num_rounds=10)


def test_reduce_refuses_shards_of_two_worlds(tmp_path: Path) -> None:
    write_shard(tmp_path, 0, 1, _result([0, 1]))
    write_shard(tmp_path, 0, 2, _result([0, 1]))
    with pytest.raises(ValueError, match="world"):
        reduce(tmp_path, num_items=2, num_rounds=10)


def test_reduce_refuses_shards_of_two_cascades(tmp_path: Path) -> None:
    write_shard(tmp_path, 0, 2, _result([0, 1]))
    other = _result([2, 3])
    write_shard(
        tmp_path,
        1,
        2,
        RankResult(**{**other.__dict__, "entries": ("bp", "other")}),
    )
    with pytest.raises(ValueError, match="entries"):
        reduce(tmp_path, num_items=4, num_rounds=10)


def _parts(index: list[int], sizes: list[int], walls: list[float]) -> list[RankResult]:
    """`_result(index)` cut into parts of `sizes` rows, each with its wall time."""
    whole = _result(index)
    out, start = [], 0
    for size, wall in zip(sizes, walls, strict=True):
        rows = slice(start, start + size)
        out.append(
            RankResult(
                index=whole.index[rows],
                pred=whole.pred[rows],
                target=whole.target[rows],
                accept=whole.accept[rows],
                launches=whole.launches,
                entries=whole.entries,
                wall_seconds=wall,
            )
        )
        start += size
    return out


def test_reduce_waits_for_every_part_of_every_rank(tmp_path: Path) -> None:
    # Arrange
    first = _parts([0, 1, 2, 3], [3, 1], [1.0, 1.0])
    second = _parts([4, 5, 6, 7], [3, 1], [1.0, 1.0])
    write_shard(tmp_path, 0, 2, first[0], part=0, parts=2)
    write_shard(tmp_path, 0, 2, first[1], part=1, parts=2)
    write_shard(tmp_path, 1, 2, second[1], part=1, parts=2)
    # Act
    pending = reduce(tmp_path, num_items=8, num_rounds=10)
    write_shard(tmp_path, 1, 2, second[0], part=0, parts=2)
    done = reduce(tmp_path, num_items=8, num_rounds=10)
    # Assert
    assert pending is None
    assert done is not None and done["num_streams"] == 8


def test_parts_reduce_to_the_one_part_result_with_summed_walls_and_entries(
    tmp_path: Path,
) -> None:
    # Arrange
    whole = tmp_path / "whole"
    write_shard(whole, 0, 2, _result([0, 1, 2, 3], wall=2.0))
    write_shard(whole, 1, 2, _result([4, 5, 6, 7], wall=3.0))
    split = tmp_path / "split"
    for rank, (index, walls) in enumerate(
        [([0, 1, 2, 3], [0.5, 0.25, 1.25]), ([4, 5, 6, 7], [2.0, 0.5, 1.5])]
    ):
        for p, part in enumerate(_parts(index, [1, 2, 1], walls)):
            write_shard(split, rank, 2, part, part=p, parts=3)
    # Act
    one = reduce(whole, num_items=8, num_rounds=10)
    many = reduce(split, num_items=8, num_rounds=10)
    # Assert
    assert one is not None and many is not None
    assert many["rank_wall_seconds"] == [2.0, 4.0]
    assert many["wall_seconds"] == 4.0
    for name in ("bp", "ml"):
        for key in ("windows_seen", "launches", "cold_launches"):
            assert many["entries"][name][key] == 3 * one["entries"][name][key]
        assert (
            many["entries"][name]["windows_accepted"]
            == (one["entries"][name]["windows_accepted"])
        )
    for key in ("ler", "post_selected", "unaccepted_streams", "num_windows"):
        assert many[key] == one[key]


def test_reduce_refuses_a_rank_with_two_part_counts(tmp_path: Path) -> None:
    # Arrange
    write_shard(tmp_path, 0, 1, _result([0, 1]), part=0, parts=2)
    write_shard(tmp_path, 0, 1, _result([0, 1]), part=0, parts=3)
    # Act, Assert
    with pytest.raises(ValueError, match="part counts.*part size changed"):
        reduce(tmp_path, num_items=2, num_rounds=10)


def test_reduce_refuses_a_shard_of_the_old_name(tmp_path: Path) -> None:
    write_shard(tmp_path, 0, 1, _result([0, 1]))
    (tmp_path / "shard_0000_of_0001.npz").write_bytes(b"old")
    with pytest.raises(ValueError, match="shard_0000_of_0001.npz"):
        reduce(tmp_path, num_items=2, num_rounds=10)


def test_rank_shards_lists_the_existing_parts_of_one_rank(tmp_path: Path) -> None:
    # Arrange
    write_shard(tmp_path, 0, 2, _result([0]), part=1, parts=3)
    write_shard(tmp_path, 1, 2, _result([2]), part=0, parts=2)
    # Act
    found = rank_shards(tmp_path, 0, 2, 3)
    # Assert
    assert found == {1: tmp_path / shard_name(0, 2, 1, 3)}
    assert rank_shards(tmp_path / "missing", 0, 2, 3) == {}


@pytest.mark.parametrize(
    ("world", "parts", "match"), [(3, 3, "world"), (2, 4, "part counts")]
)
def test_rank_shards_refuses_another_world_or_part_count(
    tmp_path: Path, world: int, parts: int, match: str
) -> None:
    write_shard(tmp_path, 0, 2, _result([0]), part=1, parts=3)
    with pytest.raises(ValueError, match=match):
        rank_shards(tmp_path, 0, world, parts)
