"""Latency of a batch-1 run (`decoder_eval.latency`)."""

from __future__ import annotations

import numpy as np
import pytest
from eval_fakes import FakeStreams, FakeWindowDecoder
from qec_atom.data.window_data import WindowKind

from decoder_eval.cascade import Entry, run_streams
from decoder_eval.latency import summarize
from decoder_eval.results import LAUNCH_DTYPE, RankResult

#: (entry, kind, seconds, cold, stream index, window)
Launch = tuple[int, str, float, bool, int, int]


def _result(launches: list[Launch], width: int = 1) -> RankResult:
    table = np.array(
        [(e, k, 1, width, s, c, 0.0, i, w) for e, k, s, c, i, w in launches],
        dtype=LAUNCH_DTYPE,
    )
    n = 3
    return RankResult(
        index=np.array([10, 11, 12], dtype=np.int64),
        pred=np.zeros((n, 1), dtype=bool),
        target=np.zeros((n, 1), dtype=bool),
        accept=np.zeros((n, 2), dtype=np.int8),
        launches=table,
        entries=("bp", "ml"),
        wall_seconds=1.0,
    )


LAUNCHES: list[Launch] = [
    (0, "body", 9.0, True, 10, 0),  # cold, its window is dropped
    (1, "body", 1.0, False, 10, 0),
    (0, "body", 2.0, False, 11, 0),
    (1, "body", 3.0, False, 11, 0),
    (0, "body", 4.0, False, 11, 1),
    (0, "epilogue", 5.0, False, 12, 1),
    (1, "body", 6.0, True, 12, 0),
]


def test_summarize_reports_per_entry_and_kind_without_cold_launches() -> None:
    # Act
    summary = summarize(_result(LAUNCHES), warmup_streams=0)
    # Assert
    bp_body = summary["entries"]["bp"]["body"]
    assert bp_body["count"] == 2
    assert bp_body["median"] == pytest.approx(3.0) and bp_body["max"] == 4.0
    assert summary["entries"]["bp"]["epilogue"]["count"] == 1
    assert summary["entries"]["ml"]["body"]["count"] == 2
    excluded = {"cold_launches": 2, "warmup_launches": 0, "windows": 2}
    assert summary["excluded"] == excluded


def test_summarize_sums_the_entries_a_window_visited() -> None:
    summary = summarize(_result(LAUNCHES), warmup_streams=0)
    windows = summary["windows"]
    assert windows["count"] == 3
    assert windows["max"] == pytest.approx(5.0)
    assert windows["median"] == pytest.approx(5.0)
    assert windows["p90"] <= windows["p99"] <= windows["max"]


def test_summarize_drops_the_warmup_streams() -> None:
    summary = summarize(_result(LAUNCHES), warmup_streams=2)
    assert summary["excluded"]["warmup_launches"] == 4
    assert summary["entries"]["bp"]["epilogue"]["count"] == 1
    assert "body" not in summary["entries"]["bp"]
    assert summary["windows"]["count"] == 1


def test_summarize_of_nothing_left_has_empty_statistics() -> None:
    summary = summarize(_result(LAUNCHES), warmup_streams=3)
    assert summary["windows"] == {
        "count": 0,
        "median": None,
        "p90": None,
        "p99": None,
        "max": None,
    }


def test_summarize_refuses_a_run_that_is_not_batch_one() -> None:
    with pytest.raises(ValueError, match="batch"):
        summarize(_result(LAUNCHES, width=4), warmup_streams=0)


def test_a_batch_one_run_times_every_window_once() -> None:
    # Arrange
    streams = FakeStreams(num_windows=4)
    entries = [
        Entry("a", FakeWindowDecoder(1, 0.5, 5), 1),
        Entry("b", FakeWindowDecoder(2, 0.5, 5), 1, frozenset(WindowKind)),
    ]
    result = run_streams(entries, streams, range(6), prefetch=0)
    # Act
    summary = summarize(result, warmup_streams=1)
    # Assert
    dropped = summary["excluded"]["windows"]
    assert summary["windows"]["count"] == 5 * 4 - dropped
    assert summary["excluded"]["cold_launches"] == 2
    assert summary["entries"]["a"]["body"]["max"] == pytest.approx(0.002)


def test_a_run_from_a_later_item_drops_its_own_warmup_streams() -> None:
    # Arrange: items 10 to 15, as a run with a first item past 0 decodes them
    streams = FakeStreams(num_windows=4)
    entries = [
        Entry("a", FakeWindowDecoder(1, 0.5, 5), 1),
        Entry("b", FakeWindowDecoder(2, 0.5, 5), 1, frozenset(WindowKind)),
    ]
    result = run_streams(entries, streams, range(10, 16), prefetch=0)
    # Act
    summary = summarize(result, warmup_streams=2)
    # Assert: launches name the stream by its item; the first two streams' four
    # windows take at least eight launches, at most the two cold ones not warm
    assert set(result.launches["index"].tolist()) == set(range(10, 16))
    assert summary["excluded"]["warmup_launches"] >= 2 * 4 - 2
