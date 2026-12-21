"""The acceptance table of a run directory (`scripts/show_acceptance.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import show_acceptance  # noqa: E402

from decoder_eval.results import (  # noqa: E402
    LAUNCH_DTYPE,
    RankResult,
    reduce,
    write_shard,
)


def _full_shots() -> RankResult:
    """
    Six shots of a three-entry cascade: 0 and 1 accepted first (1 wrong), 2 and 3
    by the second entry (3 wrong), 4 by the last, 5 by none and wrong.
    """
    accept = np.array([[0], [0], [1], [1], [2], [-1]], dtype=np.int8)
    pred = np.zeros((6, 1), dtype=bool)
    pred[[1, 3, 5]] = True
    return RankResult(
        index=np.arange(6, dtype=np.int64),
        pred=pred,
        target=np.zeros((6, 1), dtype=bool),
        accept=accept,
        launches=np.array([(0, "full_shot", 6, 8, 0.5, True, 1.0, 0, 0)], LAUNCH_DTYPE),
        entries=("ml_first", "bp", "ml_final"),
        wall_seconds=1.0,
    )


def test_a_full_shot_run_shows_each_entry_s_accepted_and_wrong_shots(
    tmp_path: Path,
) -> None:
    # Arrange
    write_shard(tmp_path, 0, 1, _full_shots())
    reduce(tmp_path, num_items=6, num_rounds=12)
    # Act
    text = show_acceptance.describe(tmp_path, should_write_shots=True)
    # Assert: the header counts the shots decoded wrong ("failed"); entries in
    # cascade order, with accepted and wrong counts
    assert text.splitlines()[0] == f"{tmp_path}: 6 items of 1 window(s), 3 failed"
    rows = [line.split() for line in text.splitlines()[2:5]]
    assert [(r[0], r[2], r[3]) for r in rows] == [
        ("ml_first", "2", "1"),
        ("bp", "2", "1"),
        ("ml_final", "1", "0"),
    ]
    assert "unaccepted windows: 1" in text
    assert (tmp_path / show_acceptance.SHOTS_CSV).read_text().splitlines() == [
        "index,entry,wrong",
        "1,ml_first,1",
        "2,bp,0",
        "3,bp,1",
        "4,ml_final,0",
        "5,none,1",
    ]


def test_a_summary_without_an_entry_order_shows_the_record_s_order(
    tmp_path: Path,
) -> None:
    # Arrange: a summary without `entry_order`, whose entries sit by name
    write_shard(tmp_path, 0, 1, _full_shots())
    reduce(tmp_path, num_items=6, num_rounds=12)
    summary = json.loads((tmp_path / "summary.json").read_text())
    del summary["entry_order"]
    (tmp_path / "summary.json").write_text(json.dumps(summary, sort_keys=True))
    # Act
    text = show_acceptance.describe(tmp_path, should_write_shots=False)
    # Assert: the acceptance record's order, each entry with its own counts
    rows = [line.split() for line in text.splitlines()[2:5]]
    assert [(r[0], r[2], r[3]) for r in rows] == [
        ("ml_first", "2", "1"),
        ("bp", "2", "1"),
        ("ml_final", "1", "0"),
    ]


def _streams() -> RankResult:
    """
    Three streams of four windows of a two-entry cascade; the windows no entry
    accepted: two first windows, one window between and one last window.
    """
    accept = np.array([[-1, 0, 1, 0], [-1, -1, 0, 0], [0, 1, 0, -1]], dtype=np.int8)
    return RankResult(
        index=np.arange(3, dtype=np.int64),
        pred=np.array([[False], [True], [False]]),
        target=np.zeros((3, 1), dtype=bool),
        accept=accept,
        launches=np.array([(0, "body", 3, 8, 0.5, True, 1.0, 0, 1)], LAUNCH_DTYPE),
        entries=("ml", "bp"),
        wall_seconds=1.0,
    )


def test_a_stream_run_shows_its_unaccepted_windows_by_position(tmp_path: Path) -> None:
    # Arrange
    write_shard(tmp_path, 0, 1, _streams())
    reduce(tmp_path, num_items=3, num_rounds=40)
    # Act
    text = show_acceptance.describe(tmp_path, should_write_shots=True)
    # Assert: no wrong column, the entries in cascade order, the unaccepted
    # windows split by their position in the stream, and no shot table
    lines = text.splitlines()
    assert lines[1].split() == ["entry", "seen", "accepted"]
    assert [(r.split()[0], r.split()[2]) for r in lines[2:4]] == [
        ("ml", "6"),
        ("bp", "2"),
    ]
    assert lines[4] == "  unaccepted windows: 4 (first 2, last 1, between 1)"
    assert not (tmp_path / show_acceptance.SHOTS_CSV).exists()
