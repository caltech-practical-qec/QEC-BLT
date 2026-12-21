"""
A part's run saved between two launches and continued by a later attempt
(`decoder_eval.checkpoint`, fake decoders, CPU).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from eval_fakes import FakeFullShotDecoder, FakeShots, FakeStreams, FakeWindowDecoder
from qec_atom.data.window_data import WindowKind

from decoder_eval.cascade import (
    Entry,
    run_full_shot,
    run_full_shot_parts,
    run_stream_parts,
    run_streams,
)
from decoder_eval.checkpoint import Checkpointer, checkpoint_name
from decoder_eval.results import RankResult

P, B, E = WindowKind.PROLOGUE, WindowKind.BODY, WindowKind.EPILOGUE
IMPRINT = 5
WINDOWS = 6
IDS = list(range(10))
STOP_AT = 20


def _window_entries() -> list[Entry]:
    edges, every = frozenset({P, E}), frozenset({P, B, E})
    return [
        Entry("edge", FakeWindowDecoder(1, 0.5, IMPRINT, edges), 2, edges),
        Entry("bp", FakeWindowDecoder(2, 0.6, IMPRINT, every), 3, every),
        Entry("ml", FakeWindowDecoder(3, 0.3, IMPRINT, every), 2, every),
    ]


def _shot_entries() -> list[Entry]:
    return [
        Entry("a", FakeFullShotDecoder(1, 0.5), 3),
        Entry("b", FakeFullShotDecoder(2, 0.4), 2),
    ]


def _die_after(commits: int) -> Callable[[int], None]:
    """A progress callback that kills the run once `commits` windows are committed."""
    seen = 0

    def progress(n: int) -> None:
        nonlocal seen
        seen += n
        if seen >= commits:
            raise RuntimeError("killed")

    return progress


def _stopped_streams(path: Path, prefetch: int = 2) -> Checkpointer:
    """
    Run the stream cascade, saving after every launch, until it is killed after
    `STOP_AT` commits: the checkpoint is of the launch before.
    """
    checkpoint = Checkpointer(path, 0.0)
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    with pytest.raises(RuntimeError, match="killed"):
        list(
            run_stream_parts(
                _window_entries(),
                streams,
                [IDS],
                prefetch=prefetch,
                checkpoint=checkpoint,
                progress=_die_after(STOP_AT),
            )
        )
    return checkpoint


def _same_items(got: RankResult, want: RankResult) -> None:
    for key in ("index", "pred", "target", "accept"):
        assert np.array_equal(getattr(got, key), getattr(want, key)), key
    # every window went through the same entries, none of them twice
    assert got.launches["rows"].sum() == want.launches["rows"].sum()


@pytest.mark.parametrize("prefetch", [0, 2])
def test_a_stopped_stream_run_continues_to_the_uninterrupted_result(
    tmp_path: Path, prefetch: int
) -> None:
    # Arrange
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    want = run_streams(_window_entries(), streams, IDS)
    path = tmp_path / checkpoint_name(0, 1)
    _stopped_streams(path, prefetch)
    entries, progress = _window_entries(), list[int]()
    # Act
    (got,) = run_stream_parts(
        entries,
        streams,
        [IDS],
        prefetch=prefetch,
        checkpoint=Checkpointer(path, math.inf),
        progress=progress.append,
    )
    # Assert
    _same_items(got, want)
    decoded = sum(len(e.decoder.rows_seen) for e in entries)  # type: ignore[union-attr]
    assert 0 < decoded < want.launches["rows"].sum()
    assert 0 < progress[0] < STOP_AT
    assert sum(progress) == len(IDS) * WINDOWS


def test_a_stopped_full_shot_run_continues_to_the_uninterrupted_result(
    tmp_path: Path,
) -> None:
    # Arrange
    shots = FakeShots(len(IDS))
    want = run_full_shot(_shot_entries(), shots, IDS)
    path = tmp_path / checkpoint_name(0, 1)
    first = Checkpointer(path, 0.0)
    with pytest.raises(RuntimeError, match="killed"):
        list(
            run_full_shot_parts(
                _shot_entries(),
                shots,
                [IDS],
                checkpoint=first,
                progress=_die_after(4),
            )
        )
    # Act
    (got,) = run_full_shot_parts(
        _shot_entries(), shots, [IDS], checkpoint=Checkpointer(path, math.inf)
    )
    # Assert
    _same_items(got, want)


def test_the_wall_time_of_a_continued_part_includes_the_earlier_attempt(
    tmp_path: Path,
) -> None:
    # Arrange
    path = tmp_path / checkpoint_name(0, 1)
    _stopped_streams(path)
    again = Checkpointer(path, math.inf)
    saved = again.load(np.asarray(IDS), ("edge", "bp", "ml"))
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    # Act
    (got,) = run_stream_parts(_window_entries(), streams, [IDS], checkpoint=again)
    # Assert
    assert saved is not None and 0.0 < saved.wall_seconds < got.wall_seconds


def test_a_period_of_zero_saves_after_every_launch_and_calls_on_save(
    tmp_path: Path,
) -> None:
    # Arrange
    path = tmp_path / checkpoint_name(0, 1)
    saves: list[bool] = []
    checkpoint = Checkpointer(path, 0.0, on_save=lambda: saves.append(path.exists()))
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    # Act
    (got,) = run_stream_parts(_window_entries(), streams, [IDS], checkpoint=checkpoint)
    # Assert
    assert saves == [True] * len(got.launches)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_no_checkpoint_is_written_before_the_period_has_passed(tmp_path: Path) -> None:
    path = tmp_path / checkpoint_name(0, 1)
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    list(
        run_stream_parts(
            _window_entries(), streams, [IDS], checkpoint=Checkpointer(path, math.inf)
        )
    )
    assert not path.exists()


@pytest.mark.parametrize(
    "other", ["items", "entries", "garbage", "other arrays", "missing"]
)
def test_a_checkpoint_that_is_not_of_the_part_is_not_loaded(
    tmp_path: Path, other: str
) -> None:
    # Arrange
    path = tmp_path / checkpoint_name(0, 1)
    checkpoint = _stopped_streams(path)
    index, entries = np.asarray(IDS), ("edge", "bp", "ml")
    if other == "items":
        index = index + 1
    elif other == "entries":
        entries = ("edge", "bp", "other")
    elif other == "garbage":
        path.write_bytes(b"not a checkpoint")
    elif other == "other arrays":
        np.savez(path, index=index)
    else:
        checkpoint.clear()
    # Act, Assert
    assert checkpoint.load(index, entries) is None


def _damaged(whole: bytes) -> list[bytes]:
    """Truncations of a file and copies with one byte flipped, over its length."""
    cuts = [whole[: len(whole) * k // 8] for k in range(8)] + [whole[:-1]]
    flips = [
        whole[:at] + bytes([whole[at] ^ 0xFF]) + whole[at + 1 :]
        for at in range(0, len(whole), max(1, len(whole) // 97))
    ]
    return cuts + flips


def test_a_damaged_checkpoint_is_never_raised_on_and_never_loaded_changed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    path = tmp_path / checkpoint_name(0, 1)
    checkpoint = _stopped_streams(path)
    index, entries = np.asarray(IDS), ("edge", "bp", "ml")
    saved = checkpoint.load(index, entries)
    assert saved is not None
    refused = 0
    # Act
    with caplog.at_level(logging.WARNING, logger="decoder_eval.checkpoint"):
        for damaged in _damaged(path.read_bytes()):
            path.write_bytes(damaged)
            state = checkpoint.load(index, entries)
            # Assert
            if state is None:
                refused += 1
                continue
            for key in ("window", "imprint", "obs", "accept", "stamp", "queued"):
                assert np.array_equal(getattr(state, key), getattr(saved, key)), key
            assert np.array_equal(state.launches, saved.launches)
    assert refused > 9 and caplog.text.count("starts over") == refused


def test_a_run_with_a_damaged_checkpoint_warns_and_starts_the_part_over(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    streams = FakeStreams(num_windows=WINDOWS, imprint_width=IMPRINT)
    want = run_streams(_window_entries(), streams, IDS)
    path = tmp_path / checkpoint_name(0, 1)
    _stopped_streams(path)
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    entries = _window_entries()
    # Act
    with caplog.at_level(logging.WARNING, logger="decoder_eval.checkpoint"):
        (got,) = run_stream_parts(
            entries, streams, [IDS], checkpoint=Checkpointer(path, math.inf)
        )
    # Assert
    _same_items(got, want)
    decoded = sum(len(e.decoder.rows_seen) for e in entries)  # type: ignore[union-attr]
    assert decoded == want.launches["rows"].sum()
    assert path.name in caplog.text and "starts over" in caplog.text


def test_the_checkpoint_is_named_by_rank_and_world() -> None:
    assert checkpoint_name(2, 16) == "checkpoint_0002_of_0016.npz"
