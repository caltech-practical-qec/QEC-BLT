"""A rank's items decoded in parts under one pool (`decoder_eval.cascade`)."""

from __future__ import annotations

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

P, B, E = WindowKind.PROLOGUE, WindowKind.BODY, WindowKind.EPILOGUE
IMPRINT = 5
PARTS = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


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


def test_each_part_equals_a_run_of_its_items_alone() -> None:
    # Arrange
    streams = FakeStreams(num_windows=5, imprint_width=IMPRINT)
    alone = [run_streams(_window_entries(), streams, part) for part in PARTS]
    # Act
    parts = list(run_stream_parts(_window_entries(), streams, PARTS, prefetch=1))
    # Assert
    assert len(parts) == len(PARTS)
    for got, want, ids in zip(parts, alone, PARTS, strict=True):
        assert got.index.tolist() == ids
        assert np.array_equal(got.pred, want.pred)
        assert np.array_equal(got.accept, want.accept)
        assert np.array_equal(got.target, want.target)
        assert got.entries == want.entries and got.wall_seconds > 0.0


def test_the_decoders_stay_loaded_between_parts_and_unload_at_the_end() -> None:
    # Arrange
    streams = FakeStreams(num_windows=5, imprint_width=IMPRINT)
    entries = _window_entries()
    decoders = [e.decoder for e in entries]
    loaded_between: list[list[bool]] = []
    # Act
    for _ in run_stream_parts(entries, streams, PARTS):
        loaded_between.append([d.loaded for d in decoders])  # type: ignore[union-attr]
    # Assert
    assert [d.loads for d in decoders] == [1, 1, 1]  # type: ignore[union-attr]
    assert all(all(flags) for flags in loaded_between[1:])
    assert not any(d.loaded for d in decoders)  # type: ignore[union-attr]


def test_a_consumer_that_stops_early_leaves_every_decoder_unloaded() -> None:
    # Arrange
    streams = FakeStreams(num_windows=4, imprint_width=IMPRINT)
    entries = _window_entries()
    parts = run_stream_parts(entries, streams, PARTS)
    # Act
    next(parts)
    parts.close()
    # Assert
    assert not any(e.decoder.loaded for e in entries)  # type: ignore[union-attr]


def test_full_shot_parts_equal_runs_of_their_items_alone() -> None:
    # Arrange
    shots = FakeShots(10)
    alone = [run_full_shot(_shot_entries(), shots, part) for part in PARTS]
    entries = _shot_entries()
    # Act
    parts = list(run_full_shot_parts(entries, shots, PARTS))
    # Assert
    for got, want in zip(parts, alone, strict=True):
        assert np.array_equal(got.index, want.index)
        assert np.array_equal(got.pred, want.pred)
        assert np.array_equal(got.accept, want.accept)
    assert [e.decoder.loads for e in entries] == [1, 1]  # type: ignore[union-attr]


def test_no_parts_yield_nothing_and_an_empty_part_an_empty_result() -> None:
    streams = FakeStreams(num_windows=3, imprint_width=IMPRINT)
    assert list(run_stream_parts(_window_entries(), streams, [])) == []
    (empty,) = run_stream_parts(_window_entries(), streams, [[]])
    assert empty.index.shape == (0,) and empty.accept.shape == (0, 3)


def test_a_cascade_that_cannot_run_is_refused_before_the_first_part() -> None:
    streams = FakeStreams(num_windows=3, imprint_width=IMPRINT)
    with pytest.raises(ValueError, match="empty"):
        run_stream_parts([], streams, PARTS)
    with pytest.raises(ValueError, match="patience"):
        run_full_shot_parts(_shot_entries(), FakeShots(3), PARTS, patience=-1.0)
