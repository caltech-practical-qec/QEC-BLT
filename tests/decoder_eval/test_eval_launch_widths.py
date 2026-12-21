"""Launches at an entry's narrower widths (`decoder_eval.cascade.Entry.widths`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eval_fakes import (
    FakeFullShotDecoder,
    FakeShots,
    FakeStreams,
    FakeWindowDecoder,
    sequential,
)
from qec_atom.data.window_data import WindowKind

from decoder_eval.cascade import Entry, check_cascade, run_full_shot, run_streams
from decoder_eval.results import reduce, write_shard

ALL = frozenset(WindowKind)
IMPRINT = 5


def _one_entry(widths: tuple[int, ...], batch: int = 64) -> Entry:
    return Entry("only", FakeWindowDecoder(1, 0.5, IMPRINT), batch, ALL, widths)


@pytest.mark.parametrize(
    ("streams", "expected"),
    [(5, {8}), (8, {8}), (9, {16}), (17, {64}), (64, {64}), (70, {64, 8})],
)
def test_a_launch_pads_to_the_smallest_allowed_width_that_holds_its_rows(
    streams: int, expected: set[int]
) -> None:
    # Arrange: one entry, so every window's rows launch together
    entry = _one_entry((8, 16, 64))
    # Act
    result = run_streams([entry], FakeStreams(num_windows=4), range(streams))
    # Assert
    assert set(entry.decoder.widths) == expected  # type: ignore[attr-defined]
    assert set(result.launches["width"]) == expected
    assert (result.launches["rows"] <= result.launches["width"]).all()


def test_the_recorded_width_is_the_width_the_decoder_was_called_at() -> None:
    entry = _one_entry((4, 16, 64))
    result = run_streams([entry], FakeStreams(num_windows=5), range(37))
    assert list(result.launches["width"]) == entry.decoder.widths  # type: ignore[attr-defined]


def test_without_widths_every_launch_pads_to_the_batch_size() -> None:
    entry = _one_entry(())
    result = run_streams([entry], FakeStreams(num_windows=3), range(5))
    assert set(entry.decoder.widths) == {64}  # type: ignore[attr-defined]
    assert set(result.launches["width"]) == {64}


def _random_cascade(rng: np.random.Generator) -> list[Entry]:
    """Five entries of random batch sizes and random allowed widths."""
    entries = []
    for k in range(5):
        batch = int(rng.integers(1, 40))
        size = min(3, batch - 1)
        narrower = rng.choice(np.arange(1, batch), size=size, replace=False)
        widths = (*sorted(int(w) for w in narrower), batch)
        kinds = ALL if k in (0, 4) else frozenset({WindowKind.BODY})
        rate = float(rng.uniform(0.2, 0.8))
        decoder = FakeWindowDecoder(k + 1, rate, IMPRINT, kinds)
        entries.append(Entry(f"e{k}", decoder, batch, kinds, widths))
    return entries


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("patience", [None, 0.5, 4.0])
def test_a_cascade_of_several_widths_equals_the_sequential_loop(
    seed: int, patience: float | None
) -> None:
    # Arrange
    entries = _random_cascade(np.random.default_rng(seed))
    streams = FakeStreams(num_windows=7, imprint_width=IMPRINT)
    ids = list(range(41))
    lists = {
        kind: [(i, e.decoder) for i, e in enumerate(entries) if kind in e.kinds]
        for kind in WindowKind
    }
    pred, accept, _ = sequential(lists, streams, ids)  # type: ignore[arg-type]
    # Act
    result = run_streams(entries, streams, ids, patience=patience)
    # Assert
    assert np.array_equal(result.pred, pred)
    assert np.array_equal(result.accept, accept)
    for entry in entries:
        assert set(entry.decoder.widths) <= set(entry.widths)  # type: ignore[attr-defined]
    assert len(set(result.launches["width"])) > len(entries)


def test_a_full_shot_run_launches_at_the_allowed_widths() -> None:
    # Arrange
    first = FakeFullShotDecoder(1, 0.9)
    entries = [
        Entry("s0", first, 16, ALL, (2, 4, 16)),
        Entry("s1", FakeFullShotDecoder(2, 0.5), 8),
    ]
    # Act
    result = run_full_shot(entries, FakeShots(20), range(20))  # type: ignore[arg-type]
    # Assert
    assert set(first.widths) == {16, 4}
    assert set(result.launches["width"][result.launches["entry"] == 0]) == {16, 4}


@pytest.mark.parametrize(
    ("widths", "match"),
    [
        ((8, 16), "end at the batch size"),
        ((8, 64, 32), "ascending"),
        ((8, 8, 64), "ascending"),
        ((0, 64), "at least 1"),
        ((-4, 64), "at least 1"),
        ((64, 128), "end at the batch size"),
    ],
)
def test_check_cascade_refuses_bad_widths(widths: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_cascade([_one_entry(widths)], ALL)


@pytest.mark.parametrize("widths", [(), (64,), (1, 64), (1, 2, 3, 64)])
def test_check_cascade_accepts_good_widths(widths: tuple[int, ...]) -> None:
    check_cascade([_one_entry(widths)], ALL)


def test_padding_share_counts_the_width_actually_launched(tmp_path: Path) -> None:
    # Arrange
    streams = FakeStreams(num_windows=4)
    ids = range(10)
    narrow = run_streams([_one_entry((16, 64))], streams, ids)
    wide = run_streams([_one_entry(())], streams, ids)
    write_shard(tmp_path / "narrow", 0, 1, narrow)
    write_shard(tmp_path / "wide", 0, 1, wide)
    # Act
    got = reduce(tmp_path / "narrow", num_items=10, num_rounds=4)
    base = reduce(tmp_path / "wide", num_items=10, num_rounds=4)
    # Assert
    assert got is not None and base is not None
    assert got["padding_share"] == pytest.approx(1 - 40 / (4 * 16))
    assert base["padding_share"] == pytest.approx(1 - 40 / (4 * 64))
