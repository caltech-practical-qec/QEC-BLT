"""Opening and reading precomputed datasets against a context (`decoder_eval.data`)."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from eval_datasets import (
    LOSSLESS,
    LOSSY,
    full_shot_context,
    window_context,
    write_shots,
    write_streams,
)
from qec_atom.data import InputData, LmdbDataset, StreamLmdbDataset
from qec_atom.data.lmdb_stream import PROLOGUE
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import FullShotContext, WindowContext

from decoder_eval import data as data_module
from decoder_eval.data import (
    Streams,
    max_open_shards,
    open_shots,
    open_streams,
    part_ranges,
    rank_indices,
    read_shots,
    shot_targets,
)
from decoder_eval.protocol import LookbackWindowInputData


@pytest.fixture(scope="module")
def lossy_ctx() -> WindowContext:
    return window_context(LOSSY)


@pytest.fixture(scope="module")
def lossless_ctx() -> WindowContext:
    return window_context(LOSSLESS)


@pytest.fixture(scope="module")
def shot_ctx() -> FullShotContext:
    return full_shot_context(LOSSY)


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def lossy_dir(lossy_ctx: WindowContext, root: Path) -> Path:
    return write_streams(lossy_ctx, root, "lossy")


@pytest.fixture(scope="module")
def lossless_dir(lossless_ctx: WindowContext, root: Path) -> Path:
    return write_streams(lossless_ctx, root, "lossless")


@pytest.fixture(scope="module")
def shots_dir(shot_ctx: FullShotContext, root: Path) -> Path:
    return write_shots(shot_ctx, root, "shots")


def _edited(src: Path, dst: Path, edit: Callable[[dict[str, object]], None]) -> Path:
    shutil.copytree(src, dst)
    meta = json.loads((dst / "meta.json").read_text())
    edit(meta)
    (dst / "meta.json").write_text(json.dumps(meta))
    return dst


# rank_indices


@pytest.mark.parametrize(("num_items", "world"), [(10, 1), (10, 3), (2, 5), (0, 2)])
def test_rank_indices_cover_every_index_once_in_contiguous_ranges(
    num_items: int, world: int
) -> None:
    ranges = [rank_indices(num_items, rank, world) for rank in range(world)]
    joined = [i for r in ranges for i in r]
    assert joined == list(range(num_items))
    assert all(r.step == 1 for r in ranges)
    assert max(len(r) for r in ranges) - min(len(r) for r in ranges) <= 1


@pytest.mark.parametrize(("rank", "world"), [(0, 0), (-1, 2), (2, 2)])
def test_rank_indices_refuse_a_rank_outside_the_world(rank: int, world: int) -> None:
    with pytest.raises(ValueError):
        rank_indices(4, rank, world)


@pytest.mark.parametrize(
    ("items", "part_items", "sizes"),
    [
        (range(3, 13), 3, [3, 3, 3, 1]),
        (range(3, 13), None, [10]),
        (range(3, 13), 10, [10]),
        (range(3, 13), 25, [10]),
        (range(5, 5), 3, [0]),
        (range(5, 5), None, [0]),
    ],
)
def test_part_ranges_cut_a_rank_in_order_and_keep_one_part_when_empty(
    items: range, part_items: int | None, sizes: list[int]
) -> None:
    parts = part_ranges(items, part_items)
    assert [len(p) for p in parts] == sizes
    assert [i for p in parts for i in p] == list(items)


@pytest.mark.parametrize("part_items", [0, -2])
def test_part_ranges_refuse_a_part_size_below_one(part_items: int) -> None:
    with pytest.raises(ValueError, match="part_items"):
        part_ranges(range(4), part_items)


# open_streams and its refusals


def test_open_streams_lays_out_the_windows_of_the_context(
    lossy_dir: Path, lossy_ctx: WindowContext
) -> None:
    # Act
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    # Assert
    s = lossy_ctx.structure
    assert len(streams) == 12
    assert streams.num_windows == len(streams.layouts) == 6
    assert [streams.kind(w) for w in (0, 1, 5)] == [
        WindowKind.PROLOGUE,
        WindowKind.BODY,
        WindowKind.EPILOGUE,
    ]
    assert streams.imprint_width == s.imprint_span * s.body.num_detectors
    assert streams.n_obs == 1


@pytest.mark.parametrize(
    ("sizes", "parts", "expected"),
    [
        ([10, 10, 10], [range(10, 20)], 1),
        ([10, 10, 10], [range(9, 21)], 3),
        ([1] * 8, [range(0, 3), range(3, 8)], 5),
        ([4, 4], [range(0, 0)], 1),
        ([4, 4], [], 1),
    ],
)
def test_max_open_shards_is_the_widest_span_of_one_part(
    sizes: list[int],
    parts: list[range],
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: a floor of 1 shows the span itself
    monkeypatch.setattr(data_module, "DEFAULT_MAX_OPEN_SHARDS", 1)
    # Act
    result = max_open_shards(sizes, parts)
    # Assert
    assert result == expected


def test_max_open_shards_keeps_qec_atom_s_default_as_its_floor() -> None:
    # Act
    result = max_open_shards([16] * 10, [range(5, 40)])
    # Assert
    assert result == data_module.DEFAULT_MAX_OPEN_SHARDS


def test_open_streams_keeps_open_every_shard_one_part_spans(
    lossy_dir: Path, lossy_ctx: WindowContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: a 1e6-round stream fills a shard alone, so a part's streams in
    # flight cycle through as many shards as streams
    opened: list[int] = []

    def counted(path: Path, max_open_shards: int) -> StreamLmdbDataset:
        opened.append(max_open_shards)
        return StreamLmdbDataset(path, max_open_shards)

    monkeypatch.setattr(data_module, "DEFAULT_MAX_OPEN_SHARDS", 1)
    monkeypatch.setattr(data_module, "StreamLmdbDataset", counted)
    sizes = json.loads((lossy_dir / "meta.json").read_text())["shard_sizes"]
    everything = range(sum(sizes))
    # Act
    open_streams(lossy_dir, lossy_ctx, 1, 1, parts=[everything]).dataset.close()
    open_streams(lossy_dir, lossy_ctx, 1, 1).dataset.close()
    # Assert
    assert len(sizes) > 1
    assert opened == [len(sizes), 1]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda m: m.__setitem__("zero_meas_lost", False), "zero_meas_lost"),
        (lambda m: m.__setitem__("convention", "flip"), "RAW"),
        (lambda m: m.__setitem__("loss_cancel_pauli", True), "loss_cancel_pauli"),
        (lambda m: m["stream"]["params"].__setitem__("memory_basis", "X"), "params"),
        (
            lambda m: m["stream"]["tiling"].__setitem__(
                "body", m["stream"]["tiling"]["body"].replace("0.05", "0.04")
            ),
            "body",
        ),
    ],
)
def test_open_streams_refuses_a_dataset_that_is_not_the_contexts(
    lossy_dir: Path,
    lossy_ctx: WindowContext,
    tmp_path: Path,
    edit: Callable[[dict[str, object]], None],
    match: str,
) -> None:
    path = _edited(lossy_dir, tmp_path / "edited", edit)
    with pytest.raises(ValueError, match=match):
        open_streams(path, lossy_ctx, 1, 1)


def test_open_streams_refuses_another_noise_model(
    lossless_dir: Path, lossy_ctx: WindowContext
) -> None:
    with pytest.raises(ValueError, match="tiling"):
        open_streams(lossless_dir, lossy_ctx, 1, 1)


def test_open_streams_refuses_a_full_shot_dataset(
    shots_dir: Path, lossy_ctx: WindowContext
) -> None:
    with pytest.raises(ValueError):
        open_streams(shots_dir, lossy_ctx, 1, 1)


def test_open_streams_refuses_a_lookback_below_one(
    lossy_dir: Path, lossy_ctx: WindowContext
) -> None:
    with pytest.raises(ValueError, match="lookback"):
        open_streams(lossy_dir, lossy_ctx, 1, 1, lookback_blocks=0)


# open_shots


def test_open_shots_reads_shots_by_index(
    shots_dir: Path, shot_ctx: FullShotContext
) -> None:
    # Act
    dataset = open_shots(shots_dir, shot_ctx)
    batch = read_shots(dataset, [3, 0, 7])
    target = shot_targets(dataset, [3, 0, 7])
    # Assert
    assert isinstance(dataset, LmdbDataset)
    expect = InputData.collate([dataset[i][0] for i in (3, 0, 7)])
    assert np.array_equal(batch.det_values, expect.det_values)
    assert np.array_equal(batch.meas_lost, expect.meas_lost)
    assert target.shape == (3, 1)
    assert np.array_equal(target[1], dataset[0][1].obs[0])


def test_open_shots_refuses_another_circuit(shots_dir: Path) -> None:
    other = full_shot_context(LOSSLESS)
    with pytest.raises(ValueError, match="circuit"):
        open_shots(shots_dir, other)


def test_open_shots_refuses_a_stream_dataset(
    lossy_dir: Path, shot_ctx: FullShotContext
) -> None:
    with pytest.raises(ValueError, match="full-shot"):
        open_shots(lossy_dir, shot_ctx)


def test_open_shots_refuses_the_flip_convention(
    shots_dir: Path, shot_ctx: FullShotContext, tmp_path: Path
) -> None:
    path = _edited(shots_dir, tmp_path / "flip", lambda m: m.update(convention="flip"))
    with pytest.raises(ValueError, match="RAW"):
        open_shots(path, shot_ctx)


def test_open_shots_refuses_a_dataset_sampled_with_loss_cancel_pauli(
    shots_dir: Path, shot_ctx: FullShotContext, tmp_path: Path
) -> None:
    # Arrange: the same circuit text, sampled under the other two-qubit-loss model
    path = _edited(
        shots_dir, tmp_path / "cancel", lambda m: m.update(loss_cancel_pauli=True)
    )
    # Act, Assert
    with pytest.raises(ValueError, match="loss_cancel_pauli"):
        open_shots(path, shot_ctx)


# Streams.read


def _blocks(streams: Streams, window: int) -> range:
    layout = streams.layouts[window]
    stop = (
        layout.body_units
        if layout.kind is WindowKind.PROLOGUE
        else layout.body_start + layout.body_units
    )
    if layout.kind is WindowKind.EPILOGUE:
        stop = streams.dataset.num_body_units + 1
    start = PROLOGUE if layout.kind is WindowKind.PROLOGUE else layout.body_start
    return range(start, stop)


@pytest.mark.parametrize("lookback", [1, 2])
@pytest.mark.parametrize("window", range(6))
def test_read_returns_the_window_and_exactly_the_preceding_blocks_flags(
    lossy_dir: Path, lossy_ctx: WindowContext, lookback: int, window: int
) -> None:
    # Arrange
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1, lookback_blocks=lookback)
    ids = [5, 6, 7]
    direct = streams.dataset.read_window(range(5, 8), streams.layouts[window]).inputs
    # Act
    got = streams.read(ids, window)
    # Assert
    assert got.kind is streams.kind(window) and got.imprint is None
    assert np.array_equal(got.det_values, direct.det_values)
    assert np.array_equal(got.meas_lost, direct.meas_lost)
    assert np.array_equal(got.det_dirty, direct.det_dirty)
    if streams.kind(window) is WindowKind.PROLOGUE:
        assert got.meas_lost_before is None
        return
    first = _blocks(streams, window).start
    before = range(max(first - lookback, PROLOGUE), first)
    expect = streams.dataset.read_blocks(range(5, 8), before).meas_lost
    assert np.array_equal(got.meas_lost_before, expect)


def test_scattered_ids_equal_row_wise_reads(
    lossy_dir: Path, lossy_ctx: WindowContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    ids = [9, 1, 2, 3, 0, 11]
    calls: list[range] = []
    read_blocks = streams.dataset.read_blocks

    def counted(shots: range, blocks: range) -> InputData:
        calls.append(shots)
        return read_blocks(shots, blocks)

    monkeypatch.setattr(streams.dataset, "read_blocks", counted)
    # Act
    got = streams.read(ids, 2)
    alone = [streams.read([i], 2) for i in ids]
    # Assert: one read per run of consecutive ids
    assert calls[:4] == [range(9, 10), range(1, 4), range(0, 1), range(11, 12)]
    for field in ("det_values", "meas_lost", "det_dirty", "meas_lost_before"):
        expect = np.concatenate([getattr(a, field) for a in alone])
        assert np.array_equal(getattr(got, field), expect), field


def test_read_on_a_lossless_dataset_has_no_loss_fields(
    lossless_dir: Path, lossless_ctx: WindowContext
) -> None:
    streams = open_streams(lossless_dir, lossless_ctx, 1, 1)
    got = streams.read([0, 4], 3)
    assert got.meas_lost is None and got.det_dirty is None
    assert got.meas_lost_before is None
    assert got.det_values.shape == (2, streams.layouts[3].num_detectors)


def test_read_refuses_no_ids(lossy_dir: Path, lossy_ctx: WindowContext) -> None:
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    with pytest.raises(ValueError):
        streams.read([], 1)


# Streams.read_rows, rows of several windows of one kind


def test_read_rows_keeps_the_order_of_the_rows_across_windows(
    lossy_dir: Path, lossy_ctx: WindowContext
) -> None:
    # Arrange
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    ids, windows = [4, 2, 4, 7], [2, 3, 3, 2]
    # Act
    got = streams.read_rows(ids, windows)
    # Assert: every array field, the loss flags included, is the row's own
    fields = ("det_values", "meas_lost", "det_dirty", "meas_lost_before")
    for r, (i, w) in enumerate(zip(ids, windows, strict=True)):
        alone = streams.read([i], w)
        for field in fields:
            assert np.array_equal(getattr(got, field)[r], getattr(alone, field)[0]), (
                field,
                r,
            )


def test_read_rows_refuses_windows_of_several_kinds(
    lossy_dir: Path, lossy_ctx: WindowContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: a BODY and the EPILOGUE window differ in width; a second reader
    # hands out the BODY window's arrays tagged EPILOGUE, of equal width
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    last = len(streams.layouts) - 1
    read = Streams.read

    def same_width(
        self: Streams, ids: Sequence[int], window: int
    ) -> LookbackWindowInputData:
        if window != last:
            return read(self, ids, window)
        return dataclasses.replace(read(self, ids, 1), kind=WindowKind.EPILOGUE)

    # Act, Assert: numpy refuses the first, collate the second
    with pytest.raises(ValueError):
        streams.read_rows([0, 1], [1, last])
    monkeypatch.setattr(Streams, "read", same_width)
    with pytest.raises(ValueError, match="mixed values"):
        streams.read_rows([0, 1], [1, last])


def test_read_rows_pads_lookback_that_reaches_the_stream_start(
    lossy_dir: Path, lossy_ctx: WindowContext
) -> None:
    # Arrange: with two blocks of lookback, window 1 (body unit 0) reads the prologue
    # only and window 3 (body unit 2) reads body units 0 and 1
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1, lookback_blocks=2)
    # Act
    got = streams.read_rows([0, 0], [1, 3])
    # Assert
    start = streams.read([0], 1).meas_lost_before[0]
    later = streams.read([0], 3).meas_lost_before[0]
    width = len(later)
    assert got.meas_lost_before.shape == (2, width)
    assert np.array_equal(got.meas_lost_before[1], later)
    assert np.array_equal(got.meas_lost_before[0, width - len(start) :], start)
    assert not got.meas_lost_before[0, : width - len(start)].any()


def test_targets_are_the_observables_of_the_ids(
    lossy_dir: Path, lossy_ctx: WindowContext
) -> None:
    streams = open_streams(lossy_dir, lossy_ctx, 1, 1)
    got = streams.targets([3, 4, 0])
    with StreamLmdbDataset(lossy_dir) as dataset:
        expect = np.concatenate([dataset[i][1].obs for i in (3, 4, 0)])
    assert np.array_equal(got, expect)
