"""
Precomputed LMDB datasets opened against a context, and read by index.

`open_shots` and `open_streams` refuse a dataset that was not written for the context
(circuit or tiling and parameters, `zero_meas_lost`, the RAW convention,
`loss_cancel_pauli` false or absent). `Streams` reads one window of scattered stream
ids with the loss flags of the measurements before the window
(`LookbackWindowInputData.meas_lost_before`). `rank_indices` and `part_ranges` split
a dataset's items over ranks and parts. Nothing here samples.
"""

from __future__ import annotations

import bisect
import dataclasses
import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from qec_atom.data import (
    DEFAULT_MAX_OPEN_SHARDS,
    InputData,
    LmdbDataset,
    StreamLmdbDataset,
)
from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.lmdb_stream import PROLOGUE
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import FullShotContext
from qec_atom.experiment.window_context import WindowContext
from qec_atom.simulation.stream_sampler.layout import WindowLayout, build_layouts

from decoder_eval.protocol import Bits, LookbackWindowInputData

__all__ = [
    "Streams",
    "max_open_shards",
    "open_shots",
    "open_streams",
    "part_ranges",
    "rank_indices",
    "read_shots",
    "shot_targets",
]

Ids = Sequence[int] | npt.NDArray[np.integer]


def rank_indices(num_items: int, rank: int, world: int) -> range:
    """
    The contiguous share of `rank` of `num_items` indices split over `world` ranks.

    Args:
        num_items: Items of the dataset.
        rank: This rank, in `[0, world)`.
        world: The number of ranks.

    Returns:
        A range of step 1; over the ranks the ranges cover every index once, the
        leading ranks one item longer when `world` does not divide `num_items`.

    Raises:
        ValueError: When `world < 1` or `rank` is outside `[0, world)`.

    """
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"rank {rank} is not in a world of {world}")
    base, extra = divmod(num_items, world)
    start = rank * base + min(rank, extra)
    return range(start, start + base + (1 if rank < extra else 0))


def part_ranges(items: range, part_items: int | None) -> list[range]:
    """
    Cut a rank's items, in order, into parts of `part_items` items, the last part
    shorter.

    Args:
        items: The rank's items (`rank_indices`).
        part_items: Items per part, or None for one part.

    Returns:
        The parts; at least one, so a rank without items has one empty part.

    Raises:
        ValueError: When `part_items` is below 1.

    """
    if part_items is None:
        return [items]
    if part_items < 1:
        raise ValueError(f"part_items {part_items} is below 1")
    return [items[k : k + part_items] for k in range(0, len(items), part_items)] or [
        items
    ]


def _check_record(meta: dict[str, object], path: Path) -> None:
    """
    Refuse a dataset that did not zero lost measurements, is not RAW, or was
    sampled with `loss_cancel_pauli`.

    With `loss_cancel_pauli` the circuit text is the same but the shots follow
    another error model than the decoders', which keep a two-qubit gate's Pauli
    channel on the surviving atom of a half-lost pair. A record without the key
    is accepted.
    """
    if meta.get("zero_meas_lost") is not True:
        raise ValueError(f"{path} was written without zero_meas_lost")
    if meta.get("convention") != RecordConvention.RAW.value:
        raise ValueError(
            f"{path} holds the {meta.get('convention')!r} convention, not RAW"
        )
    if meta.get("loss_cancel_pauli", False) is not False:
        raise ValueError(
            f"{path} was sampled with loss_cancel_pauli="
            f"{meta.get('loss_cancel_pauli')!r}: a two-qubit gate's Pauli channel "
            "on a half-lost pair was cancelled, which the decoders' error model "
            "keeps on the surviving atom"
        )


def _same_circuit(text: str, circuit: object) -> bool:
    """
    Compare circuit text with a circuit as circuits, ignoring the text's formatting.

    The text is parsed by the circuit's own type (stim's), which this package does
    not import. Both sides are compared as printed, because the saved text holds
    the arguments at print precision.
    """
    return str(type(circuit)(text)) == str(circuit)  # type: ignore[call-arg]


def open_shots(path: str | Path, context: FullShotContext) -> LmdbDataset:
    """
    Open a full-shot dataset written for `context`.

    Args:
        path: The dataset directory.
        context: The experiment the dataset must hold.

    Returns:
        The dataset; `dataset[i]` reads one shot.

    Raises:
        ValueError: When the dataset is not a full-shot dataset of the context's
            circuit, or its record is refused (`_check_record`).

    """
    dataset = LmdbDataset(path)
    try:
        meta, where = dataset.meta, Path(path)
        if "circuit" not in meta:
            raise ValueError(f"{where} is not a full-shot dataset (no circuit)")
        if not _same_circuit(str(meta["circuit"]), context.circuit):
            raise ValueError(f"{where} holds another circuit than the context's")
        _check_record(meta, where)
    except ValueError:
        dataset.close()
        raise
    return dataset


def read_shots(dataset: LmdbDataset, ids: Ids) -> InputData:
    """Read full shots by index, `dataset[i]` per index, in the order of `ids`."""
    return InputData.collate([dataset[int(i)][0] for i in ids])


def shot_targets(dataset: LmdbDataset, ids: Ids) -> Bits:
    """The observables of full shots, bool `[len(ids), n_obs]`."""
    return np.concatenate([np.asarray(dataset[int(i)][1].obs) for i in ids])


def _check_stream(meta: dict[str, object], context: WindowContext, path: Path) -> None:
    """Refuse a stream dataset whose tiling or parameters are not the context's."""
    stream = meta["stream"]
    assert isinstance(stream, dict)
    if stream["params"] != dataclasses.asdict(context.params):
        raise ValueError(
            f"{path} holds params {stream['params']}, the context "
            f"{dataclasses.asdict(context.params)}"
        )
    tiling = context.structure.tiling
    for name in ("prologue", "body", "epilogue"):
        block = getattr(tiling, name)
        if not _same_circuit(stream["tiling"][name], block.circuit):
            raise ValueError(f"{path} holds another {name} tiling than the context's")
    _check_record(meta, path)


def max_open_shards(shard_sizes: Sequence[int], parts: Sequence[range]) -> int:
    """
    The open-shard cap that keeps every dataset shard of one part open.

    A part's launches cycle through all its streams, so a least-recently-used cap
    below the part's span misses on every read.

    Args:
        shard_sizes: Items per dataset shard, in order (`meta.json`'s `shard_sizes`).
        parts: Contiguous ranges of item indices (`part_ranges`).

    Returns:
        The largest number of dataset shards one part spans, or
        `DEFAULT_MAX_OPEN_SHARDS` when larger.

    """
    offsets = list(itertools.accumulate(shard_sizes, initial=0))[:-1]

    def spanned(part: range) -> int:
        if not part:
            return 0
        last = bisect.bisect_right(offsets, part[-1])
        return last - bisect.bisect_right(offsets, part[0]) + 1

    return max([DEFAULT_MAX_OPEN_SHARDS, *(spanned(part) for part in parts)])


def open_streams(
    path: str | Path,
    context: WindowContext,
    commit_units: int,
    buffer_units: int,
    lookback_blocks: int = 1,
    parts: Sequence[range] = (),
) -> Streams:
    """
    Open a stream dataset written for `context`, laid out in windows.

    Every dataset shard one of `parts` spans stays open (`max_open_shards`), since a
    long stream can fill a dataset shard alone.

    Args:
        path: The dataset directory.
        context: The experiment the dataset must hold.
        commit_units: Body units each window commits.
        buffer_units: Body units of each window's buffer.
        lookback_blocks: Blocks before a window whose loss flags a read returns.
        parts: The item ranges that will be decoded, each in flight together;
            empty keeps QEC-Atom's default cap.

    Raises:
        ValueError: When `lookback_blocks < 1`, or the dataset is not a stream
            dataset of the context's tiling and parameters, or its record is
            refused (`_check_record`).

    """
    if lookback_blocks < 1:
        raise ValueError(f"lookback_blocks must be at least 1, got {lookback_blocks}")
    meta = json.loads((Path(path) / "meta.json").read_text())
    dataset = StreamLmdbDataset(path, max_open_shards(meta["shard_sizes"], parts))
    try:
        _check_stream(dataset.meta, context, Path(path))
    except ValueError:
        dataset.close()
        raise
    structure = context.structure
    layouts = build_layouts(
        structure,
        structure.body_units_for(context.params.num_rounds),
        commit_units,
        buffer_units,
        structure.tiling,
    )
    return Streams(
        dataset=dataset,
        layouts=layouts,
        imprint_width=structure.imprint_span * structure.body.num_detectors,
        lookback_blocks=lookback_blocks,
    )


def _runs(ids: Ids) -> list[range]:
    """Split ids into runs of consecutive ids, in order."""
    array = np.asarray(ids, dtype=np.int64)
    if array.size == 0:
        raise ValueError("no stream ids to read")
    cuts = np.flatnonzero(np.diff(array) != 1) + 1
    return [range(int(run[0]), int(run[-1]) + 1) for run in np.split(array, cuts)]


def _take(
    data: LookbackWindowInputData, rows: npt.NDArray[np.intp]
) -> LookbackWindowInputData:
    """Rows of a batch, in the order of `rows`."""
    info = [data.info[int(r)] for r in rows]
    return dataclasses.replace(
        data,
        info=info,
        meas_lost=None if data.meas_lost is None else data.meas_lost[rows],
        det_values=None if data.det_values is None else data.det_values[rows],
        det_dirty=None if data.det_dirty is None else data.det_dirty[rows],
        meas_lost_before=(
            None if data.meas_lost_before is None else data.meas_lost_before[rows]
        ),
    )


def _fit(before: Bits, width: int) -> Bits:
    """The last `width` columns of `before`, left-padded with False when narrower."""
    have = before.shape[1]
    if have >= width:
        return before[:, have - width :]
    pad = np.zeros((before.shape[0], width - have), dtype=bool)
    return np.concatenate([pad, before], axis=1)


@dataclasses.dataclass(frozen=True)
class Streams:
    """
    A stream dataset laid out in the windows of one context.

    Attributes:
        dataset: The open dataset. The cascade reads it from one thread at a time:
            a part's targets on the calling thread, then its windows on the reader
            thread (inline at `prefetch=0`).
        layouts: Every window of a stream, in stream order.
        imprint_width: Columns of a window's imprint.
        lookback_blocks: Blocks before a window whose loss flags `read` returns.

    """

    dataset: StreamLmdbDataset
    layouts: tuple[WindowLayout, ...]
    imprint_width: int
    lookback_blocks: int = 1

    def __len__(self) -> int:
        """The number of streams."""
        return len(self.dataset)

    @property
    def num_windows(self) -> int:
        """Windows per stream."""
        return len(self.layouts)

    @property
    def n_obs(self) -> int:
        """Observables per stream."""
        return int(self.dataset.meta["num_obs"])

    def kind(self, window: int) -> WindowKind:
        """The kind of window `window`."""
        return self.layouts[window].kind

    def _first_block(self, window: int) -> int:
        layout = self.layouts[window]
        return PROLOGUE if layout.kind is WindowKind.PROLOGUE else layout.body_start

    def _lookback_start(self, window: int) -> int:
        """The first block a read of `window` covers, lookback included."""
        first = self._first_block(window)
        if first == PROLOGUE or not self.dataset.meta["is_lossy"]:
            return first
        return max(first - self.lookback_blocks, PROLOGUE)

    def _blocks(self, window: int) -> range:
        layout = self.layouts[window]
        if layout.kind is WindowKind.EPILOGUE:
            stop = self.dataset.num_body_units + 1
        else:
            stop = layout.body_start + layout.body_units
        return range(self._lookback_start(window), stop)

    def read(self, ids: Ids, window: int) -> LookbackWindowInputData:
        """
        Read one window of scattered streams, one dataset read per run of
        consecutive ids.

        Args:
            ids: Stream ids, any order, not empty.
            window: The window index.

        Returns:
            The window, rows in the order of `ids`: `det_values`, and on a lossy
            dataset `meas_lost`, `det_dirty` and `meas_lost_before` (the flags of
            every measurement of the `lookback_blocks` blocks before the window, or
            of the blocks from the stream start when fewer precede it; None on a
            PROLOGUE). `imprint` is None.

        Raises:
            ValueError: When `ids` is empty.

        """
        layout = self.layouts[window]
        blocks = self._blocks(window)
        parts = [self.dataset.read_blocks(run, blocks) for run in _runs(ids)]
        data = InputData.collate(parts)
        det = data.det_values.shape[1] - layout.num_detectors
        meas_lost = det_dirty = before = None
        if data.meas_lost is not None and data.det_dirty is not None:
            assert layout.num_measurements is not None
            meas = data.meas_lost.shape[1] - layout.num_measurements
            meas_lost = data.meas_lost[:, meas:]
            det_dirty = data.det_dirty[:, det:]
            if layout.kind is not WindowKind.PROLOGUE:
                before = data.meas_lost[:, :meas]
        return LookbackWindowInputData(
            meas_lost=meas_lost,
            det_values=data.det_values[:, det:],
            det_dirty=det_dirty,
            info=data.info,
            convention=data.convention,
            kind=layout.kind,
            imprint=None,
            meas_lost_before=before,
        )

    def read_rows(self, ids: Ids, windows: Ids) -> LookbackWindowInputData:
        """
        Read one window per stream, windows of one kind, rows in the order of `ids`.

        Rows of windows whose lookback reaches the stream start may hold fewer
        lookback columns than the others; they are left-padded with False (no
        measurement precedes the stream). When every row reaches the stream start,
        the widest sets the width; otherwise the rows that do not reach it set the
        width, and wider rows keep their last columns.

        Args:
            ids: Stream ids, not empty (not checked).
            windows: The window of each id, all of one kind (not checked; mixed
                kinds fail in the collation with a ValueError).

        Returns:
            The batch, as `read` returns it.

        """
        window_of = np.asarray(windows, dtype=np.int64)
        id_of = np.asarray(ids, dtype=np.int64)
        distinct = list(dict.fromkeys(int(w) for w in window_of))
        if len(distinct) == 1:
            return self.read(id_of, distinct[0])
        groups = [self.read(id_of[window_of == w], w) for w in distinct]
        groups = self._align_lookback(groups, distinct)
        joined = LookbackWindowInputData.collate(groups)
        order = np.concatenate([np.flatnonzero(window_of == w) for w in distinct])
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        return _take(joined, inverse)

    def _align_lookback(
        self, groups: list[LookbackWindowInputData], windows: list[int]
    ) -> list[LookbackWindowInputData]:
        """Bring every group's `meas_lost_before` to one width (`read_rows`)."""
        befores = [g.meas_lost_before for g in groups if g.meas_lost_before is not None]
        if len(befores) != len(groups):
            return groups
        widths = [np.shape(b)[1] for b in befores]
        inner = [
            width
            for width, w in zip(widths, windows, strict=True)
            if self._lookback_start(w) != PROLOGUE
        ]
        width = min(inner) if inner else max(widths)
        return [
            dataclasses.replace(g, meas_lost_before=_fit(np.asarray(b), width))
            for g, b in zip(groups, befores, strict=True)
        ]

    def targets(self, ids: Ids) -> Bits:
        """The observables of streams, bool `[len(ids), n_obs]`, in `ids` order."""
        parts = [np.asarray(self.dataset.read_obs(run).obs) for run in _runs(ids)]
        return np.concatenate(parts)
