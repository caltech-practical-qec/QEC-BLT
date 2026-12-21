"""
The cascade: decoders (the stages of the BLT stack) tried in order on every window,
with one buffer of stream ids per (entry, window kind) and a one-thread reader.

A window starts at the first entry of its kind's list. An accepted row commits; a
rejected row moves to the next entry of its kind, or commits flagged (-1 in
`accept`) at the last one. A full shot is a stream of one window with no imprint.

Launch rule, evaluated whenever the read-ahead queue has room. A round is one
committed window per stream of the run; a buffer is due when its longest-waiting id
entered it more than `patience` rounds ago.

1. Launch a full (at least its entry's `batch_size` ids) or due buffer: the one at the
   latest position in its kind's entry list; at equal position the kind earliest in
   the stream (prologue, body, epilogue) first. Without the due clause, ids at a late
   entry whose buffer rarely fills would wait until the end of the run.
2. Otherwise launch the non-empty buffer with the largest fill (held ids over its
   entry's `batch_size`); ties go to the earliest position, then to the buffers' order.
   Launching the earliest buffer instead would call the first entry on mostly padding
   while most streams wait at a later one.
3. A launch takes up to `batch_size` ids, lowest window first (so stragglers catch up)
   and in arrival order within a window, and pads them with zero rows to the smallest
   of the entry's `widths` that holds them; the padding rows are dropped from the
   output. Full, due and fill use `batch_size` alone.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from qec_atom.data import InputData, TargetData
from qec_atom.data.window_data import WindowInputData, WindowKind

from decoder_eval.checkpoint import Checkpointer, RunState
from decoder_eval.data import read_shots, shot_targets
from decoder_eval.pool import DeviceBudget, Pool
from decoder_eval.protocol import (
    Bits,
    FullShotDecoder,
    LookbackWindowInputData,
    WindowDecoder,
)
from decoder_eval.results import LAUNCH_DTYPE, RankResult

__all__ = [
    "ALL_KINDS",
    "FULL_SHOT",
    "DeviceBudget",
    "Entry",
    "ShotSource",
    "StreamSource",
    "check_cascade",
    "run_full_shot",
    "run_full_shot_parts",
    "run_stream_parts",
    "run_streams",
]

log = logging.getLogger(__name__)

ALL_KINDS = frozenset(WindowKind)
#: The kind of a full shot in `RankResult.launches`.
FULL_SHOT = "full_shot"
#: `accept` is int8 with -1 for none.
MAX_ENTRIES = 127
#: Rounds an id waits in a buffer before the buffer launches as if full.
DEFAULT_PATIENCE = 4.0

Outputs = tuple[Bits, Bits, Bits, float]


@dataclasses.dataclass(frozen=True)
class Entry:
    """
    One decoder of a cascade.

    Attributes:
        name: Unique within the cascade.
        decoder: A `FullShotDecoder` or a `WindowDecoder`.
        batch_size: The most rows the entry is called with, and its widest width.
        kinds: The window kinds the entry decodes; ignored for full shots.
        widths: The widths the entry may be called at, ascending, each at least 1,
            the last `batch_size`; empty means `(batch_size,)`. The decoder must
            return the same bits for a row at each of them.

    """

    name: str
    decoder: FullShotDecoder[object] | WindowDecoder[object]
    batch_size: int
    kinds: frozenset[WindowKind] = ALL_KINDS
    widths: tuple[int, ...] = ()

    def launch_width(self, rows: int) -> int:
        """The smallest allowed width that holds `rows` rows."""
        return next(w for w in self.widths or (self.batch_size,) if w >= rows)


class StreamSource(Protocol):
    """What the cascade reads of streams; `data.Streams` is one."""

    @property
    def num_windows(self) -> int:
        """Windows per stream."""
        ...

    @property
    def imprint_width(self) -> int:
        """Columns of a window's imprint."""
        ...

    @property
    def n_obs(self) -> int:
        """Observables per stream."""
        ...

    def kind(self, window: int) -> WindowKind:
        """The kind of window `window`."""
        ...

    def read_rows(
        self, ids: npt.NDArray[np.int64], windows: npt.NDArray[np.int64]
    ) -> LookbackWindowInputData:
        """One window per stream id, windows of one kind, rows in order."""
        ...

    def targets(self, ids: npt.NDArray[np.int64]) -> Bits:
        """The observables of streams, bool `[len(ids), n_obs]`."""
        ...


class ShotSource(Protocol):
    """What the cascade reads of full shots; a QEC-Atom `LmdbDataset` is one."""

    def __getitem__(self, index: int) -> tuple[InputData, TargetData]:
        """One shot as a one-shot pair."""
        ...


def check_cascade(entries: Sequence[Entry], kinds: frozenset[WindowKind]) -> None:
    """
    Refuse a cascade that cannot run.

    Args:
        entries: The cascade, in order.
        kinds: The window kinds of the run; empty for full shots.

    Raises:
        ValueError: On an empty or oversized cascade, an invalid batch size or
            widths, duplicate names, or a kind of `kinds` that no entry decodes.

    """
    if not entries:
        raise ValueError("the cascade is empty")
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"a cascade holds at most {MAX_ENTRIES} entries")
    for entry in entries:
        if entry.batch_size < 1:
            raise ValueError(f"entry {entry.name}: batch size {entry.batch_size} < 1")
        _check_widths(entry)
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate entry names in {names}")
    missing = sorted(k for k in kinds if not any(k in e.kinds for e in entries))
    if missing:
        raise ValueError(f"no entry decodes {', '.join(missing)} windows")


def _check_widths(entry: Entry) -> None:
    widths = entry.widths
    if not widths:
        return
    if widths[0] < 1:
        raise ValueError(f"entry {entry.name}: widths {widths} are not at least 1")
    if any(a >= b for a, b in zip(widths, widths[1:])):
        raise ValueError(f"entry {entry.name}: widths {widths} are not ascending")
    if widths[-1] != entry.batch_size:
        raise ValueError(
            f"entry {entry.name}: widths {widths} do not end at the batch size "
            f"{entry.batch_size}"
        )


@dataclasses.dataclass(frozen=True)
class _Plan:
    """What differs between a stream run and a full-shot run."""

    kinds: tuple[str, ...]
    lists: dict[str, tuple[int, ...]]
    imprint_width: int
    read: Callable[[npt.NDArray[np.int64], npt.NDArray[np.int64]], InputData]
    decode: Callable[[Entry, InputData], Outputs]


@dataclasses.dataclass(frozen=True)
class _Options:
    """How a run is scheduled; see `run_streams`."""

    prefetch: int
    budget: DeviceBudget | None
    progress: Callable[[int], object] | None
    patience: float | None
    checkpoint: Checkpointer | None


def _options(
    prefetch: int,
    budget: DeviceBudget | None,
    progress: Callable[[int], object] | None,
    patience: float | None,
    checkpoint: Checkpointer | None,
) -> _Options:
    if patience is not None and not patience >= 0:
        raise ValueError(f"patience {patience} is negative")
    return _Options(prefetch, budget, progress, patience, checkpoint)


@dataclasses.dataclass(frozen=True)
class _Launch:
    """One decided launch: rows of the state, at one entry and kind."""

    entry: int
    kind: str
    stage: int
    rows: npt.NDArray[np.intp]
    windows: npt.NDArray[np.int64]
    imprint: Bits | None


def _decode_window(entry: Entry, inputs: InputData) -> Outputs:
    # run_streams pairs this with window decoders and `Streams.read_rows` windows
    decoder = cast("WindowDecoder[object]", entry.decoder)
    obs, nxt, acc, secs = decoder.predict(cast("WindowInputData", inputs))
    return obs, nxt, acc, secs


def _decode_shot(entry: Entry, inputs: InputData) -> Outputs:
    # run_full_shot pairs this with full-shot decoders
    decoder = cast("FullShotDecoder[object]", entry.decoder)
    obs, acc, secs = decoder.predict(inputs)
    return obs, np.zeros((len(obs), 0), dtype=bool), acc, secs


def _pad(inputs: InputData, width: int) -> InputData:
    """Pad every array field to `width` rows with zero rows."""
    extra = width - len(inputs)
    if extra == 0:
        return inputs
    grown: dict[str, object] = {"info": [*inputs.info, *({} for _ in range(extra))]}
    for field in dataclasses.fields(inputs):
        value = getattr(inputs, field.name)
        if isinstance(value, np.ndarray):
            pad = np.zeros((extra, *value.shape[1:]), dtype=value.dtype)
            grown[field.name] = np.concatenate([value, pad])
    return dataclasses.replace(inputs, **grown)  # type: ignore[arg-type]


class _Run:
    """The state of one rank's run: one row per stream, all on the host."""

    def __init__(
        self,
        entries: Sequence[Entry],
        plan: _Plan,
        ids: npt.NDArray[np.int64],
        n_obs: int,
        patience: float | None,
    ) -> None:
        n = len(ids)
        self.entries, self.plan, self.ids = tuple(entries), plan, ids
        self.max_wait = None if patience is None else patience * n
        self.commits = 0
        self.stamp: npt.NDArray[np.int64] = np.zeros(n, dtype=np.int64)
        self.kind_order = {kind: k for k, kind in enumerate(plan.lists)}
        self.window: npt.NDArray[np.int64] = np.zeros(n, dtype=np.int64)
        self.imprint: npt.NDArray[np.bool_] = np.zeros(
            (n, plan.imprint_width), dtype=bool
        )
        self.obs: npt.NDArray[np.bool_] = np.zeros((n, n_obs), dtype=bool)
        self.accept: npt.NDArray[np.int8] = np.full(
            (n, len(plan.kinds)), -1, dtype=np.int8
        )
        self.buffers = {
            (kind, stage): deque[int]()
            for kind, positions in plan.lists.items()
            for stage in range(len(positions))
        }
        self.enter((plan.kinds[0], 0), range(n))
        self.finished = 0
        self.launches: list[tuple[object, ...]] = []

    def snapshot(self, pending: Iterable[_Launch], wall_seconds: float) -> RunState:
        """
        The state between two launches, with the rows of the launches `pending`
        (read ahead, not decoded) back in their buffers.
        """
        held = {key: list(buffer) for key, buffer in self.buffers.items()}
        for launch in pending:
            held[(launch.kind, launch.stage)] += launch.rows.tolist()
        # a buffer is in stamp order (`_ready`)
        queues = [sorted(rows, key=self.stamp.__getitem__) for rows in held.values()]
        return RunState(
            index=self.ids,
            entries=tuple(e.name for e in self.entries),
            window=self.window.copy(),
            imprint=self.imprint.copy(),
            obs=self.obs.copy(),
            accept=self.accept.copy(),
            stamp=self.stamp.copy(),
            queued=np.array([r for rows in queues for r in rows], dtype=np.int64),
            queue_sizes=np.array([len(rows) for rows in queues], dtype=np.int64),
            launches=np.array(self.launches, dtype=LAUNCH_DTYPE),
            wall_seconds=wall_seconds,
        )

    def restore(self, state: RunState) -> None:
        """Continue from `state`, a `snapshot` of a run of these items and entries."""
        self.window, self.imprint, self.obs = state.window, state.imprint, state.obs
        self.accept, self.stamp = state.accept, state.stamp
        self.commits = int(state.window.sum())
        self.finished = int((state.window == len(self.plan.kinds)).sum())
        self.launches = state.launches.tolist()
        queues = np.split(state.queued, np.cumsum(state.queue_sizes)[:-1])
        for buffer, rows in zip(self.buffers.values(), queues, strict=True):
            buffer.clear()
            buffer.extend(rows.tolist())

    def _entry_of(self, key: tuple[str, int]) -> int:
        return self.plan.lists[key[0]][key[1]]

    def _fill(self, key: tuple[str, int]) -> float:
        return len(self.buffers[key]) / self.entries[self._entry_of(key)].batch_size

    def enter(self, key: tuple[str, int], rows: Iterable[int]) -> None:
        """Append rows to a buffer, stamped with the commits so far."""
        added = [int(r) for r in rows]
        self.stamp[added] = self.commits
        self.buffers[key].extend(added)

    def _ready(self, key: tuple[str, int]) -> bool:
        """Whether a buffer is full or due (rule 1)."""
        buffer = self.buffers[key]
        if len(buffer) >= self.entries[self._entry_of(key)].batch_size:
            return True
        # Ids enter in commit order and a take keeps the rest in order, so the head
        # of a buffer is its longest-waiting id.
        return (
            self.max_wait is not None
            and bool(buffer)
            and self.commits - int(self.stamp[buffer[0]]) > self.max_wait
        )

    def _next_buffer(self) -> tuple[str, int] | None:
        """The buffer the launch rule picks (rules 1 and 2); None when all are empty."""
        ready = [key for key in self.buffers if self._ready(key)]
        if ready:
            return max(ready, key=lambda k: (k[1], -self.kind_order[k[0]]))
        live = [key for key, buffer in self.buffers.items() if buffer]
        if not live:
            return None
        return max(live, key=lambda k: (self._fill(k), -k[1]))

    def _take(self, key: tuple[str, int], width: int) -> npt.NDArray[np.intp]:
        """Remove up to `width` ids from a buffer, lowest window first (rule 3)."""
        buffer = self.buffers[key]
        held = np.fromiter(buffer, dtype=np.intp, count=len(buffer))
        buffer.clear()
        if len(held) <= width:
            return held
        order = np.argsort(self.window[held], kind="stable")
        buffer.extend(held[np.sort(order[width:])].tolist())
        return held[order[:width]]

    def choose(self) -> _Launch | None:
        """Decide the next launch (the launch rule); None when every buffer is empty."""
        key = self._next_buffer()
        if key is None:
            return None
        entry = self._entry_of(key)
        rows = self._take(key, self.entries[entry].batch_size)
        has_imprint = key[0] not in (WindowKind.PROLOGUE, FULL_SHOT)
        return _Launch(
            entry=entry,
            kind=key[0],
            stage=key[1],
            rows=rows,
            windows=self.window[rows].copy(),
            imprint=self.imprint[rows].copy() if has_imprint else None,
        )

    def prepare(self, launch: _Launch) -> InputData:
        """Read a launch's rows, attach their imprint and pad (reader thread)."""
        inputs = self.plan.read(self.ids[launch.rows], launch.windows)
        if launch.imprint is not None:
            inputs = dataclasses.replace(inputs, imprint=launch.imprint)  # type: ignore[call-arg]
        return _pad(inputs, self.entries[launch.entry].launch_width(len(launch.rows)))

    def decode(self, pool: Pool, launch: _Launch, inputs: InputData) -> int:
        """Decode a launch, record it and route its rows; return the commits."""
        entry = self.entries[launch.entry]
        out, cold, load_seconds = pool.run(
            entry.name, lambda: self.plan.decode(entry, inputs)
        )
        obs, nxt, acc, seconds = out
        m = len(launch.rows)
        self.launches.append(
            (
                launch.entry,
                str(launch.kind),
                m,
                entry.launch_width(m),
                float(seconds),
                cold,
                load_seconds,
                self.ids[launch.rows[0]],
                launch.windows[0],
            )
        )
        return self.route(
            launch,
            np.asarray(obs, dtype=bool)[:m],
            np.asarray(nxt, dtype=bool)[:m],
            np.asarray(acc, dtype=bool)[:m],
        )

    def route(self, launch: _Launch, obs: Bits, nxt: Bits, acc: Bits) -> int:
        """Commit accepted rows and rows at the last entry; move the others on."""
        rows, windows = launch.rows, launch.windows
        last = launch.stage == len(self.plan.lists[launch.kind]) - 1
        keep = np.ones(len(rows), dtype=bool) if last else acc
        self.accept[rows[acc], windows[acc]] = launch.entry
        done = rows[keep]
        self.commits += len(done)
        if not last:
            self.enter((launch.kind, launch.stage + 1), rows[~keep])
        self.obs[done] ^= obs[keep]
        if nxt.shape[1]:
            self.imprint[done] = nxt[keep]
        self.window[done] += 1
        for r in done:
            if self.window[r] == len(self.plan.kinds):
                self.finished += 1
            else:
                self.enter((self.plan.kinds[self.window[r]], 0), (r,))
        return len(done)


def _schedule(run: _Run, pool: Pool, options: _Options, start: float) -> None:
    """
    Launch, read ahead and decode until every stream has finished; after each
    launch the checkpoint may save the run, whose wall time counts from `start`.
    """
    prefetch, progress = options.prefetch, options.progress
    checkpoint = options.checkpoint
    flight: deque[tuple[_Launch, Future[InputData] | None]] = deque()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader") as reader:
        while run.finished < len(run.ids):
            while len(flight) < max(prefetch, 1):
                launch = run.choose()
                if launch is None:
                    break
                ahead = reader.submit(run.prepare, launch) if prefetch else None
                flight.append((launch, ahead))
            if not flight:
                raise RuntimeError("streams are unfinished but every buffer is empty")
            launch, ahead = flight.popleft()
            inputs = ahead.result() if ahead is not None else run.prepare(launch)
            committed = run.decode(pool, launch, inputs)
            if progress is not None and committed:
                progress(committed)
            if checkpoint is not None:
                checkpoint.step(
                    lambda: run.snapshot(
                        [read for read, _ in flight], time.perf_counter() - start
                    )
                )
    assert not flight and not any(run.buffers.values())


def _run_part(
    entries: Sequence[Entry],
    plan: _Plan,
    indices: Sequence[int],
    targets: Callable[[npt.NDArray[np.int64]], Bits],
    options: _Options,
    pool: Pool,
) -> RankResult:
    """Run the cascade over `indices` in `pool` and gather the result."""
    start = time.perf_counter()
    ids = np.asarray(indices, dtype=np.int64)
    target: npt.NDArray[np.bool_] = np.zeros((0, 0), dtype=bool)
    if len(ids):
        target = np.asarray(targets(ids), dtype=bool)
    run = _Run(entries, plan, ids, target.shape[1], options.patience)
    names = tuple(e.name for e in entries)
    checkpoint = options.checkpoint
    state = None if checkpoint is None else checkpoint.load(ids, names)
    if state is not None:
        run.restore(state)
        start -= state.wall_seconds
        log.info("continuing a checkpoint at %d committed windows", run.commits)
        if options.progress is not None:
            options.progress(run.commits)
    if len(ids):
        _schedule(run, pool, options, start)
    log.info("%d rows in %d launches", len(ids), len(run.launches))
    return RankResult(
        index=ids,
        pred=run.obs,
        target=target,
        accept=run.accept,
        launches=np.array(run.launches, dtype=LAUNCH_DTYPE),
        entries=names,
        wall_seconds=time.perf_counter() - start,
    )


def _run_parts(
    entries: Sequence[Entry],
    plan: _Plan,
    parts: Sequence[Sequence[int]],
    targets: Callable[[npt.NDArray[np.int64]], Bits],
    options: _Options,
) -> Iterator[RankResult]:
    """Run the cascade over each part in turn, under one pool for every part."""
    with Pool({e.name: e.decoder for e in entries}, options.budget) as pool:
        for indices in parts:
            yield _run_part(entries, plan, indices, targets, options, pool)


def _stream_plan(entries: Sequence[Entry], streams: StreamSource) -> _Plan:
    kinds = tuple(streams.kind(w) for w in range(streams.num_windows))
    check_cascade(entries, frozenset(kinds))
    return _Plan(
        kinds=kinds,
        lists={
            kind: tuple(i for i, e in enumerate(entries) if kind in e.kinds)
            for kind in dict.fromkeys(kinds)
        },
        imprint_width=streams.imprint_width,
        read=streams.read_rows,
        decode=_decode_window,
    )


def _shot_plan(entries: Sequence[Entry], shots: ShotSource) -> _Plan:
    check_cascade(entries, frozenset())
    return _Plan(
        kinds=(FULL_SHOT,),
        lists={FULL_SHOT: tuple(range(len(entries)))},
        imprint_width=0,
        read=lambda ids, _: read_shots(shots, ids),  # type: ignore[arg-type]
        decode=_decode_shot,
    )


def run_streams(
    entries: Sequence[Entry],
    streams: StreamSource,
    indices: Sequence[int],
    *,
    prefetch: int = 2,
    budget: DeviceBudget | None = None,
    progress: Callable[[int], object] | None = None,
    patience: float | None = DEFAULT_PATIENCE,
) -> RankResult:
    """
    Decode streams window by window through a cascade of window decoders.

    Args:
        entries: The cascade, in order; each entry decodes the kinds it names.
        streams: The streams, e.g. `data.open_streams`.
        indices: The stream ids of this rank.
        prefetch: Launches in flight, the one being decoded included: the reader
            thread reads `prefetch - 1` ahead (1 overlaps nothing); 0 reads inline.
        budget: The device budget, or None to keep every entry loaded.
        progress: Called with the number of windows committed since its last call.
        patience: Rounds (one committed window per stream of `indices`) an id may
            wait in a buffer before the buffer launches as if full; None waits until
            no buffer is full.

    Returns:
        The rank's result, rows in the order of `indices`.

    Raises:
        ValueError: As `check_cascade`, or on a negative `patience`.

    """
    (result,) = run_stream_parts(
        entries,
        streams,
        [indices],
        prefetch=prefetch,
        budget=budget,
        progress=progress,
        patience=patience,
    )
    return result


def run_stream_parts(
    entries: Sequence[Entry],
    streams: StreamSource,
    parts: Sequence[Sequence[int]],
    *,
    prefetch: int = 2,
    budget: DeviceBudget | None = None,
    progress: Callable[[int], object] | None = None,
    patience: float | None = DEFAULT_PATIENCE,
    checkpoint: Checkpointer | None = None,
) -> Iterator[RankResult]:
    """
    Run `run_streams` over each part of a rank's stream ids in turn, under one pool.

    The decoders stay loaded from one part to the next. Each part is scheduled as a
    run of its own, so a part's result is that of `run_streams` over its ids alone.

    Args:
        entries: As in `run_streams`.
        streams: As in `run_streams`.
        parts: The stream ids of each part, in the order they are decoded.
        prefetch: As in `run_streams`.
        budget: As in `run_streams`; one budget for every part.
        progress: As in `run_streams`, over every part.
        patience: As in `run_streams`.
        checkpoint: Saves the part being decoded at most once per period, and
            resumes a part from the state an earlier attempt saved; None does
            neither.

    Returns:
        An iterator of one result per part, each yielded once the part is decoded;
        closing it early unloads every decoder.

    Raises:
        ValueError: As `run_streams`, when called rather than when iterated.

    """
    options = _options(prefetch, budget, progress, patience, checkpoint)
    plan = _stream_plan(entries, streams)
    return _run_parts(entries, plan, parts, streams.targets, options)


def run_full_shot(
    entries: Sequence[Entry],
    shots: ShotSource,
    indices: Sequence[int],
    *,
    prefetch: int = 2,
    budget: DeviceBudget | None = None,
    progress: Callable[[int], object] | None = None,
    patience: float | None = DEFAULT_PATIENCE,
) -> RankResult:
    """
    Decode full shots through a cascade: the one-window case of `run_streams`.

    Args:
        entries: The cascade, in order; `kinds` are ignored.
        shots: The shots, e.g. `data.open_shots`.
        indices: The shot indices of this rank.
        prefetch: As in `run_streams`.
        budget: As in `run_streams`.
        progress: Called with the number of shots committed since its last call.
        patience: As in `run_streams`, a round being one commit per shot. Commits
            never exceed the number of shots, so a patience of 1 or more never
            makes a buffer due.

    Returns:
        The rank's result, rows in the order of `indices`, `accept` of one column.

    Raises:
        ValueError: As `check_cascade`, or on a negative `patience`.

    """
    (result,) = run_full_shot_parts(
        entries,
        shots,
        [indices],
        prefetch=prefetch,
        budget=budget,
        progress=progress,
        patience=patience,
    )
    return result


def run_full_shot_parts(
    entries: Sequence[Entry],
    shots: ShotSource,
    parts: Sequence[Sequence[int]],
    *,
    prefetch: int = 2,
    budget: DeviceBudget | None = None,
    progress: Callable[[int], object] | None = None,
    patience: float | None = DEFAULT_PATIENCE,
    checkpoint: Checkpointer | None = None,
) -> Iterator[RankResult]:
    """
    Run `run_full_shot` over each part of a rank's shot indices, as `run_stream_parts`.

    Args:
        entries: As in `run_full_shot`.
        shots: As in `run_full_shot`.
        parts: The shot indices of each part, in the order they are decoded.
        prefetch: As in `run_full_shot`.
        budget: As in `run_full_shot`; one budget for every part.
        progress: As in `run_full_shot`, over every part.
        patience: As in `run_full_shot`.
        checkpoint: As in `run_stream_parts`.

    Returns:
        An iterator of one result per part, as `run_stream_parts`.

    Raises:
        ValueError: As `run_full_shot`, when called rather than when iterated.

    """
    options = _options(prefetch, budget, progress, patience, checkpoint)
    plan = _shot_plan(entries, shots)
    return _run_parts(
        entries,
        plan,
        parts,
        lambda ids: shot_targets(shots, ids),  # type: ignore[arg-type]
        options,
    )
