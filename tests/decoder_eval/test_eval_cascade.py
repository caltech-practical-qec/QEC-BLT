"""The buffered cascade against a sequential loop (`decoder_eval.cascade`)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from eval_fakes import (
    N_OBS,
    FakeDevice,
    FakeFullShotDecoder,
    FakeOOM,
    FakeShots,
    FakeStreams,
    FakeWindowDecoder,
    sequential,
)
from qec_atom.data.window_data import WindowKind

from decoder_eval import cascade
from decoder_eval.cascade import (
    DeviceBudget,
    Entry,
    check_cascade,
    run_full_shot,
    run_streams,
)
from decoder_eval.data import rank_indices
from decoder_eval.protocol import LookbackWindowInputData

P, B, E = WindowKind.PROLOGUE, WindowKind.BODY, WindowKind.EPILOGUE
EDGES = frozenset({P, E})
BODY = frozenset({B})
IMPRINT = 5
#: (name, seed, accept rate, batch size, kinds)
Spec = tuple[str, int, float, int, frozenset[WindowKind]]


def _entries(specs: list[Spec], device: FakeDevice | None = None) -> list[Entry]:
    return [
        Entry(
            name,
            FakeWindowDecoder(
                seed, rate, IMPRINT, kinds, device=device, footprint=10 + seed
            ),
            batch,
            kinds,
        )
        for name, seed, rate, batch, kinds in specs
    ]


def _reference(entries: list[Entry], streams: FakeStreams, ids: list[int]):  # type: ignore[no-untyped-def]
    cascade = {
        kind: [(i, e.decoder) for i, e in enumerate(entries) if kind in e.kinds]
        for kind in (P, B, E)
    }
    return sequential(cascade, streams, ids)  # type: ignore[arg-type]


def _specs(batches: tuple[int, int, int, int]) -> list[Spec]:
    return [
        ("edge", 1, 0.5, batches[0], EDGES),
        ("bp", 2, 0.6, batches[1], frozenset({P, B, E})),
        ("ml_gate", 3, 0.4, batches[2], BODY),
        ("ml_last", 4, 0.3, batches[3], frozenset({B, E})),
    ]


BATCHES = {
    "one": (1, 1, 1, 1),
    "three": (3, 3, 3, 3),
    "wide": (64, 64, 64, 64),
    "mixed": (4, 7, 2, 1),
}


@pytest.mark.parametrize("batches", BATCHES.values(), ids=BATCHES.keys())
@pytest.mark.parametrize("prefetch", [0, 1, 2, 5])
@pytest.mark.parametrize("world", [1, 2, 3])
def test_the_buffered_run_equals_the_sequential_loop(
    batches: tuple[int, int, int, int], prefetch: int, world: int
) -> None:
    # Arrange
    streams = FakeStreams(num_windows=6, imprint_width=IMPRINT)
    entries = _entries(_specs(batches))
    ids = list(range(100, 117))
    pred, accept, final = _reference(entries, streams, ids)
    # Act
    results = [
        run_streams(
            entries,
            streams,
            [ids[k] for k in rank_indices(len(ids), rank, world)],
            prefetch=prefetch,
        )
        for rank in range(world)
    ]
    # Assert
    got_pred = np.concatenate([r.pred for r in results])
    got_accept = np.concatenate([r.accept for r in results])
    assert np.array_equal(np.concatenate([r.index for r in results]), ids)
    assert np.array_equal(got_pred, pred)
    assert np.array_equal(got_accept, accept)
    epilogue = streams.num_windows - 1
    seen = {
        key: imp
        for e in entries
        for key, imp in e.decoder.imprints_seen.items()  # type: ignore[attr-defined]
        if key[1] == epilogue
    }
    for r, i in enumerate(ids):
        assert np.array_equal(seen[(i, epilogue)], final[r])


def test_targets_and_entry_names_are_reported() -> None:
    streams = FakeStreams(num_windows=4)
    entries = _entries(_specs((2, 2, 2, 2)))
    result = run_streams(entries, streams, range(5))
    assert np.array_equal(result.target, streams.targets(range(5)))
    assert result.entries == ("edge", "bp", "ml_gate", "ml_last")
    assert result.pred.shape == (5, N_OBS) and result.accept.shape == (5, 4)
    assert result.wall_seconds > 0.0


def test_each_window_is_decoded_by_an_entry_at_most_once_and_committed_once() -> None:
    # Arrange
    streams = FakeStreams(num_windows=7)
    entries = _entries(_specs((3, 5, 2, 4)))
    committed: list[int] = []
    # Act
    result = run_streams(
        entries, streams, range(23), prefetch=2, progress=committed.append
    )
    # Assert
    for entry in entries:
        counts = Counter(entry.decoder.rows_seen)  # type: ignore[attr-defined]
        assert max(counts.values()) == 1
    assert sum(committed) == 23 * 7
    first = Counter(
        key
        for e in entries
        for key in e.decoder.rows_seen  # type: ignore[attr-defined]
    )
    assert len(first) == 23 * 7
    assert result.launches["rows"].sum() == sum(first.values())


def test_every_launch_has_the_entry_width_and_never_more_rows() -> None:
    streams = FakeStreams(num_windows=5)
    entries = _entries(_specs((4, 7, 2, 1)))
    result = run_streams(entries, streams, range(19), prefetch=5)
    for entry in entries:
        widths = set(entry.decoder.widths)  # type: ignore[attr-defined]
        assert widths <= {entry.batch_size}
    names = np.array(result.entries)[result.launches["entry"]]
    batch = {e.name: e.batch_size for e in entries}
    assert all(
        rows <= batch[n] == width
        for n, rows, width in zip(
            names, result.launches["rows"], result.launches["width"], strict=True
        )
    )


PADDED = ("det_values", "meas_lost", "det_dirty", "meas_lost_before", "imprint")


class _PaddingProbe(FakeWindowDecoder):
    """Checks that a padding row (no stream id) carries only zeros."""

    def predict(self, inputs: LookbackWindowInputData):  # type: ignore[no-untyped-def, override]
        for r, info in enumerate(inputs.info):
            if "id" not in info:
                for field in PADDED:
                    value = getattr(inputs, field)
                    assert value is None or not np.asarray(value[r]).any(), field
                self.padding_rows += 1
        return super().predict(inputs)


def test_padding_rows_carry_zeros_and_never_reach_the_state() -> None:
    # Arrange
    streams = FakeStreams(num_windows=5)
    probe = _PaddingProbe(5, 0.5, IMPRINT)
    probe.padding_rows = 0  # type: ignore[attr-defined]
    last = _entries([("last", 6, 0.5, 3, frozenset(WindowKind))])
    entries = [Entry("probe", probe, 8), *last]
    ids = list(range(11))
    pred, accept, _ = _reference(entries, streams, ids)
    # Act
    result = run_streams(entries, streams, ids)
    # Assert
    assert probe.padding_rows > 0  # type: ignore[attr-defined]
    assert np.array_equal(result.pred, pred) and np.array_equal(result.accept, accept)


def test_a_late_entry_that_rarely_gets_rows_still_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    streams = FakeStreams(num_windows=6)
    specs: list[Spec] = [
        ("first", 1, 0.97, 4, frozenset(WindowKind)),
        ("late", 2, 0.5, 64, frozenset(WindowKind)),
    ]
    entries = _entries(specs)
    ids = list(range(9))
    pred, accept, _ = _reference(entries, streams, ids)
    runs: list[cascade._Run] = []
    schedule = cascade._schedule

    def recording(run: cascade._Run, *args: object) -> None:
        runs.append(run)
        schedule(run, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(cascade, "_schedule", recording)
    # Act
    result = run_streams(entries, streams, ids, prefetch=2)
    # Assert
    assert np.array_equal(result.pred, pred) and np.array_equal(result.accept, accept)
    assert not any(runs[0].buffers.values())
    assert runs[0].choose() is None


# the launch rule


def _bare_run(
    batch: int,
    depth: int,
    patience: float | None = None,
    kinds: tuple[WindowKind, ...] = (B,),
) -> cascade._Run:
    """64 streams over `depth` entries of width `batch`, all kinds; buffers empty."""
    entries = _entries(
        [(f"e{k}", k, 0.5, batch, frozenset(kinds)) for k in range(depth)]
    )
    plan = cascade._Plan(
        kinds=kinds,
        lists=dict.fromkeys(kinds, tuple(range(depth))),
        imprint_width=IMPRINT,
        read=lambda ids, windows: None,  # type: ignore[arg-type, return-value]
        decode=cascade._decode_window,
    )
    run = cascade._Run(entries, plan, np.arange(64, dtype=np.int64), N_OBS, patience)
    run.buffers[(kinds[0], 0)].clear()
    return run


def _fill(run: cascade._Run, stage: int, rows: range, kind: WindowKind = B) -> None:
    run.enter((kind, stage), rows)


def test_with_no_full_buffer_the_fullest_buffer_launches_first() -> None:
    # Arrange: position 0 holds 2 of 8, position 1 holds 5 of 8
    run = _bare_run(batch=8, depth=3)
    _fill(run, 0, range(0, 2))
    _fill(run, 1, range(10, 15))
    # Act
    launch = run.choose()
    # Assert
    assert launch is not None and launch.stage == 1
    assert list(launch.rows) == list(range(10, 15))


def test_with_equal_fill_the_earlier_buffer_launches_first() -> None:
    run = _bare_run(batch=8, depth=3)
    _fill(run, 2, range(20, 23))
    _fill(run, 1, range(10, 13))
    launch = run.choose()
    assert launch is not None and launch.stage == 1


@pytest.mark.parametrize(
    ("fills", "expected"),
    [
        ({0: range(0, 8), 1: range(10, 17)}, 0),
        ({0: range(0, 8), 1: range(10, 18), 2: range(20, 27)}, 1),
        ({0: range(0, 9), 2: range(20, 28)}, 2),
    ],
)
def test_a_full_buffer_launches_before_any_partial_one_and_the_deepest_first(
    fills: dict[int, range], expected: int
) -> None:
    run = _bare_run(batch=8, depth=3)
    for stage, rows in fills.items():
        _fill(run, stage, rows)
    launch = run.choose()
    assert launch is not None and launch.stage == expected and len(launch.rows) == 8


FEW_STREAMS_LAUNCH_BOUND = 220


def test_few_streams_at_a_wide_batch_launch_rarely_and_equal_the_loop() -> None:
    """
    64 streams at width 256 over 24 windows, three body entries, the first accepting
    about half; an earliest-non-empty-buffer rule would exceed the bound.
    """
    # Arrange
    streams = FakeStreams(num_windows=24, imprint_width=IMPRINT)
    specs: list[Spec] = [
        ("edge", 1, 0.5, 256, EDGES),
        ("first", 2, 0.5, 256, BODY),
        ("second", 3, 0.6, 256, BODY),
        ("last", 4, 0.3, 256, frozenset(WindowKind)),
    ]
    entries = _entries(specs)
    ids = list(range(64))
    pred, accept, _ = _reference(entries, streams, ids)
    # Act
    result = run_streams(entries, streams, ids, prefetch=2)
    # Assert
    assert np.array_equal(result.pred, pred) and np.array_equal(result.accept, accept)
    assert len(result.launches) < FEW_STREAMS_LAUNCH_BOUND


# patience and the order within a launch

STREAMS = 64


@pytest.mark.parametrize(("patience", "waited"), [(1.0, 1), (0.5, 0.5), (4.0, 4)])
def test_a_buffer_that_never_fills_launches_once_its_oldest_row_waited_patience_rounds(
    patience: float, waited: float
) -> None:
    # Arrange: one row at the late position; the early position is fuller
    run = _bare_run(batch=8, depth=2, patience=patience)
    _fill(run, 1, range(5, 6))
    _fill(run, 0, range(10, 12))
    limit = int(waited * STREAMS)
    # Act
    run.commits = limit
    on_time = run._next_buffer()
    run.commits = limit + 1
    late = run._next_buffer()
    # Assert
    assert on_time == (B, 0)
    assert late == (B, 1)


def test_a_due_buffer_launches_partial_and_before_a_shallower_full_one() -> None:
    run = _bare_run(batch=8, depth=2, patience=1.0)
    _fill(run, 1, range(5, 7))
    _fill(run, 0, range(10, 18))
    run.commits = STREAMS + 1
    launch = run.choose()
    assert launch is not None and launch.stage == 1
    assert list(launch.rows) == [5, 6]


def test_without_patience_a_waiting_row_yields_to_full_and_fuller_buffers() -> None:
    # Arrange
    run = _bare_run(batch=8, depth=2, patience=None)
    _fill(run, 1, range(5, 6))
    _fill(run, 0, range(10, 18))
    run.commits = 10**9
    # Act
    first = run.choose()
    _fill(run, 0, range(20, 22))
    second = run.choose()
    third = run.choose()
    # Assert
    assert first is not None and first.stage == 0
    assert second is not None and second.stage == 0
    assert third is not None and third.stage == 1


def test_the_wait_counts_from_when_the_row_entered_the_buffer() -> None:
    run = _bare_run(batch=8, depth=2, patience=1.0)
    _fill(run, 0, range(10, 12))
    run.commits = 100
    _fill(run, 1, range(5, 6))
    run.commits = 100 + STREAMS
    assert run._next_buffer() == (B, 0)
    run.commits = 101 + STREAMS
    assert run._next_buffer() == (B, 1)


def test_a_launch_takes_the_lowest_windows_first_in_arrival_order() -> None:
    # Arrange: rows 10..15 arrive in this order at windows 3, 1, 2, 1, 0, 3
    run = _bare_run(batch=4, depth=1)
    run.window[10:16] = [3, 1, 2, 1, 0, 3]
    _fill(run, 0, range(10, 16))
    # Act
    first = run.choose()
    second = run.choose()
    # Assert
    assert first is not None and second is not None
    assert list(first.rows) == [14, 11, 13, 12]
    assert list(first.windows) == [0, 1, 1, 2]
    assert list(second.rows) == [10, 15]
    assert run.choose() is None


def test_the_oldest_row_stays_the_wait_reference_after_a_lowest_first_take() -> None:
    # Arrange: row 10 (window 5) arrives first and is passed over by the take
    run = _bare_run(batch=2, depth=1, patience=1.0)
    run.window[10:13] = [5, 0, 0]
    _fill(run, 0, range(10, 11))
    run.commits = 50
    _fill(run, 0, range(11, 13))
    taken = run.choose()
    run.commits = STREAMS + 1
    # Act
    due = run._next_buffer()
    # Assert
    assert taken is not None and list(taken.rows) == [11, 12]
    assert due == (B, 0)


@pytest.mark.parametrize("patience", [None, 1.0])
def test_at_equal_depth_the_kind_earliest_in_the_stream_launches_first(
    patience: float | None,
) -> None:
    # Arrange: position 1 of every kind is full (or due), listed in reverse
    run = _bare_run(batch=4, depth=2, patience=patience, kinds=(P, B, E))
    size = 4 if patience is None else 1
    for k, kind in enumerate((E, B, P)):
        _fill(run, 1, range(10 * k, 10 * k + size), kind)
    run.commits = STREAMS + 1
    # Act
    order = [launch.kind for launch in iter(run.choose, None)]
    # Assert
    assert order == [P, B, E]


@pytest.mark.parametrize("patience", [None, 0.0, 0.25, 1.0, 4.0, 1e9])
@pytest.mark.parametrize("batches", [(3, 5, 2, 4), (16, 16, 16, 16), (1, 4, 8, 2)])
def test_results_do_not_depend_on_patience(
    patience: float | None, batches: tuple[int, int, int, int]
) -> None:
    # Arrange
    streams = FakeStreams(num_windows=9, imprint_width=IMPRINT)
    entries = _entries(_specs(batches))
    ids = list(range(37))
    pred, accept, _ = _reference(entries, streams, ids)
    # Act
    result = run_streams(entries, streams, ids, patience=patience)
    # Assert
    assert np.array_equal(result.pred, pred)
    assert np.array_equal(result.accept, accept)


@pytest.mark.parametrize("patience", [None, 0.0, 1.0])
def test_a_full_shot_run_does_not_depend_on_patience(patience: float | None) -> None:
    entries = [
        Entry("s0", FakeFullShotDecoder(1, 0.9), 4),
        Entry("s1", FakeFullShotDecoder(2, 0.5), 16),
    ]
    shots = FakeShots(30)
    base = run_full_shot(entries, shots, range(30), patience=None)  # type: ignore[arg-type]
    got = run_full_shot(entries, shots, range(30), patience=patience)  # type: ignore[arg-type]
    assert np.array_equal(got.pred, base.pred)
    assert np.array_equal(got.accept, base.accept)


@pytest.mark.parametrize("runner", ["streams", "full_shot"])
def test_a_negative_patience_is_refused(runner: str) -> None:
    entries = _entries([("a", 1, 0.5, 2, frozenset(WindowKind))])
    with pytest.raises(ValueError, match="patience"):
        if runner == "streams":
            run_streams(entries, FakeStreams(4), range(3), patience=-1.0)
        else:
            run_full_shot(entries, FakeShots(3), range(3), patience=-0.5)  # type: ignore[arg-type]


def _small_launches(patience: float | None) -> tuple[int, int]:
    """Launches under a quarter of the width, and all launches, of a straggler run."""
    streams = FakeStreams(num_windows=40, imprint_width=IMPRINT)
    specs: list[Spec] = [
        ("first", 1, 0.98, 32, frozenset(WindowKind)),
        ("deep", 2, 0.5, 32, frozenset(WindowKind)),
        ("last", 3, 0.5, 32, frozenset(WindowKind)),
    ]
    entries = _entries(specs)
    ids = list(range(256))
    result = run_streams(entries, streams, ids, patience=patience)
    rows, width = result.launches["rows"], result.launches["width"]
    return int((4 * rows < width).sum()), len(rows)


def test_patience_cuts_the_small_straggler_launches_at_the_end_of_a_run() -> None:
    """
    256 streams, 40 windows, a first entry accepting 98%: the late entries get about
    5 rows per round at width 32.
    """
    # Act
    small_off, total_off = _small_launches(None)
    small_on, total_on = _small_launches(4.0)
    # Assert
    assert 3 * small_on < small_off
    assert total_on < total_off


def test_a_rejected_row_at_the_last_entry_is_committed_and_flagged() -> None:
    streams = FakeStreams(num_windows=4)
    entries = _entries([("never", 1, 0.0, 3, frozenset(WindowKind))])
    ids = list(range(7))
    pred, _, _ = _reference(entries, streams, ids)
    result = run_streams(entries, streams, ids)
    assert (result.accept == -1).all()
    assert np.array_equal(result.pred, pred)


@pytest.mark.parametrize(
    ("n_obs", "imprint"), [(N_OBS + 2, IMPRINT), (N_OBS, IMPRINT + 2)]
)
def test_a_window_decoder_of_wider_outputs_than_the_streams_raises(
    n_obs: int, imprint: int
) -> None:
    # Arrange: obs or next imprint wider than the streams' (no width is checked
    # on the decode path, so numpy's assignment refuses it; a decoder of one
    # column would be broadcast, one of none on a BODY window ignored)
    decoder = FakeWindowDecoder(1, 0.5, imprint, n_obs=n_obs)
    entries = [Entry("wide", decoder, 2, frozenset(WindowKind))]
    # Act, Assert
    with pytest.raises(ValueError, match="broadcast|shape mismatch"):
        run_streams(entries, FakeStreams(num_windows=4, imprint_width=IMPRINT), [0, 1])


def test_a_full_shot_decoder_of_more_observables_than_the_shots_raises() -> None:
    entries = [Entry("wide", FakeFullShotDecoder(1, 0.5, n_obs=N_OBS + 2), 2)]
    with pytest.raises(ValueError, match="broadcast"):
        run_full_shot(entries, FakeShots(4), [0, 1, 2, 3])  # type: ignore[arg-type]


def test_the_run_under_a_tight_budget_equals_the_sequential_loop() -> None:
    # Arrange: room for one entry at a time
    device = FakeDevice()
    entries = _entries(_specs((3, 5, 2, 4)), device=device)
    streams = FakeStreams(num_windows=6)
    ids = list(range(31))
    pred, accept, _ = _reference(entries, streams, ids)
    budget = DeviceBudget(device.used_bytes, 15, out_of_memory=(FakeOOM,))
    # Act
    result = run_streams(entries, streams, ids, budget=budget)
    # Assert
    assert np.array_equal(result.pred, pred) and np.array_equal(result.accept, accept)
    loads = sum(e.decoder.loads for e in entries)  # type: ignore[attr-defined]
    assert loads > len(entries)
    assert result.launches["cold"].sum() == loads
    assert device.used == 0
    assert not any(e.decoder.loaded for e in entries)  # type: ignore[attr-defined]


def test_without_a_budget_each_entry_loads_once_and_is_unloaded_at_the_end() -> None:
    entries = _entries(_specs((3, 5, 2, 4)))
    run_streams(entries, FakeStreams(num_windows=5), range(13))
    assert all(e.decoder.loads == 1 for e in entries)  # type: ignore[attr-defined]
    assert not any(e.decoder.loaded for e in entries)  # type: ignore[attr-defined]


class _Broken(FakeWindowDecoder):
    def predict(self, inputs: LookbackWindowInputData):  # type: ignore[no-untyped-def, override]
        raise RuntimeError("decoder bug")


def test_an_entry_that_raises_ends_the_run_with_every_entry_unloaded() -> None:
    entries = [
        *_entries([("ok", 1, 0.5, 2, frozenset(WindowKind))]),
        Entry("broken", _Broken(2, 0.5, IMPRINT), 2),
    ]
    with pytest.raises(RuntimeError, match="decoder bug"):
        run_streams(entries, FakeStreams(num_windows=4), range(10))
    assert not any(e.decoder.loaded for e in entries)  # type: ignore[attr-defined]


# check_cascade


@pytest.mark.parametrize(
    ("specs", "match"),
    [
        ([], "empty"),
        ([("a", 1, 0.5, 0, frozenset(WindowKind))], "batch"),
        ([("a", 1, 0.5, 2, frozenset(WindowKind))] * 2, "duplicate"),
        ([("a", 1, 0.5, 2, BODY)], "prologue"),
    ],
)
def test_check_cascade_refuses(specs: list[Spec], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_cascade(_entries(specs), frozenset(WindowKind))


def test_check_cascade_ignores_kinds_the_run_does_not_hold() -> None:
    check_cascade(_entries([("a", 1, 0.5, 2, BODY)]), frozenset({B}))


def test_run_streams_checks_the_cascade_first() -> None:
    with pytest.raises(ValueError, match="epilogue"):
        entries = _entries([("a", 1, 0.5, 2, frozenset({P, B}))])
        run_streams(entries, FakeStreams(4), range(3))


# full shots


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("batches", [(1, 1), (3, 64), (5, 2)])
def test_a_full_shot_run_is_the_one_window_case(
    prefetch: int, batches: tuple[int, int]
) -> None:
    # Arrange
    decoders = [FakeFullShotDecoder(1, 0.6), FakeFullShotDecoder(2, 0.5)]
    pairs = zip(decoders, batches, strict=True)
    entries = [Entry(f"s{k}", d, b) for k, (d, b) in enumerate(pairs)]
    shots = FakeShots(40)
    ids = list(range(3, 21))
    expect_pred = np.zeros((len(ids), N_OBS), dtype=bool)
    expect_accept = np.full((len(ids), 1), -1, dtype=np.int8)
    for r, i in enumerate(ids):
        det = shots[i][0].det_values[0]
        for k, d in enumerate(decoders):
            obs, ok = d.decide(det)
            if ok:
                expect_accept[r, 0] = k
            if ok or k == len(decoders) - 1:
                expect_pred[r] = obs
                break
    # Act
    result = run_full_shot(entries, shots, ids, prefetch=prefetch)  # type: ignore[arg-type]
    # Assert
    assert np.array_equal(result.pred, expect_pred)
    assert np.array_equal(result.accept, expect_accept)
    assert np.array_equal(result.target, np.concatenate([shots[i][1].obs for i in ids]))
    assert set(result.launches["kind"]) == {"full_shot"}
    for entry in entries:
        assert set(entry.decoder.widths) <= {entry.batch_size}  # type: ignore[attr-defined]
