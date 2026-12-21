"""
A whole run on tiny precomputed datasets with fake decoders: open, run on two ranks,
write shards, reduce, summarize latency.
"""

from __future__ import annotations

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
from eval_fakes import FakeFullShotDecoder, FakeWindowDecoder, sequential
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment.noise_model import AtomicNoiseParams

from decoder_eval.cascade import Entry, run_full_shot, run_streams
from decoder_eval.data import (
    Streams,
    open_shots,
    open_streams,
    rank_indices,
    read_shots,
    shot_targets,
)
from decoder_eval.latency import summarize
from decoder_eval.protocol import LookbackWindowInputData
from decoder_eval.results import read_shard, reduce, write_shard

NOISE = {"lossy": LOSSY, "lossless": LOSSLESS}
WORLD = 2


def _per_shot(run_dir: Path) -> dict[str, np.ndarray]:
    """The shards' per-item arrays, joined in rank order (= index order here)."""
    shards = [read_shard(path) for path in sorted(run_dir.glob("shard_*.npz"))]
    index = np.concatenate([r.index for r in shards])
    assert np.array_equal(index, np.arange(len(index)))
    return {
        key: np.concatenate([getattr(r, key) for r in shards])
        for key in ("pred", "target", "accept")
    }


class _Rows:
    """`Streams` seen by `sequential`: one stream's window at a time."""

    def __init__(self, streams: Streams) -> None:
        self.streams = streams
        self.kinds = [streams.kind(w) for w in range(streams.num_windows)]
        self.num_windows = streams.num_windows
        self.imprint_width = streams.imprint_width
        self.n_obs = streams.n_obs

    def row(self, i: int, w: int) -> LookbackWindowInputData:
        return self.streams.read([i], w)


def _fake(
    seed: int,
    rate: float,
    width: int,
    n_obs: int,
    kinds: frozenset[WindowKind] = frozenset(WindowKind),
) -> FakeWindowDecoder:
    return FakeWindowDecoder(seed, rate, width, kinds, n_obs=n_obs)


def _entries(streams: Streams, batch: int) -> list[Entry]:
    width, n_obs = streams.imprint_width, streams.n_obs
    edges = frozenset({WindowKind.PROLOGUE, WindowKind.EPILOGUE})
    return [
        Entry("edge", _fake(1, 0.6, width, n_obs, edges), batch, edges),
        Entry("bp", _fake(2, 0.5, width, n_obs), batch),
        Entry("ml", _fake(3, 0.4, width, n_obs), max(batch // 2, 1)),
    ]


@pytest.fixture(scope="module", params=["lossy", "lossless"])
def streams(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Streams:
    noise: AtomicNoiseParams = NOISE[request.param]
    context = window_context(noise)
    path = write_streams(context, tmp_path_factory.mktemp("streams"), request.param)
    return open_streams(path, context, 1, 1)


def test_two_ranks_reduce_to_the_sequential_loop(
    streams: Streams, tmp_path: Path
) -> None:
    # Arrange
    entries = _entries(streams, batch=4)
    cascade = {
        kind: [(i, e.decoder) for i, e in enumerate(entries) if kind in e.kinds]
        for kind in WindowKind
    }
    ids = list(range(len(streams)))
    pred, accept, _ = sequential(cascade, _Rows(streams), ids)  # type: ignore[arg-type]
    num_rounds = 21
    # Act
    pending = []
    for rank in range(WORLD):
        result = run_streams(entries, streams, rank_indices(len(ids), rank, WORLD))
        write_shard(tmp_path, rank, WORLD, result)
        pending.append(reduce(tmp_path, num_items=len(ids), num_rounds=num_rounds))
    blob = (tmp_path / "summary.json").read_bytes()
    again = reduce(tmp_path, num_items=len(ids), num_rounds=num_rounds)
    # Assert
    assert pending[0] is None and pending[1] == again
    assert blob == (tmp_path / "summary.json").read_bytes()
    per_shot = _per_shot(tmp_path)
    assert np.array_equal(per_shot["pred"], pred)
    assert np.array_equal(per_shot["accept"], accept)
    assert np.array_equal(per_shot["target"], streams.targets(ids))
    assert again is not None and again["num_streams"] == len(ids)


def test_a_batch_one_run_summarizes_latency(streams: Streams) -> None:
    entries = _entries(streams, batch=1)
    result = run_streams(entries, streams, range(4), prefetch=0)
    summary = summarize(result, warmup_streams=1)
    timed = summary["windows"]["count"] + summary["excluded"]["windows"]
    assert timed == 3 * streams.num_windows
    assert set(summary["entries"]["edge"]) <= {"prologue", "epilogue"}


@pytest.mark.parametrize("noise", ["lossy", "lossless"])
def test_a_full_shot_run_on_two_ranks_reduces(noise: str, tmp_path: Path) -> None:
    # Arrange
    context = full_shot_context(NOISE[noise])
    shots = open_shots(write_shots(context, tmp_path / "data", noise), context)
    decoders = [FakeFullShotDecoder(s, 0.5, n_obs=1) for s in (1, 2)]
    entries = [Entry("a", decoders[0], 3), Entry("b", decoders[1], 2)]
    n = len(shots)
    # Act
    for rank in range(WORLD):
        result = run_full_shot(entries, shots, rank_indices(n, rank, WORLD))
        write_shard(tmp_path / "run", rank, WORLD, result)
    summary = reduce(tmp_path / "run", num_items=n, num_rounds=21)
    # Assert
    batch = read_shots(shots, range(n))
    expect = []
    for det in batch.det_values:
        obs, ok = decoders[0].decide(det)
        expect.append(obs if ok else decoders[1].decide(det)[0])
    per_shot = _per_shot(tmp_path / "run")
    assert np.array_equal(per_shot["pred"], np.array(expect))
    assert np.array_equal(per_shot["target"], shot_targets(shots, range(n)))
    assert summary is not None and summary["num_windows"] == 1
