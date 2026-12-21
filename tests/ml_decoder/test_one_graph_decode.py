"""
In `cuda-graph` mode a gauge-fixing decode is one CUDA graph replay: the readout
gauge fix, the model, the imprint repair (on gross_144_12_12, whose body unit has
metachecks) and the acceptance flag are all in the captured graph, the host hands the
device the recorded bits, and the result equals the eager decode bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest
from ml_fixtures import MULTI_BLOCK_CODE, body_window, shot_inputs

torch = pytest.importorskip("torch")
from ml_gpu_decoders import gauged_full_shot, gauged_window  # noqa: E402

from ml_decoder.config import RuntimeSettings  # noqa: E402
from ml_decoder.gauge_fixing import DeviceGaugeFixing  # noqa: E402
from ml_decoder.graph_replay import GraphReplay  # noqa: E402

pytestmark = [
    pytest.mark.slow,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

EAGER = RuntimeSettings("cuda", False, None)
CUDA_GRAPH = RuntimeSettings("cuda", False, "cuda-graph")
N_SHOTS = 6
SEEDS = (1, 2, 3)


class _Counts:
    """Python calls of the gauge fix, graph replays, and the host bits replayed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.gauge = self.replays = 0
        self.host_det: list[np.ndarray] = []
        forward, replay, call = (
            DeviceGaugeFixing.forward,
            torch.cuda.CUDAGraph.replay,
            GraphReplay.__call__,
        )

        def counted_forward(module, *args):
            self.gauge += 1
            return forward(module, *args)

        def counted_replay(graph):
            self.replays += 1
            return replay(graph)

        def recorded_call(replayer, det, *rest):
            self.host_det.append(det.copy())
            return call(replayer, det, *rest)

        monkeypatch.setattr(DeviceGaugeFixing, "forward", counted_forward)
        monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", counted_replay)
        monkeypatch.setattr(GraphReplay, "__call__", recorded_call)


def _assert_one_replay_per_decode(monkeypatch, replayed, eager, batches, recorded):
    replayed.predict(batches[0])
    counts = _Counts(monkeypatch)

    for batch in batches:
        got, want = replayed.predict(batch), eager.predict(batch)

        for a, b in zip(got[:-1], want[:-1]):
            assert np.array_equal(a, b)
    assert counts.replays == len(batches)
    assert counts.gauge == len(batches)  # the eager decoder's, none of the replay's
    for det, batch in zip(counts.host_det, batches):
        assert np.array_equal(det, recorded(batch))


def test_a_full_shot_decode_is_one_replay_with_the_gauge_fix_inside(
    tmp_path, monkeypatch
):
    replayed, context = gauged_full_shot(tmp_path / "graph", CUDA_GRAPH)
    eager, _ = gauged_full_shot(tmp_path / "eager", EAGER)
    batches = [shot_inputs(context, N_SHOTS, seed=seed) for seed in SEEDS]

    _assert_one_replay_per_decode(
        monkeypatch, replayed, eager, batches, lambda b: np.asarray(b.det_values)
    )


@pytest.mark.parametrize("code", [MULTI_BLOCK_CODE, "gross_144_12_12.npz"])
def test_a_window_decode_is_one_replay_with_the_gauge_fix_inside(
    tmp_path, monkeypatch, code
):
    replayed = gauged_window(tmp_path / "graph", CUDA_GRAPH, code)
    eager = gauged_window(tmp_path / "eager", EAGER, code)
    assert (replayed._repair is not None) == (code == "gross_144_12_12.npz")
    batches = [
        body_window(replayed, N_SHOTS, seed=seed, imprint=False) for seed in SEEDS
    ]

    _assert_one_replay_per_decode(
        monkeypatch, replayed, eager, batches, lambda b: np.asarray(b.det_values)
    )
