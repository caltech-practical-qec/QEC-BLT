"""GraphReplay: a device function replayed as a CUDA graph returns what it returns."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_decoder.graph_replay import GraphReplay  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)

CUDA = torch.device("cuda")
N_DET, N_MEAS = 12, 5


class _Counted:
    """A small decode of bits, counting how often Python runs it."""

    def __init__(self) -> None:
        self.calls = 0
        self.weight = torch.randn(N_DET, 3, device=CUDA)

    def __call__(self, det, dirty, lost, flip=False):
        self.calls += 1
        if dirty is not None:
            det = det ^ dirty
        scores = det.float() @ self.weight
        if lost is not None:
            scores = scores + lost.sum(dim=1, keepdim=True)
        return torch.cat([(scores > 1.0) ^ flip, det], dim=1)


def _bits(seed: int, n_shots: int = 4):
    rng = np.random.default_rng(seed)
    return (
        rng.random((n_shots, N_DET)) < 0.5,
        rng.random((n_shots, N_DET)) < 0.2,
        rng.random((n_shots, N_MEAS)) < 0.3,
    )


def _direct(function, det, dirty, lost, *flags):
    tensors = [
        None if array is None else torch.from_numpy(array).to(CUDA)
        for array in (det, dirty, lost)
    ]
    return function(*tensors, *flags).cpu().numpy()


def test_a_replay_returns_what_the_function_returns_on_every_batch():
    function = _Counted()
    replay = GraphReplay(function, CUDA)

    for seed in range(5):
        batch = _bits(seed)

        decoded = replay(*batch)

        assert decoded.dtype == np.bool_
        assert np.array_equal(decoded, _direct(function, *batch))


def test_python_runs_the_function_only_to_capture_it():
    function = _Counted()
    replay = GraphReplay(function, CUDA)
    replay(*_bits(0))
    captured = function.calls

    for seed in range(1, 6):
        replay(*_bits(seed))

    assert captured > 0 and function.calls == captured


def test_another_batch_size_or_flag_is_another_graph():
    function = _Counted()
    replay = GraphReplay(function, CUDA)
    small, large = _bits(0, n_shots=2), _bits(1, n_shots=7)

    plain = replay(*small)
    flipped = replay(*small, True)
    wide = replay(*large)

    assert np.array_equal(plain, _direct(function, *small))
    assert np.array_equal(flipped, _direct(function, *small, True))
    assert np.array_equal(wide, _direct(function, *large))
    assert not np.array_equal(plain, flipped)
    assert np.array_equal(replay(*small), plain)


def test_an_absent_input_reaches_the_function_as_none():
    function = _Counted()
    replay = GraphReplay(function, CUDA)
    det, _, lost = _bits(3)

    assert np.array_equal(replay(det, None, lost), _direct(function, det, None, lost))
    assert np.array_equal(replay(det, None, None), _direct(function, det, None, None))


def test_a_returned_array_outlives_the_next_call():
    replay = GraphReplay(_Counted(), CUDA)
    first_batch, second_batch = _bits(0, n_shots=1), _bits(1, n_shots=1)

    first = replay(*first_batch)
    kept = first.copy()
    second = replay(*second_batch)

    assert not np.array_equal(first, second)
    assert np.array_equal(first, kept)
