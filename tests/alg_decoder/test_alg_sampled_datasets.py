"""
A lossy dataset sampled by QEC-Atom, read by `decoder_eval` and decoded by a real
CPU `alg_decoder` decoder, scored against the dataset's own observables.

A column order changed in the sampler, the reader or an adapter alone (a detector
shifted, the two observables of the 3x3 toric code exchanged, loss flags on other
measurements) leaves most accepted answers wrong or most answers unaccepted, so
each run is held to few wrong answers among many accepted ones. Each decoder call
must also return the widths the cascade allocates: the observables, and the
imprint (none on an EPILOGUE window).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from qec_atom.codes import CSSCode
from qec_atom.data import InputData, save_precomputed_dataset
from qec_atom.data.window_data import WindowInputData, WindowKind
from qec_atom.experiment import (
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    WindowContext,
    build_full_shot_context,
    build_window_context,
)

from alg_decoder import config
from alg_decoder.full_shot import AlgFullShotDecoder
from alg_decoder.window import AlgWindowDecoder, WindowConfig
from decoder_eval.cascade import Entry, run_full_shot, run_streams
from decoder_eval.data import open_shots, open_streams
from decoder_eval.results import RankResult

#: the boundary fallback's CPU sweep
CPU = config.cut(config.named("loss_fallback_cpu_ip_2026_11"), ["BP_P0"])
#: loss well above the Pauli noise, so loss flags on other measurements are seen
NOISE = AtomicNoiseParams(
    p_reset=5e-4,
    p_meas=5e-4,
    p_data_meas=5e-4,
    p_dep_single=5e-4,
    p_dep_two=5e-4,
    p_dep_idle=5e-5,
    p_loss_single=3e-3,
    p_loss_two=3e-3,
    p_loss_idle=3e-4,
)
ROUNDS, PERIOD = 24, 3
ITEMS, BATCH = 128, 32
#: a run's answers: at least this share accepted, at most this share of the
#: accepted wrong
MIN_ACCEPTED, MAX_WRONG = 0.75, 0.125

Basis = Literal["X", "Z"]


def _toric_code(size: int) -> CSSCode:
    """
    The `size` x `size` toric code: a qubit per edge of the periodic square
    lattice, an X check per vertex and a Z check per face, one of each dropped
    (they are products of the others).
    """
    n = 2 * size * size

    def edge(x: int, y: int, direction: int) -> int:
        return 2 * ((x % size) * size + y % size) + direction

    hx = np.zeros((size * size, n), dtype=bool)
    hz = np.zeros((size * size, n), dtype=bool)
    for x in range(size):
        for y in range(size):
            check = x * size + y
            hx[
                check,
                [edge(x, y, 0), edge(x, y, 1), edge(x - 1, y, 0), edge(x, y - 1, 1)],
            ] = True
            hz[
                check,
                [edge(x, y, 0), edge(x, y, 1), edge(x + 1, y, 1), edge(x, y + 1, 0)],
            ] = True
    return CSSCode.from_check_matrices(hx[:-1], hz[:-1], name=f"toric_{size}")


def _params(basis: Basis) -> MemoryCircuitParams:
    return MemoryCircuitParams(basis, ROUNDS, "onebit", PERIOD)


class _WidthChecked:
    """A decoder that refuses an answer of other widths than the cascade's."""

    def __init__(
        self,
        decoder: AlgWindowDecoder | AlgFullShotDecoder,
        n_obs: int,
        imprint_width: int,
    ) -> None:
        self.decoder, self.n_obs, self.imprint_width = decoder, n_obs, imprint_width
        self.calls = 0

    def predict(self, inputs: InputData) -> tuple[object, ...]:
        rows = len(inputs.det_values)
        out = self.decoder.predict(inputs)  # type: ignore[arg-type]
        assert np.shape(out[0]) == (rows, self.n_obs)
        if isinstance(inputs, WindowInputData):
            width = 0 if inputs.kind is WindowKind.EPILOGUE else self.imprint_width
            assert np.shape(out[1]) == (rows, width), inputs.kind
        self.calls += 1
        return out

    def load(self) -> None:
        self.decoder.load()

    def unload(self) -> None:
        self.decoder.unload()


def _score(result: RankResult) -> tuple[float, float]:
    """
    The share of items every window of which was accepted, and the share of those
    whose observables are wrong.
    """
    accepted = (result.accept >= 0).all(axis=1)
    wrong = (result.pred != result.target).any(axis=1)
    return accepted.mean(), (wrong & accepted).sum() / max(accepted.sum(), 1)


@pytest.fixture(scope="module")
def code() -> CSSCode:
    return _toric_code(3)


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_a_sampled_stream_decodes_through_the_reader_to_its_targets(
    code: CSSCode, tmp_path: Path, basis: Basis
) -> None:
    # Arrange
    context: WindowContext = build_window_context(code, _params(basis), NOISE)
    path = save_precomputed_dataset(
        context, "streams", ITEMS, tmp_path, seed=31, num_workers=1
    )
    streams = open_streams(path, context, 1, 1)
    decoder = AlgWindowDecoder(
        WindowConfig(CPU, commit_units=1, buffer_units=1), context
    )
    checked = _WidthChecked(decoder, streams.n_obs, streams.imprint_width)
    kinds = [streams.kind(w) for w in range(streams.num_windows)]
    # Act
    result = run_streams(
        [Entry("bp", checked, BATCH)],
        streams,
        range(len(streams)),  # type: ignore[arg-type]
    )
    # Assert
    assert kinds == [WindowKind.PROLOGUE, *[WindowKind.BODY] * 4, WindowKind.EPILOGUE]
    assert streams.n_obs == code.k == 2 and checked.calls > 0
    accepted, wrong = _score(result)
    assert accepted >= MIN_ACCEPTED, (accepted, wrong)
    assert wrong <= MAX_WRONG, (accepted, wrong)


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_a_sampled_full_shot_decodes_through_the_reader_to_its_targets(
    code: CSSCode, tmp_path: Path, basis: Basis
) -> None:
    # Arrange
    context: FullShotContext = build_full_shot_context(code, _params(basis), NOISE)
    path = save_precomputed_dataset(
        context.circuit, "shots", ITEMS, tmp_path, seed=32, num_workers=1
    )
    shots = open_shots(path, context)
    checked = _WidthChecked(
        AlgFullShotDecoder(CPU, context), context.circuit.num_observables, 0
    )
    # Act
    result = run_full_shot(
        [Entry("bp", checked, BATCH)],
        shots,
        range(len(shots)),  # type: ignore[arg-type]
    )
    # Assert
    assert result.target.shape == (ITEMS, code.k) and checked.calls > 0
    accepted, wrong = _score(result)
    assert accepted >= MIN_ACCEPTED, (accepted, wrong)
    assert wrong <= MAX_WRONG, (accepted, wrong)
