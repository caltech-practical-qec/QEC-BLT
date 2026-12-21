"""
`AlgWindowDecoder` returns the same bits for a row at every launch width, the
row independence `decoder_eval.cascade.Entry.widths` relies on.
"""

from __future__ import annotations

import dataclasses

import local_configs
import numpy as np
import pytest
from problems import circuit_plan, sample_inputs, window_context
from qec_atom.data import InputData

from alg_decoder import config
from alg_decoder.window import AlgWindowDecoder, WindowConfig
from decoder_eval.cascade import _pad
from decoder_eval.protocol import LookbackWindowInputData

PASSES = local_configs.named("loss_staircase_passes_2026_11")
ROWS, NARROW, WIDE = 16, 16, 64
UNITS = 3


def _window(
    det: np.ndarray, lost: np.ndarray, lay: object, i: int, kind: object
) -> LookbackWindowInputData:
    lo, _, hi = lay.windows[i]  # type: ignore[attr-defined]
    d0, d1 = lay.unit_detectors[lo], lay.unit_detectors[hi]  # type: ignore[attr-defined]
    m0, m1 = lay.unit_meas[lo], lay.unit_meas[hi]  # type: ignore[attr-defined]
    return LookbackWindowInputData(
        meas_lost=lost[:, m0:m1],
        det_values=det[:, d0:d1].astype(bool),
        det_dirty=None,
        info=[{} for _ in range(det.shape[0])],
        kind=kind,  # type: ignore[arg-type]
        meas_lost_before=None if i == 0 else lost[:, :m0],
    )


def _at(dec: AlgWindowDecoder, inputs: InputData, width: int) -> tuple[np.ndarray, ...]:
    obs, nxt, acc, _ = dec.predict(_pad(inputs, width))  # type: ignore[arg-type]
    return tuple(np.asarray(a)[:ROWS] for a in (obs, nxt, acc))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("stage", ["T56a", "R20S2L"])
def test_a_row_decodes_the_same_at_two_launch_widths(cupy: object, stage: str) -> None:
    # Arrange: a prologue and the body window after it, on gross 144 one-bit-4 at 3+3
    from qec_atom.data.window_data import WindowKind

    context = window_context("gross_144_12_12", rounds=52)
    plan = circuit_plan(context, commit_units=UNITS, buffer_units=UNITS)
    cfg = WindowConfig(config.cut(PASSES, [stage]), UNITS, UNITS)
    dec = AlgWindowDecoder(cfg, context)
    dec.load()
    det, lost = sample_inputs(plan.circuit, ROWS, seed=11, loss_rate=1e-2)
    prologue = _window(det, lost, plan.layout, 0, WindowKind.PROLOGUE)
    try:
        # Act
        first = {w: _at(dec, prologue, w) for w in (NARROW, WIDE)}
        body = dataclasses.replace(
            _window(det, lost, plan.layout, 1, WindowKind.BODY),
            imprint=first[NARROW][1],
        )
        second = {w: _at(dec, body, w) for w in (NARROW, WIDE)}
    finally:
        dec.unload()
    # Assert
    for got in (first, second):
        for narrow, wide in zip(got[NARROW], got[WIDE], strict=True):
            assert np.array_equal(narrow, wide)
    assert first[NARROW][0].shape[0] == ROWS
