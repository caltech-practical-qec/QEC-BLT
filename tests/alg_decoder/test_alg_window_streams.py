"""
`AlgWindowDecoder` over whole streams, window after window, imprint handed on.

- It decodes every window of a longer circuit as the circuit's own plan does
  (`problems.PlanDecoder`): the template window of a kind is the circuit's
  window of that kind.
- With the cascade replaced by random commits, each window is handed the
  residual of every earlier commit and the stream flips the observables of
  everything committed, each mechanism once: the residual loop computed from
  the DEM's H and L.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from problems import (
    PlanDecoder,
    circuit_plan,
    sample_inputs,
    steane_window_context,
    window_context,
)
from qec_atom.data.window_data import WindowKind

from alg_decoder import config
from alg_decoder.decoder import Decoder
from alg_decoder.dem_tools.windows.plan import WindowPlan
from alg_decoder.window import AlgWindowDecoder, WindowConfig
from decoder_eval.protocol import LookbackWindowInputData

if TYPE_CHECKING:
    from qec_atom.experiment import WindowContext

    from alg_decoder.protocol import ShotBatch

RELIABLE = config.named("loss_reliable_first_2026_11")
CPU = config.cut(RELIABLE, ["BP_P0"])
#: (obs, next imprint, accepted) of one window
Out = tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]


def _kind(i: int, n: int) -> WindowKind:
    if i == 0:
        return WindowKind.PROLOGUE
    return WindowKind.EPILOGUE if i == n - 1 else WindowKind.BODY


#: what a reference decoder returns for a window: obs, next imprint, failed
Ref = tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8] | None, npt.NDArray[np.bool_]]
#: a reference decoder's `predict_window(i, rows, loss flags)`
Predict = Callable[[int, npt.NDArray[np.uint8], npt.NDArray[np.bool_]], Ref]


def _windows(
    plan: WindowPlan, det: npt.NDArray[np.uint8], lost: npt.NDArray[np.bool_]
) -> Iterator[LookbackWindowInputData]:
    """The QEC-Atom records of a plan's windows, with their lookback flags."""
    lay, n = plan.layout, len(plan.layout.windows)
    for i, (lo, _, hi) in enumerate(lay.windows):
        kind = _kind(i, n)
        d0, d1 = lay.unit_detectors[lo], lay.unit_detectors[hi]
        m0, m1 = lay.unit_meas[lo], lay.unit_meas[hi]
        assert (d0, d1) == plan.spans[i][0]
        before = None if kind is WindowKind.PROLOGUE else lost[:, :m0]
        yield LookbackWindowInputData(
            meas_lost=lost[:, m0:m1],
            det_values=det[:, d0:d1].astype(bool),
            det_dirty=None,
            info=[{} for _ in range(det.shape[0])],
            kind=kind,
            meas_lost_before=before,
        )


def _adapter_stream(
    dec: AlgWindowDecoder,
    plan: WindowPlan,
    det: npt.NDArray[np.uint8],
    lost: npt.NDArray[np.bool_],
) -> list[Out]:
    """The adapter on every window of `plan`'s circuit, imprint handed on."""
    outs: list[Out] = []
    imprint = None
    for w in _windows(plan, det, lost):
        obs, nxt, acc, _ = dec.predict(dataclasses.replace(w, imprint=imprint))
        outs.append((obs, nxt, acc))
        imprint = nxt
    return outs


def _reference_stream(
    predict: Predict,
    plan: WindowPlan,
    det: npt.NDArray[np.uint8],
    lost: npt.NDArray[np.bool_],
) -> list[Out]:
    """A circuit decoder's `predict_window` on every window, imprint applied."""
    outs: list[Out] = []
    imprint = None
    for i, spec in enumerate(plan.window_specs()):
        rows = det[:, spec.det[0] : spec.det[1]].copy()
        if imprint is not None:
            rows[:, : imprint.shape[1]] ^= imprint
        obs, nxt, failed = predict(i, rows, lost[:, spec.meas[0] : spec.meas[1]])
        nxt_bits = np.zeros((det.shape[0], 0), bool) if nxt is None else nxt
        outs.append((obs.astype(bool), nxt_bits.astype(bool), ~failed))
        imprint = nxt
    return outs


def _assert_same(a: list[Out], b: list[Out]) -> None:
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for u, v in zip(x, y, strict=True):
            assert np.array_equal(u, v), f"window {i}"


def _plan_stream_matches(
    context: WindowContext, cfg: config.Config, commit: int, buffer: int
) -> None:
    plan = circuit_plan(context, commit_units=commit, buffer_units=buffer)
    ref = PlanDecoder(plan, cfg)
    window_cfg = WindowConfig(cfg, commit_units=commit, buffer_units=buffer)
    dec = AlgWindowDecoder(window_cfg, context)
    det, lost = sample_inputs(plan.circuit, 16, seed=5, loss_rate=1e-2)

    def predict(
        i: int, rows: npt.NDArray[np.uint8], meas: npt.NDArray[np.bool_]
    ) -> Ref:
        obs, nxt, res = ref.predict_window(i, rows, meas)
        return obs, nxt, res.failed

    assert len(plan.windows) > len(dec.plan.windows)
    want = _reference_stream(predict, plan, det, lost)
    _assert_same(_adapter_stream(dec, plan, det, lost), want)
    dec.unload()


def test_a_template_window_decodes_as_the_long_circuit_s_window() -> None:
    _plan_stream_matches(steane_window_context(16), CPU, 1, 1)


@pytest.mark.slow
@pytest.mark.gpu
def test_a_gross_template_window_decodes_as_the_long_circuit_s_window(
    cupy: object,
) -> None:
    """One-bit-4 at 3+3: the 40-round template against 52 rounds (3 BODY windows)."""
    _plan_stream_matches(
        window_context("gross_144_12_12", rounds=52),
        config.cut(RELIABLE, ["J1L"]),
        3,
        3,
    )


class _RandomCommits:
    """A stand-in cascade: random corrections, recorded with what it was handed."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.seen: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.int32]]] = []

    def __call__(self, batch: ShotBatch) -> types.SimpleNamespace:
        det = batch.det_values
        n_mech = batch.channel_llr.shape[1]
        xi = (self.rng.random((det.shape[0], n_mech)) < 0.05).astype(np.int32)
        self.seen.append((det.copy(), xi))
        failed = np.zeros(det.shape[0], bool)
        return types.SimpleNamespace(corrections=xi, failed=failed, entries=None)


def test_each_window_decodes_the_residual_of_every_earlier_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    dec = AlgWindowDecoder(
        WindowConfig(CPU, commit_units=1, buffer_units=1), steane_window_context(10)
    )
    plan = dec.plan
    stub = _RandomCommits(seed=7)
    monkeypatch.setattr(Decoder, "decode_batch", lambda _self, batch: stub(batch))
    det, lost = sample_inputs(plan.circuit, 8, seed=3, loss_rate=2e-2)
    # Act
    outs = _adapter_stream(dec, plan, det, lost)
    # Assert
    H = plan.ctx.H_csr.astype(np.int64)
    committed = np.zeros((det.shape[0], plan.ctx.num_mech), dtype=np.int64)
    times = np.zeros(plan.ctx.num_mech, dtype=np.int64)
    flips = np.zeros((det.shape[0], plan.num_observables), dtype=bool)
    for t, ((rows, xi), (obs, _, _)) in enumerate(zip(stub.seen, outs, strict=True)):
        g, km = plan.graphs[t], plan.kind_maps[t]
        residual = (det.astype(np.int64) + (H @ committed.T).T) % 2
        assert np.array_equal(rows, residual[:, g.rows]), f"window {t}"
        local = np.zeros((det.shape[0], g.mechs.size), dtype=np.int64)
        local[:, km.perm] = xi
        mine = np.isin(g.mechs, g.commit_mechs)
        committed[:, g.mechs[mine]] ^= local[:, mine]
        times[g.mechs[mine]] += 1
        flips ^= obs
    assert times.min() == times.max() == 1
    want = (plan.ctx.L_csr.astype(np.int64) @ committed.T).T % 2
    assert np.array_equal(flips, want.astype(bool)) and flips.any()
