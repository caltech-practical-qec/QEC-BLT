"""
`AlgWindowDecoder`: an alg config on a QEC-Atom stream's windows.

On the lossy Steane memory, one-bit teleportation every 2 rounds, 12 rounds
at 1 + 1 units: PROLOGUE, two BODY windows, EPILOGUE, decoded through the
10-round template (`problems.steane_window_context`). The decode is a CPU
stage unless a test says otherwise.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import pytest
from problems import sample_inputs, steane_window_context, template_plan
from qec_atom.data.window_data import WindowInputData, WindowKind

from alg_decoder import config
from alg_decoder.window import (
    ALL_KINDS,
    AlgWindowDecoder,
    WindowConfig,
    lookback_width,
    template_steps,
)
from decoder_eval.protocol import LookbackWindowInputData, WindowDecoder

#: the reliable-first loss config, whose stages most tests cut
RELIABLE = config.named("loss_reliable_first_2026_11")
#: one CPU stage
CPU = config.cut(RELIABLE, ["BP_P0"])
#: a GPU stage then a CPU stage
GPU_CPU = config.cut(RELIABLE, ["J1L", "BP_P0"])
#: the budget stack, whose throughput stages take device priors
BUDGET = config.named("loss_budget_stack_2026_11")
#: one `gpu_bp_split` stage
SPLIT = config.cut(BUDGET, ["S6_c62"])
SHOTS = 8


def _decoder(cfg: config.Config = CPU, **kw: object) -> AlgWindowDecoder:
    return AlgWindowDecoder(
        WindowConfig(cfg, commit_units=1, buffer_units=1, **kw),  # type: ignore[arg-type]
        steane_window_context(12),
    )


def _template_windows(
    dec: AlgWindowDecoder, seed: int = 0, shots: int = SHOTS
) -> dict[WindowKind, LookbackWindowInputData]:
    """Each kind's window of a sampled template stream, no imprint applied."""
    plan = dec.plan
    det, lost = sample_inputs(plan.circuit, shots, seed, loss_rate=2e-2)
    out = {}
    for kind, step in template_steps(plan).items():
        lo, _, hi = plan.layout.windows[step.t]
        d0, d1 = plan.layout.unit_detectors[lo], plan.layout.unit_detectors[hi]
        m0, m1 = plan.layout.unit_meas[lo], plan.layout.unit_meas[hi]
        out[kind] = LookbackWindowInputData(
            meas_lost=lost[:, m0:m1],
            det_values=det[:, d0:d1].astype(bool),
            det_dirty=None,
            info=[{} for _ in range(shots)],
            kind=kind,
            meas_lost_before=None if kind is WindowKind.PROLOGUE else lost[:, :m0],
        )
    return out


def test_a_window_config_refuses_bad_sizes_and_kinds() -> None:
    with pytest.raises(TypeError):
        WindowConfig("cfg", commit_units=1, buffer_units=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commit_units"):
        WindowConfig(CPU, commit_units=0, buffer_units=1)
    with pytest.raises(ValueError, match="kinds"):
        WindowConfig(CPU, commit_units=1, buffer_units=1, kinds=())
    with pytest.raises(TypeError, match="WindowConfig"):
        AlgWindowDecoder(CPU, steane_window_context(12))  # type: ignore[arg-type]


def test_it_satisfies_the_window_protocol_and_returns_its_shapes() -> None:
    # Arrange
    dec = _decoder()
    windows = _template_windows(dec)
    n_obs = dec.plan.num_observables
    # Act
    outs = {kind: dec.predict(w) for kind, w in windows.items()}
    # Assert
    assert isinstance(dec, WindowDecoder)
    width = dec.plan.spans[template_steps(dec.plan)[WindowKind.BODY].t][2]
    for kind, (obs, nxt, accepted, seconds) in outs.items():
        assert obs.shape == (SHOTS, n_obs) and obs.dtype == np.bool_
        assert accepted.shape == (SHOTS,) and accepted.dtype == np.bool_
        assert nxt.dtype == np.bool_ and seconds > 0.0
        if kind is WindowKind.EPILOGUE:
            assert nxt.shape == (SHOTS, 0)
        else:
            assert width is not None and nxt.shape == (SHOTS, width[1] - width[0])


def test_the_kinds_dispatch_to_their_template_windows() -> None:
    dec = _decoder()
    steps = template_steps(dec.plan)
    assert list(steps) == list(ALL_KINDS)
    assert [s.t for s in steps.values()] == [0, 1, 2]


def test_a_kind_it_does_not_decode_is_refused() -> None:
    dec = _decoder(kinds=(WindowKind.BODY,))
    windows = _template_windows(dec)
    dec.predict(windows[WindowKind.BODY])
    with pytest.raises(ValueError, match="prologue"):
        dec.predict(windows[WindowKind.PROLOGUE])


def test_the_lookback_is_the_measurements_the_first_unit_reads_back() -> None:
    dec = _decoder()
    steps = template_steps(dec.plan)
    body_span = dec.plan.spans[steps[WindowKind.BODY].t]
    lookback = dec.plan.layout.unit_meas[1] - body_span[1][0]
    assert lookback_width(dec.plan, steps[WindowKind.PROLOGUE]) == 0
    assert lookback_width(dec.plan, steps[WindowKind.BODY]) == lookback > 0
    assert lookback_width(dec.plan, steps[WindowKind.EPILOGUE]) > 0


@pytest.mark.parametrize("kind", [WindowKind.BODY, WindowKind.EPILOGUE])
def test_a_lossy_window_without_enough_lookback_is_refused(kind: WindowKind) -> None:
    # Arrange
    dec = _decoder()
    w = _template_windows(dec)[kind]
    width = lookback_width(dec.plan, template_steps(dec.plan)[kind])
    assert w.meas_lost_before is not None
    narrow = dataclasses.replace(w, meas_lost_before=w.meas_lost_before[:, : width - 1])
    plain = WindowInputData(
        meas_lost=w.meas_lost,
        det_values=w.det_values,
        det_dirty=None,
        info=w.info,
        kind=kind,
    )
    # Act / Assert
    with pytest.raises(ValueError, match="meas_lost_before"):
        dec.predict(narrow)
    with pytest.raises(ValueError, match="meas_lost_before"):
        dec.predict(plain)


@pytest.mark.parametrize("kind", [WindowKind.BODY, WindowKind.EPILOGUE])
def test_the_trailing_lookback_flags_lead_the_window_s_loss_span(
    kind: WindowKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    import alg_decoder.window as W

    dec = _decoder()
    w = _template_windows(dec)[kind]
    width = lookback_width(dec.plan, template_steps(dec.plan)[kind])
    seen: list[npt.NDArray[np.bool_]] = []
    real = W.window_batch

    def spy(plan, step, det, lost, **kw):  # type: ignore[no-untyped-def]
        seen.append(np.asarray(lost))
        return real(plan, step, det, lost, **kw)

    monkeypatch.setattr(W, "window_batch", spy)
    # Act
    dec.predict(w)
    # Assert
    assert w.meas_lost_before is not None
    (span,) = seen
    assert np.array_equal(span[:, :width], w.meas_lost_before[:, -width:])
    assert np.array_equal(span[:, width:], w.meas_lost)


def test_the_acceptance_flag_is_the_cascade_s_unfailed_shots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: one sweep at one iteration leaves some shots failed
    import alg_decoder.window as W

    sweep = CPU.decoder.stages[0]
    knobs = dataclasses.replace(sweep.knobs, iters=1, variants=sweep.knobs.variants[:1])
    stages = (dataclasses.replace(sweep, knobs=knobs),)
    dec = _decoder(
        dataclasses.replace(
            CPU, decoder=dataclasses.replace(CPU.decoder, stages=stages)
        )
    )
    seen: list[npt.NDArray[np.bool_]] = []
    real = W.decode_window

    def spy(*args, **kw):  # type: ignore[no-untyped-def]
        out = real(*args, **kw)
        seen.append(np.asarray(out[2].failed, bool))
        return out

    monkeypatch.setattr(W, "decode_window", spy)
    # Act
    accepted = [dec.predict(w)[2] for w in _template_windows(dec, shots=32).values()]
    # Assert
    flags = np.concatenate(accepted)
    assert flags.any() and not flags.all()
    for acc, failed in zip(accepted, seen, strict=True):
        assert np.array_equal(acc, ~failed)


def test_a_row_decodes_the_same_beside_any_other_rows() -> None:
    # Arrange
    dec = _decoder()
    w = _template_windows(dec, shots=16)[WindowKind.BODY]
    perm = np.random.default_rng(1).permutation(16)

    def rows(x: npt.NDArray[np.bool_] | None) -> npt.NDArray[np.bool_] | None:
        return None if x is None else x[perm]

    shuffled = dataclasses.replace(
        w,
        det_values=rows(w.det_values),
        meas_lost=rows(w.meas_lost),
        meas_lost_before=rows(w.meas_lost_before),
    )
    # Act
    a, b = dec.predict(w), dec.predict(shuffled)
    # Assert
    for x, y in zip(a[:3], b[:3], strict=True):
        assert np.array_equal(x[perm], y)


def test_an_imprint_is_applied_to_the_leading_detectors() -> None:
    dec = _decoder()
    w = _template_windows(dec)[WindowKind.BODY]
    det = np.asarray(w.det_values, dtype=bool)
    a, b = dec.plan.spans[0][2] or (0, 0)
    assert b > a  # the width the PROLOGUE window's next imprint has
    flip = np.random.default_rng(5).random((SHOTS, b - a)) < 0.3
    flip[np.arange(b - a) % SHOTS, np.arange(b - a)] = True  # every column set
    padded = np.pad(flip, ((0, 0), (0, det.shape[1] - flip.shape[1])))
    applied = dataclasses.replace(w, det_values=det ^ padded)
    imprinted = dataclasses.replace(w, imprint=flip)
    for x, y in zip(dec.predict(applied)[:3], dec.predict(imprinted)[:3], strict=True):
        assert np.array_equal(x, y)


def test_an_imprint_is_applied_as_qec_atom_applies_it() -> None:
    """
    A window with a full-width imprint decodes as QEC-Atom's `apply_imprint`
    window.
    """
    from qec_atom.simulation.stream_sampler.imprint import apply_imprint

    dec = _decoder()
    w = _template_windows(dec)[WindowKind.BODY]
    a, b = dec.plan.spans[0][2] or (0, 0)
    assert b > a  # the width the PROLOGUE window's next imprint has
    imprint = np.random.default_rng(4).random((SHOTS, b - a)) < 0.3
    imprint[np.arange(b - a) % SHOTS, np.arange(b - a)] = True  # every column set
    imprinted = dataclasses.replace(w, imprint=imprint)
    applied = apply_imprint(w, imprint)
    for x, y in zip(dec.predict(applied)[:3], dec.predict(imprinted)[:3], strict=True):
        assert np.array_equal(x, y)


def test_a_cpu_config_loads_and_unloads_idempotently() -> None:
    dec = _decoder()
    assert not dec.is_loaded
    dec.load()
    dec.load()
    assert dec.is_loaded
    dec.unload()
    dec.unload()
    assert not dec.is_loaded
    dec.predict(_template_windows(dec)[WindowKind.PROLOGUE])
    assert dec.is_loaded


def test_decoders_of_one_context_share_one_plan() -> None:
    ctx = steane_window_context(12)
    a = AlgWindowDecoder(WindowConfig(CPU, commit_units=1, buffer_units=1), ctx)
    b = AlgWindowDecoder(WindowConfig(RELIABLE, commit_units=1, buffer_units=1), ctx)
    assert a.plan is b.plan is template_plan(ctx, commit_units=1, buffer_units=1)


@pytest.mark.gpu
def test_unload_returns_the_device_memory_and_a_reload_decodes_the_same(
    cupy: object,
) -> None:
    import cupy as cp

    # Arrange
    dec = _decoder(GPU_CPU)
    windows = _template_windows(dec, shots=32)
    pool = cp.get_default_memory_pool()
    cp.get_default_memory_pool().free_all_blocks()
    before = pool.used_bytes()
    # Act
    first = [dec.predict(w)[:3] for w in windows.values()]
    held = pool.used_bytes()
    dec.unload()
    after = pool.used_bytes()
    again = [dec.predict(w)[:3] for w in windows.values()]
    dec.unload()
    # Assert
    assert held > before
    assert after == before and pool.total_bytes() == pool.used_bytes()
    for x, y in zip(first, again, strict=True):
        for a, b in zip(x, y, strict=True):
            assert np.array_equal(a, b)


def _spy_priors(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record, per batch `window_inputs` builds, whether its priors are on the card."""
    import alg_decoder.window as W
    from alg_decoder.gpu.stage import on_device

    seen: list[bool] = []
    real = W.window_inputs

    def spy(*args, **kw):  # type: ignore[no-untyped-def]
        kind, batch = real(*args, **kw)
        seen.append(on_device(batch.channel_llr))
        return kind, batch

    monkeypatch.setattr(W, "window_inputs", spy)
    return seen


@pytest.mark.gpu
def test_a_decoder_takes_device_priors_only_when_every_stage_does(
    cupy: object,
) -> None:
    from alg_decoder.decoder import Decoder

    kind_ctx = _decoder(SPLIT).plan.kind_ctxs[0]

    def takes(cfg: config.Config) -> bool:
        return Decoder(cfg, kind_ctx).takes_device_priors

    assert takes(SPLIT)
    assert takes(config.cut(BUDGET, ["X_T28_c224"]))  # a gpu_bp, full merge
    assert takes(config.cut(BUDGET, ["S6n_c54", "S6_c62"]))
    assert not takes(config.cut(BUDGET, ["S6_c62", "M_RS_c70"]))  # a relay
    assert not takes(GPU_CPU)  # a CPU stage
    assert not takes(CPU)


@pytest.mark.gpu
def test_a_split_window_decoder_decodes_alike_with_device_priors(
    cupy: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alg_decoder.decoder import Decoder

    # Arrange
    seen = _spy_priors(monkeypatch)
    card_dec = _decoder(SPLIT)
    windows = _template_windows(card_dec, shots=32)
    # Act
    card = [card_dec.predict(w)[:3] for w in windows.values()]
    monkeypatch.setattr(Decoder, "takes_device_priors", property(lambda _: False))
    host = [_decoder(SPLIT).predict(w)[:3] for w in windows.values()]
    # Assert
    assert seen == [True] * len(windows) + [False] * len(windows)
    for x, y in zip(card, host, strict=True):
        for a, b in zip(x, y, strict=True):
            assert np.array_equal(a, b)
    assert any(acc.any() for _, _, acc in card)


@pytest.mark.gpu
@pytest.mark.parametrize("stages", [["J1L", "BP_P0"], ["S6_c62", "M_RS_c70"]])
def test_a_cascade_with_a_cpu_or_relay_stage_keeps_its_priors_on_the_host(
    cupy: object, monkeypatch: pytest.MonkeyPatch, stages: list[str]
) -> None:
    cfg = config.cut(RELIABLE if stages[0] == "J1L" else BUDGET, stages)
    seen = _spy_priors(monkeypatch)
    dec = _decoder(cfg)
    obs, _, accepted, _ = dec.predict(_template_windows(dec)[WindowKind.BODY])
    assert seen == [False]
    assert obs.shape[0] == accepted.shape[0] == SHOTS


@pytest.mark.gpu
def test_a_split_decoder_s_device_rows_go_with_unload_and_a_reload_decodes_the_same(
    cupy: object,
) -> None:
    import cupy as cp

    # Arrange
    dec = _decoder(SPLIT)
    windows = _template_windows(dec, shots=32)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.used_bytes()
    # Act
    first = [dec.predict(w)[:3] for w in windows.values()]
    dec.unload()
    after = pool.used_bytes()
    dec.load()
    dec.load()
    again = [dec.predict(w)[:3] for w in windows.values()]
    dec.unload()
    # Assert
    assert after == before and pool.total_bytes() == pool.used_bytes()
    for x, y in zip(first, again, strict=True):
        for a, b in zip(x, y, strict=True):
            assert np.array_equal(a, b)


def test_a_cpu_and_ip_config_decodes_a_window() -> None:
    pytest.importorskip("gurobipy")
    from legacy_specs import config_of, cpu, cpu_loss_policy

    specs = cpu(cpu_loss_policy(1.0), threads=1)[:1] + [
        {"kind": "ip", "name": "ip", "knobs": {"time_limit": 30.0, "threads": 1}}
    ]
    dec = _decoder(config_of(specs, blend_alpha=1.0))
    obs, _, accepted, _ = dec.predict(_template_windows(dec, shots=4)[WindowKind.BODY])
    assert obs.shape[0] == 4 and accepted.all()
