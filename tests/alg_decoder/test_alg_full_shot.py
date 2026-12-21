"""`AlgFullShotDecoder`: an alg config on whole shots of a QEC-Atom experiment."""

from __future__ import annotations

from dataclasses import replace

import local_configs
import numpy as np
import pytest
from problems import full_shot_context, lossless_noise, sample_inputs
from qec_atom.data import InputData

from alg_decoder import config
from alg_decoder.decoder import Decoder
from alg_decoder.full_shot import AlgFullShotDecoder
from decoder_eval.protocol import FullShotDecoder

RELIABLE = config.named("loss_reliable_first_2026_11")
CPU = config.cut(RELIABLE, ["BP_P0"])
SHOTS = 8


def _inputs(circuit: object, lossy: bool = True, seed: int = 0) -> InputData:
    det, lost = sample_inputs(circuit, SHOTS, seed)  # type: ignore[arg-type]
    return InputData(
        meas_lost=lost if lossy else None,
        det_values=det.astype(bool),
        det_dirty=None,
        info=[{} for _ in range(SHOTS)],
    )


def test_it_satisfies_the_full_shot_protocol_and_decodes_as_its_decoder() -> None:
    # Arrange
    ctx = full_shot_context("steane", rounds=6, period=2)
    dec = AlgFullShotDecoder(CPU, ctx)
    inputs = _inputs(ctx.circuit)
    # Act
    obs, accepted, seconds = dec.predict(inputs)
    # Assert
    assert isinstance(dec, FullShotDecoder)
    assert obs.shape == (SHOTS, ctx.circuit.num_observables) and obs.dtype == np.bool_
    assert accepted.shape == (SHOTS,) and accepted.dtype == np.bool_
    assert seconds > 0.0
    want = Decoder(CPU, dec.dem).decode(
        np.asarray(inputs.det_values, np.uint8), inputs.meas_lost
    )
    assert np.array_equal(obs, want.obs.astype(bool))
    assert np.array_equal(accepted, ~want.result.failed)


def test_the_acceptance_flag_is_the_decoder_s_unfailed_shots() -> None:
    # Arrange: one sweep at one iteration leaves some shots failed
    sweep = CPU.decoder.stages[0]
    knobs = replace(sweep.knobs, iters=1, variants=sweep.knobs.variants[:1])
    cfg = replace(
        CPU, decoder=replace(CPU.decoder, stages=(replace(sweep, knobs=knobs),))
    )
    ctx = full_shot_context("steane", rounds=6, period=2)
    dec = AlgFullShotDecoder(cfg, ctx)
    det, lost = sample_inputs(ctx.circuit, 32, 0, loss_rate=2e-2)
    inputs = InputData(
        meas_lost=lost, det_values=det.astype(bool), det_dirty=None, info=[{}] * 32
    )
    # Act
    _, accepted, _ = dec.predict(inputs)
    # Assert
    want = Decoder(cfg, dec.dem).decode(det, lost)
    assert accepted.any() and not accepted.all()
    assert np.array_equal(accepted, ~want.result.failed)


def test_a_lossless_experiment_ignores_absent_loss_flags() -> None:
    ctx = full_shot_context(
        "steane",
        rounds=4,
        gadget="standard",
        period=None,
        noise_params=lossless_noise(1e-3),
    )
    obs, accepted, _ = AlgFullShotDecoder(
        config.cut(local_configs.named("lossfree_items_2026_10_q3"), ["BP_P0"]), ctx
    ).predict(_inputs(ctx.circuit, lossy=False))
    assert obs.shape[0] == SHOTS and accepted.all()


def test_it_loads_and_unloads_idempotently_and_refuses_another_config() -> None:
    ctx = full_shot_context("steane", rounds=6, period=2)
    dec = AlgFullShotDecoder(CPU, ctx)
    assert not dec.is_loaded
    dec.load()
    dec.load()
    assert dec.is_loaded
    dec.unload()
    dec.unload()
    assert not dec.is_loaded
    with pytest.raises(TypeError, match="Config"):
        AlgFullShotDecoder("cfg", ctx)  # type: ignore[arg-type]


@pytest.mark.gpu
def test_unload_returns_the_device_memory(cupy: object) -> None:
    import cupy as cp

    ctx = full_shot_context("steane", rounds=6, period=2)
    dec = AlgFullShotDecoder(config.cut(RELIABLE, ["J1L", "BP_P0"]), ctx)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.used_bytes()
    first = dec.predict(_inputs(ctx.circuit))
    dec.unload()
    assert pool.used_bytes() == before
    again = dec.predict(_inputs(ctx.circuit))
    dec.unload()
    assert np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])
