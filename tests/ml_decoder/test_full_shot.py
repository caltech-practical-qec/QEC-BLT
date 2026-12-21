"""MLFullShotDecoder: the FullShotDecoder contract on tiny lossy memories."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from ml_fixtures import (
    MULTI_BLOCK_CODE,
    TINY,
    code_path,
    full_shot_checkpoint,
    full_shot_config,
    full_shot_context,
    random_fixing,
    shot_inputs,
    walk_fixing,
)
from qec_atom.codes import CSSCode
from qec_atom.data.data_classes import RecordConvention

from decoder_eval.protocol import FullShotDecoder
from ml_decoder.config import RuntimeSettings
from ml_decoder.full_shot import MLFullShotDecoder
from ml_decoder.gauge_fixing import ReadoutGaugeFixing
from ml_decoder.models.common.features import FeatureGather
from ml_decoder.models.common.lp_structure.code_layout import (
    LPCodeView,
    load_lp_arrays,
)
from ml_decoder.models.common.lp_structure.memory_layout import (
    MemoryLayout,
)
from ml_decoder.models.common.tokenizer import LPTokenizer


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "Z", 4, 2)
    checkpoint = full_shot_checkpoint(path, context, tmp_path_factory.mktemp("ckpt"))
    return path, context, checkpoint


def test_predict_returns_bool_observables_acceptance_and_a_time(setup):
    path, context, checkpoint = setup
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)

    obs, accepted, seconds = decoder.predict(shot_inputs(context, 6))

    assert isinstance(decoder, FullShotDecoder)
    assert obs.dtype == np.bool_
    assert obs.shape == (6, context.circuit.num_observables)
    assert accepted.dtype == np.bool_ and accepted.shape == (6,)
    assert isinstance(seconds, float) and seconds > 0.0


def test_predictions_do_not_depend_on_the_batch(setup):
    path, context, checkpoint = setup
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)
    inputs = shot_inputs(context, 8, seed=1)

    whole, _, _ = decoder.predict(inputs)
    halves = [decoder.predict(inputs[s])[0] for s in (slice(0, 4), slice(4, 8))]

    assert np.array_equal(whole, np.concatenate(halves))


def test_the_logical_flip_is_the_sign_of_the_models_logits_on_every_flag(setup):
    # Arrange: shots with many dirty detectors, and the features gathered by a
    # tokenizer built here from the circuit
    path, context, checkpoint = setup
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)
    inputs = shot_inputs(context, 64, seed=6)
    dirty_rng = np.random.default_rng(6)
    inputs = dataclasses.replace(
        inputs, det_dirty=dirty_rng.random(inputs.det_dirty.shape) < 0.3
    )
    lp = load_lp_arrays(path, context.code)
    view = LPCodeView.from_code(context.code, lp, MemoryLayout.from_context(context))
    tokenizer = LPTokenizer(view, context, lossless=False)
    gather = FeatureGather(tokenizer.source, tokenizer.feature_index)
    det, dirty, lost = (
        torch.from_numpy(np.asarray(array))
        for array in (inputs.det_values, inputs.det_dirty, inputs.meas_lost)
    )

    def flip(dirty_bits):
        with torch.no_grad():
            return (decoder._model(gather(det, dirty_bits, lost)) > 0).numpy()

    # Act
    obs, _, _ = decoder.predict(inputs)

    # Assert: the flags change the model's answer, and the decoder returns it
    assert not np.array_equal(flip(dirty), flip(torch.zeros_like(dirty)))
    assert np.array_equal(obs, flip(dirty))


def test_a_config_other_than_the_checkpoints_fails_the_load(setup):
    path, context, checkpoint = setup
    config = full_shot_config(path, checkpoint)
    wider = dataclasses.replace(config, model=dataclasses.replace(TINY, embed_dim=64))

    with pytest.raises(RuntimeError):
        MLFullShotDecoder(wider, context)
    with pytest.raises(RuntimeError):
        MLFullShotDecoder(dataclasses.replace(config, lossless=True), context)


def test_a_context_of_another_round_count_fails_the_load(setup):
    path, context, checkpoint = setup
    longer = full_shot_context(context.code, "Z", 6, 2)

    with pytest.raises(RuntimeError):
        MLFullShotDecoder(full_shot_config(path, checkpoint), longer)


def test_a_onebit_memory_decodes(tmp_path):
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "X", 4, 2, gadget="onebit")
    checkpoint = full_shot_checkpoint(path, context, tmp_path)
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)

    obs, _, _ = decoder.predict(shot_inputs(context, 3))

    assert obs.shape == (3, context.circuit.num_observables)


def _fixing(context, directory, **changes):
    circuit = context.circuit
    sizes = {
        "num_detectors": circuit.num_detectors,
        "num_measurements": circuit.num_measurements,
        **changes,
    }
    return random_fixing(directory / "fixing.npz", "full_shot", span=0, **sizes)


def test_a_gauge_fixed_decoder_decodes_the_fixed_shots(setup, tmp_path):
    path, context, _ = setup
    fixed_ckpt = full_shot_checkpoint(path, context, tmp_path, fix_readout_gauge=True)
    plain_ckpt = full_shot_checkpoint(path, context, tmp_path, fix_readout_gauge=False)
    fixing_path = _fixing(context, tmp_path)
    gauged = MLFullShotDecoder(
        dataclasses.replace(
            full_shot_config(path, fixed_ckpt), readout_gauge_fixing=str(fixing_path)
        ),
        context,
    )
    plain = MLFullShotDecoder(full_shot_config(path, plain_ckpt), context)
    inputs = shot_inputs(context, 16, seed=4)
    fixed, _ = walk_fixing(
        ReadoutGaugeFixing.load(fixing_path),
        np.asarray(inputs.det_values),
        np.asarray(inputs.meas_lost),
        1,
        RecordConvention(inputs.convention) is RecordConvention.RAW,
    )

    obs, _, _ = gauged.predict(inputs)
    expected, _, _ = plain.predict(dataclasses.replace(inputs, det_values=fixed))

    assert not np.array_equal(fixed, inputs.det_values)
    assert np.array_equal(obs, expected)


def test_a_checkpoint_of_the_other_gauge_setting_is_refused(setup, tmp_path):
    path, context, _ = setup
    fixed_ckpt = full_shot_checkpoint(path, context, tmp_path, fix_readout_gauge=True)
    config = dataclasses.replace(
        full_shot_config(path, setup[2]),
        readout_gauge_fixing=str(_fixing(context, tmp_path)),
    )

    with pytest.raises(ValueError, match="fix_readout_gauge=True"):
        MLFullShotDecoder(full_shot_config(path, fixed_ckpt), context)
    with pytest.raises(ValueError, match="fix_readout_gauge=False"):
        MLFullShotDecoder(config, context)


def test_a_fixing_of_another_circuit_is_refused(setup, tmp_path):
    path, context, _ = setup
    fixed_ckpt = full_shot_checkpoint(path, context, tmp_path, fix_readout_gauge=True)
    other = _fixing(context, tmp_path, num_detectors=context.circuit.num_detectors + 1)
    config = dataclasses.replace(
        full_shot_config(path, fixed_ckpt), readout_gauge_fixing=str(other)
    )

    with pytest.raises(ValueError, match="not the full-shot fixing"):
        MLFullShotDecoder(config, context)


@pytest.mark.parametrize(
    ("field", "extra"),
    [("det_values", 1), ("det_dirty", -1), ("meas_lost", 1)],
)
def test_a_shot_of_another_width_is_refused(setup, field, extra):
    path, context, checkpoint = setup
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)
    inputs = shot_inputs(context, 2)
    array = np.asarray(getattr(inputs, field))
    wrong = np.zeros((2, array.shape[1] + extra), dtype=bool)

    with pytest.raises(ValueError, match=field):
        decoder.predict(dataclasses.replace(inputs, **{field: wrong}))


def test_an_empty_batch_returns_an_empty_decode(setup):
    path, context, checkpoint = setup
    decoder = MLFullShotDecoder(full_shot_config(path, checkpoint), context)

    obs, accepted, _ = decoder.predict(shot_inputs(context, 0))

    assert obs.dtype == np.bool_
    assert obs.shape == (0, context.circuit.num_observables)
    assert accepted.dtype == np.bool_ and accepted.shape == (0,)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_cuda_graph_mode_decodes_as_the_compiled_function(setup):
    path, context, checkpoint = setup
    compiled, replayed = (
        MLFullShotDecoder(
            dataclasses.replace(
                full_shot_config(path, checkpoint),
                runtime=RuntimeSettings("cuda", False, mode),
            ),
            context,
        )
        for mode in ("default", "cuda-graph")
    )

    for seed, n_shots in enumerate([4, 4, 6, 4]):
        inputs = shot_inputs(context, n_shots, seed=seed)

        got, want = replayed.predict(inputs), compiled.predict(inputs)

        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
