"""MLWindowDecoder: the WindowDecoder contract, the imprint and the imprint OSD."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from ml_fixtures import (
    MULTI_BLOCK_CODE,
    body_window,
    code_path,
    full_shot_context,
    joint_window_config,
    random_fixing,
    walk_fixing,
    window_checkpoint,
    window_config,
    window_context,
)
from qec_atom.codes import CSSCode
from qec_atom.data import InputData
from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.window_data import WindowKind
from qec_atom.simulation.stream_sampler.imprint import apply_imprint

from decoder_eval.protocol import WindowDecoder
from ml_decoder.config import RuntimeSettings
from ml_decoder.gauge_fixing import ReadoutGaugeFixing
from ml_decoder.models.common.features import FeatureGather
from ml_decoder.models.common.lp_structure.code_layout import (
    LPCodeView,
    load_lp_arrays,
)
from ml_decoder.models.common.lp_structure.memory_layout import (
    MemoryLayout,
)
from ml_decoder.models.common.window.metacheck import (
    imprint_metacheck_basis,
)
from ml_decoder.models.common.window.tokenizer import WindowLPTokenizer
from ml_decoder.window import MLWindowDecoder


def _decoder(
    name,
    tele_period,
    tmp_path,
    rounds=8,
    fix_readout_gauge=None,
    joint=False,
    **changes,
):
    path = code_path(name)
    template = full_shot_context(CSSCode.load(path), "Z", rounds, tele_period)
    context = window_context(template, 40)
    make_config = joint_window_config if joint else window_config
    config = make_config(path, path, **changes)
    checkpoint = window_checkpoint(config, context, tmp_path, fix_readout_gauge)
    config = make_config(path, checkpoint, **changes)
    return MLWindowDecoder(config, context)


@pytest.fixture(scope="module")
def multi_block_decoder(tmp_path_factory):
    return _decoder(MULTI_BLOCK_CODE, 2, tmp_path_factory.mktemp("ckpt"))


@pytest.fixture(scope="module")
def joint_multi_block_decoder(tmp_path_factory):
    return _decoder(MULTI_BLOCK_CODE, 2, tmp_path_factory.mktemp("joint"), joint=True)


@pytest.mark.parametrize("which", ["multi_block_decoder", "joint_multi_block_decoder"])
def test_predict_returns_observables_an_imprint_acceptance_and_a_time(which, request):
    decoder = request.getfixturevalue(which)
    tokenizer = decoder._tokenizer

    obs, next_imprint, accepted, seconds = decoder.predict(body_window(decoder, 5))

    assert isinstance(decoder, WindowDecoder)
    assert obs.dtype == np.bool_ and obs.shape == (5, tokenizer.tokens.num_observables)
    assert next_imprint.dtype == np.bool_
    assert next_imprint.shape == (5, tokenizer.imprint_width)
    assert accepted.dtype == np.bool_ and accepted.shape == (5,)
    assert isinstance(seconds, float) and seconds > 0.0


def test_the_flip_and_the_next_imprint_are_the_signs_of_the_models_logits(
    multi_block_decoder,
):
    # Arrange: windows with many dirty detectors, and the features gathered by a
    # tokenizer built here from the stream's units; the multi-block code's body unit
    # has no metachecks, so the next imprint is the thresholded imprint logits
    path = code_path(MULTI_BLOCK_CODE)
    context = window_context(full_shot_context(CSSCode.load(path), "Z", 8, 2), 40)
    config = window_config(path, path)
    lp = load_lp_arrays(path, context.code)
    view = LPCodeView.from_code(context.code, lp, MemoryLayout.from_context(context))
    tokenizer = WindowLPTokenizer(
        view,
        context,
        config.commit_units,
        config.buffer_units,
        config.window_span,
        config.lossless,
    )
    gather = FeatureGather(tokenizer.source, tokenizer.feature_index)
    raw = body_window(multi_block_decoder, 64, seed=9)
    dirty_rng = np.random.default_rng(9)
    raw = dataclasses.replace(
        raw, det_dirty=dirty_rng.random(raw.det_dirty.shape) < 0.3
    )
    window = apply_imprint(raw, raw.imprint)
    det, dirty, lost = (
        torch.from_numpy(np.asarray(array))
        for array in (window.det_values, window.det_dirty, window.meas_lost)
    )
    model = multi_block_decoder._model

    def decode(dirty_bits):
        with torch.no_grad():
            features = gather(det, dirty_bits, lost)
            next_imprint = model.imprint_stage(features) > 0
            obs = model.obs_stage(features, next_imprint) > 0
        return obs.numpy(), next_imprint.numpy()

    # Act
    obs, next_imprint, _, _ = multi_block_decoder.predict(raw)

    # Assert: the flags change the models' answer, and the decoder returns it
    expected_obs, expected_imprint = decode(dirty)
    clean_obs, clean_imprint = decode(torch.zeros_like(dirty))
    assert multi_block_decoder._repair is None
    assert not np.array_equal(expected_obs, clean_obs)
    assert not np.array_equal(expected_imprint, clean_imprint)
    assert np.array_equal(obs, expected_obs)
    assert np.array_equal(next_imprint, expected_imprint)


def test_the_observable_model_reads_no_buffer_detector_given_the_imprint(
    multi_block_decoder,
):
    # Arrange: the same windows with every buffer detector, or every commit-region
    # detector, flipped; the dirty flags and the imprint stay
    tokenizer = multi_block_decoder._tokenizer
    window = body_window(multi_block_decoder, 32, seed=10, imprint=False)
    det, dirty, lost = (
        torch.from_numpy(np.asarray(array))
        for array in (window.det_values, window.det_dirty, window.meas_lost)
    )
    commit = torch.arange(det.shape[1]) < tokenizer.commit_units * (
        tokenizer.num_det_unit
    )
    imprint = torch.from_numpy(np.asarray(body_window(multi_block_decoder, 32).imprint))
    model, gather = multi_block_decoder._model, multi_block_decoder._features

    def obs_logits(flipped):
        with torch.no_grad():
            return model.obs_stage(gather(det ^ flipped, dirty, lost), imprint)

    # Act
    plain = obs_logits(torch.zeros_like(commit))
    buffer_flipped = obs_logits(~commit)
    commit_flipped = obs_logits(commit)

    # Assert
    assert torch.equal(buffer_flipped, plain)
    assert not torch.equal(commit_flipped, plain)


@pytest.mark.slow
def test_the_joint_imprint_osd_leaves_the_logical_flip_alone(tmp_path):
    gross = ("gross_144_12_12.npz", 4, tmp_path)
    repaired = _decoder(*gross, rounds=24, joint=True, osd_order=4)
    plain = _decoder(*gross, rounds=24, joint=True, imprint_osd=False)
    window = body_window(repaired, 16, seed=7)

    obs, imprint, _, _ = repaired.predict(window)
    expected_obs, unrepaired, _, _ = plain.predict(window)

    assert repaired._repair is not None
    assert not np.array_equal(imprint, unrepaired)
    assert np.array_equal(obs, expected_obs)


@pytest.mark.slow
def test_the_observable_model_reads_the_repaired_imprint(tmp_path, monkeypatch):
    # Arrange: a spy on the conditioned model's observable stage
    gross = ("gross_144_12_12.npz", 4, tmp_path)
    repaired = _decoder(*gross, rounds=24, osd_order=4)
    plain = _decoder(*gross, rounds=24, imprint_osd=False)
    window = body_window(repaired, 16, seed=7)
    model = repaired._model
    obs_stage = model.obs_stage
    read = []

    def spy(features, imprint):
        read.append(imprint.numpy().copy())
        return obs_stage(features, imprint)

    monkeypatch.setattr(model, "obs_stage", spy)
    # Act
    _, imprint, _, _ = repaired.predict(window)
    _, unrepaired, _, _ = plain.predict(window)
    # Assert: the rows the OSD changed reach the observable model changed
    assert repaired._repair is not None
    assert not np.array_equal(imprint, unrepaired)
    assert len(read) == 1 and np.array_equal(read[0], imprint)


def test_the_incoming_imprint_is_applied_before_decoding(multi_block_decoder):
    window = body_window(multi_block_decoder, 6, seed=2)
    applied = apply_imprint(window, window.imprint)

    obs, imprint, _, _ = multi_block_decoder.predict(window)
    obs_applied, imprint_applied, _, _ = multi_block_decoder.predict(applied)

    assert np.array_equal(obs, obs_applied)
    assert np.array_equal(imprint, imprint_applied)


def test_a_boundary_window_is_refused(multi_block_decoder):
    window = body_window(
        multi_block_decoder, 2, imprint=False, kind=WindowKind.EPILOGUE
    )

    with pytest.raises(ValueError, match="BODY"):
        multi_block_decoder.predict(window)


def test_a_shot_that_is_no_window_is_refused(multi_block_decoder):
    window = body_window(multi_block_decoder, 2, imprint=False)
    shot = InputData(
        meas_lost=window.meas_lost,
        det_values=window.det_values,
        det_dirty=window.det_dirty,
        info=window.info,
    )

    with pytest.raises(ValueError, match="WindowInputData"):
        multi_block_decoder.predict(shot)


@pytest.mark.parametrize(("field", "extra"), [("det_dirty", 1), ("meas_lost", -1)])
def test_a_window_with_flags_of_another_width_is_refused(
    multi_block_decoder, field, extra
):
    window = body_window(multi_block_decoder, 2, imprint=False)
    wrong = np.zeros((2, np.asarray(getattr(window, field)).shape[1] + extra), bool)

    with pytest.raises(ValueError, match=field):
        multi_block_decoder.predict(dataclasses.replace(window, **{field: wrong}))


def test_a_window_of_another_width_is_refused(tmp_path):
    narrow_dir = tmp_path / "narrow"
    narrow_dir.mkdir()
    decoder = _decoder(MULTI_BLOCK_CODE, 2, tmp_path, buffer_units=2)
    narrow = _decoder(MULTI_BLOCK_CODE, 2, narrow_dir)

    with pytest.raises(ValueError):
        decoder.predict(body_window(narrow, 2, imprint=False))


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True], ids=["conditioned", "joint"])
def test_the_imprint_osd_meets_every_metacheck_parity(tmp_path, joint):
    decoder = _decoder(
        "gross_144_12_12.npz", 4, tmp_path, rounds=24, joint=joint, osd_order=4
    )
    tokenizer = decoder._tokenizer
    basis = imprint_metacheck_basis(tokenizer.metachecks).astype(np.int64)
    window = body_window(decoder, 16, seed=3)

    _, next_imprint, _, _ = decoder.predict(window)

    assert decoder._repair is not None and basis.shape[0] > 0
    width = tokenizer.round_width
    one_round = basis.reshape(basis.shape[0], -1, width).sum(axis=1) % 2
    det = np.asarray(apply_imprint(window, window.imprint).det_values, dtype=np.int64)
    commit = det[:, : tokenizer.commit_rounds * width]
    folded = commit.reshape(commit.shape[0], -1, width).sum(axis=1) % 2
    parity = (folded @ one_round.T) % 2
    imprint_parity = (next_imprint.astype(np.int64) @ basis.T) % 2
    assert np.array_equal(imprint_parity, parity)


def _window_fixing(decoder, directory, span=1):
    tokenizer = decoder._tokenizer
    return random_fixing(
        directory / "fixing.npz",
        "window",
        tokenizer.num_det_unit,
        tokenizer.num_meas_unit,
        span,
    )


def _commit_parity(tokenizer, basis, det):
    """The metacheck parity of the commit region of `det`, one row a shot."""
    width = tokenizer.round_width
    one_round = basis.reshape(basis.shape[0], -1, width).sum(axis=1) % 2
    commit = det[:, : tokenizer.commit_rounds * width].astype(np.int64)
    folded = commit.reshape(commit.shape[0], -1, width).sum(axis=1) % 2
    return (folded @ one_round.T) % 2


@pytest.mark.slow
def test_the_imprint_osd_meets_the_parity_of_the_gauge_fixed_window(tmp_path):
    # Arrange: a gauge-fixing gross decoder, and the gauge fixing walked here
    gross = ("gross_144_12_12.npz", 4, tmp_path)
    plain = _decoder(*gross, rounds=24, imprint_osd=False)
    fixing_path = _window_fixing(plain, tmp_path)
    decoder = _decoder(
        *gross,
        rounds=24,
        osd_order=4,
        fix_readout_gauge=True,
        readout_gauge_fixing=str(fixing_path),
    )
    tokenizer = decoder._tokenizer
    basis = imprint_metacheck_basis(tokenizer.metachecks).astype(np.int64)
    raw = body_window(decoder, 16, seed=12)
    window = dataclasses.replace(apply_imprint(raw, raw.imprint), imprint=None)
    det = np.asarray(window.det_values)
    is_raw = RecordConvention(window.convention) is RecordConvention.RAW
    fixed_det, crossing = walk_fixing(
        ReadoutGaugeFixing.load(fixing_path),
        det,
        np.asarray(window.meas_lost),
        1,
        is_raw,
    )

    # Act
    _, next_imprint, _, _ = decoder.predict(window)

    # Assert: the gauge-fixed next imprint (the crossing taken off) meets the parity
    # of the gauge-fixed window, which is not the parity of the recorded one
    fixed_imprint = next_imprint.copy()
    fixed_imprint[:, : crossing.shape[1]] ^= crossing
    parity = _commit_parity(tokenizer, basis, fixed_det)
    assert decoder._repair is not None and basis.shape[0] > 0
    assert not np.array_equal(parity, _commit_parity(tokenizer, basis, det))
    assert np.array_equal((fixed_imprint.astype(np.int64) @ basis.T) % 2, parity)


@pytest.mark.parametrize("joint", [False, True], ids=["conditioned", "joint"])
def test_a_gauge_fixed_decoder_returns_the_recorded_next_imprint(
    multi_block_decoder, tmp_path, joint
):
    fixing_path = _window_fixing(multi_block_decoder, tmp_path)
    gauged = _decoder(
        MULTI_BLOCK_CODE,
        2,
        tmp_path,
        fix_readout_gauge=True,
        joint=joint,
        readout_gauge_fixing=str(fixing_path),
    )
    plain = _decoder(
        MULTI_BLOCK_CODE, 2, tmp_path, fix_readout_gauge=False, joint=joint
    )
    fixing = ReadoutGaugeFixing.load(fixing_path)
    raw = body_window(plain, 8, seed=5)
    window = dataclasses.replace(apply_imprint(raw, raw.imprint), imprint=None)
    lost = np.asarray(window.meas_lost)
    det = np.asarray(window.det_values)
    is_raw = RecordConvention(window.convention) is RecordConvention.RAW
    fixed_det, crossing = walk_fixing(fixing, det, lost, 1, is_raw)
    fixed = dataclasses.replace(window, det_values=fixed_det)

    obs, imprint, _, _ = gauged.predict(window)
    expected_obs, fixed_imprint, _, _ = plain.predict(fixed)

    assert crossing.any()
    assert np.array_equal(obs, expected_obs)
    expected_imprint = fixed_imprint.copy()
    expected_imprint[:, : crossing.shape[1]] ^= crossing
    assert np.array_equal(imprint, expected_imprint)


def test_a_fixing_of_another_unit_is_refused(multi_block_decoder, tmp_path):
    fixing_path = _window_fixing(multi_block_decoder, tmp_path, span=4)

    with pytest.raises(ValueError, match="reaches 4 units"):
        _decoder(
            MULTI_BLOCK_CODE,
            2,
            tmp_path,
            fix_readout_gauge=True,
            readout_gauge_fixing=str(fixing_path),
        )


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True], ids=["conditioned", "joint"])
def test_the_decode_traces_as_one_graph(tmp_path, monkeypatch, joint):
    # The eager backend keeps dynamo's trace of what `compile_mode` would compile
    # and skips the code generation.
    monkeypatch.setattr(
        "ml_decoder.runtime.compiled",
        lambda function, mode: torch.compile(function, backend="eager"),
    )
    gross = ("gross_144_12_12.npz", 4, tmp_path)
    plain = _decoder(*gross, rounds=24, joint=joint)
    decoder = _decoder(
        *gross,
        rounds=24,
        joint=joint,
        fix_readout_gauge=True,
        readout_gauge_fixing=str(_window_fixing(plain, tmp_path)),
    )
    window = body_window(decoder, 4, seed=11)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    decoder.predict(window)

    counters = torch._dynamo.utils.counters
    assert decoder._repair is not None and decoder._gauge is not None
    assert counters["stats"]["unique_graphs"] == 1
    assert not counters["graph_break"]


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("joint", [False, True], ids=["conditioned", "joint"])
def test_the_cuda_graph_mode_decodes_as_the_compiled_function(
    multi_block_decoder, tmp_path, joint
):
    fixing = str(_window_fixing(multi_block_decoder, tmp_path))
    compiled, replayed = (
        _decoder(
            MULTI_BLOCK_CODE,
            2,
            tmp_path,
            fix_readout_gauge=True,
            joint=joint,
            readout_gauge_fixing=fixing,
            runtime=RuntimeSettings("cuda", False, mode),
        )
        for mode in ("default", "cuda-graph")
    )

    for seed, n_shots in enumerate([3, 3, 5, 3]):
        window = body_window(compiled, n_shots, seed=seed)

        obs, imprint, accepted, _ = replayed.predict(window)
        expected_obs, expected_imprint, expected_accepted, _ = compiled.predict(window)

        assert np.array_equal(obs, expected_obs)
        assert np.array_equal(imprint, expected_imprint)
        assert np.array_equal(accepted, expected_accepted)
