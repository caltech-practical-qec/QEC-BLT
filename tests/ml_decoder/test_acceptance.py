"""
The acceptance flag of the ML decoders: `min |observable logit| >= accept_margin`.

Both decoders satisfy `decoder_eval.protocol` structurally; the margin reads the
observable logits only, so the logical flip and the next imprint do not move with it,
and a row's flag depends on that row alone at one batch width.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from ml_fixtures import (
    MULTI_BLOCK_CODE,
    body_window,
    code_path,
    full_shot_checkpoint,
    full_shot_config,
    full_shot_context,
    joint_window_config,
    shot_inputs,
    window_checkpoint,
    window_config,
    window_context,
)
from qec_atom.codes import CSSCode

from decoder_eval.protocol import FullShotDecoder, WindowDecoder
from ml_decoder.full_shot import MLFullShotDecoder
from ml_decoder.runtime import accepted_column
from ml_decoder.window import MLWindowDecoder

HUGE_MARGIN = 1e9
N_SHOTS = 16


@pytest.fixture(scope="module")
def full_shot(tmp_path_factory):
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "Z", 4, 2)
    checkpoint = full_shot_checkpoint(path, context, tmp_path_factory.mktemp("full"))

    def build(margin: float | None) -> MLFullShotDecoder:
        config = full_shot_config(path, checkpoint)
        return MLFullShotDecoder(
            dataclasses.replace(config, accept_margin=margin), context
        )

    return build, context


@pytest.fixture(scope="module", params=[False, True], ids=["conditioned", "joint"])
def window(request, tmp_path_factory):
    path = code_path(MULTI_BLOCK_CODE)
    template = full_shot_context(CSSCode.load(path), "Z", 8, 2)
    context = window_context(template, 40)
    make_config = joint_window_config if request.param else window_config
    directory = tmp_path_factory.mktemp("window")
    checkpoint = window_checkpoint(make_config(path, path), context, directory)

    def build(margin: float | None) -> MLWindowDecoder:
        return MLWindowDecoder(
            make_config(path, checkpoint, accept_margin=margin), context
        )

    return build


def _full_shot_obs_logits(decoder: MLFullShotDecoder, inputs) -> torch.Tensor:
    """Decode `inputs` eagerly, keeping the model's observable logits."""
    model = decoder._model
    seen: list[torch.Tensor] = []
    forward = model.forward

    def spy(*args):
        logits = forward(*args)
        seen.append(logits.float())
        return logits

    model.forward = spy
    try:
        decoder.predict(inputs)
    finally:
        del model.forward
    return seen[-1]


def _window_obs_logits(decoder: MLWindowDecoder, inputs) -> torch.Tensor:
    """Decode `inputs` eagerly, keeping the observable logits of the model."""
    model = decoder._model
    seen: list[torch.Tensor] = []
    name = "joint_stage" if hasattr(model, "joint_stage") else "obs_stage"
    stage = getattr(model, name)

    def spy(*args):
        out = stage(*args)
        seen.append((out[1] if name == "joint_stage" else out).float())
        return out

    setattr(model, name, spy)
    try:
        decoder.predict(inputs)
    finally:
        delattr(model, name)
    return seen[-1]


def _split_margin(min_abs: np.ndarray) -> float:
    """A margin that some rows meet and some miss."""
    margin = float(np.median(min_abs))
    assert (min_abs >= margin).any() and (min_abs < margin).any()
    return margin


def _attained_margin(min_abs: np.ndarray) -> float:
    """A margin equal to one row's smallest `|observable logit|`, with rows below it."""
    margin = float(np.sort(min_abs)[len(min_abs) // 2])
    assert (min_abs == margin).any() and (min_abs < margin).any()
    return margin


def test_the_full_shot_decoder_satisfies_the_protocol(full_shot):
    build, context = full_shot

    decoder = build(None)
    obs, accepted, seconds = decoder.predict(shot_inputs(context, 5))

    assert isinstance(decoder, FullShotDecoder)
    assert obs.dtype == np.bool_ and obs.shape == (5, context.circuit.num_observables)
    assert accepted.dtype == np.bool_ and accepted.shape == (5,)
    assert isinstance(seconds, float)


def test_the_window_decoder_satisfies_the_protocol(window):
    decoder = window(None)
    tokenizer = decoder._tokenizer

    obs, imprint, accepted, seconds = decoder.predict(body_window(decoder, 5))

    assert isinstance(decoder, WindowDecoder)
    assert obs.shape == (5, tokenizer.tokens.num_observables)
    assert imprint.shape == (5, tokenizer.imprint_width)
    assert obs.dtype == imprint.dtype == accepted.dtype == np.bool_
    assert accepted.shape == (5,)
    assert isinstance(seconds, float)


def test_the_full_shot_margin_splits_rows_by_the_smallest_observable_logit(
    full_shot,
):
    build, context = full_shot
    inputs = shot_inputs(context, N_SHOTS, seed=3)
    min_abs = _full_shot_obs_logits(build(None), inputs).abs().amin(dim=1).numpy()
    margin = _split_margin(min_abs)

    results = {m: build(m).predict(inputs) for m in (None, margin, HUGE_MARGIN)}

    assert results[None][1].all()
    assert not results[HUGE_MARGIN][1].any()
    assert np.array_equal(results[margin][1], min_abs >= margin)
    for obs, _, _ in results.values():
        assert np.array_equal(obs, results[None][0])


def test_the_window_margin_splits_rows_by_the_smallest_observable_logit(window):
    inputs = body_window(window(None), N_SHOTS, seed=4)
    min_abs = _window_obs_logits(window(None), inputs).abs().amin(dim=1).numpy()
    margin = _split_margin(min_abs)

    results = {m: window(m).predict(inputs) for m in (None, margin, HUGE_MARGIN)}

    assert results[None][2].all()
    assert not results[HUGE_MARGIN][2].any()
    assert np.array_equal(results[margin][2], min_abs >= margin)
    for obs, imprint, _, _ in results.values():
        assert np.array_equal(obs, results[None][0])
        assert np.array_equal(imprint, results[None][1])


def test_the_margin_accepts_a_row_on_it_at_the_shipped_bfloat16_value():
    # The shipped margin 5.0 is a bfloat16 value, and under the shipped autocast the
    # observable head's logits are bfloat16 cast to float32, so rows land on it. One
    # bfloat16 step below it (2**-5 in [4, 8)) is refused.
    below = 5.0 - 2.0**-5
    rows = [[5.0, -7.0], [-5.0, 6.0], [below, 9.0], [8.0, -below]]
    logits = torch.tensor(rows, dtype=torch.bfloat16).float()
    assert logits[2, 0].item() == below

    accepted = accepted_column(logits, 5.0)

    assert accepted.shape == (4, 1)
    assert accepted[:, 0].tolist() == [True, True, False, False]


def test_a_full_shot_row_on_the_margin_is_accepted(full_shot):
    build, context = full_shot
    inputs = shot_inputs(context, N_SHOTS, seed=3)
    min_abs = _full_shot_obs_logits(build(None), inputs).abs().amin(dim=1).numpy()
    margin = _attained_margin(min_abs)

    accepted = build(margin).predict(inputs)[1]

    assert accepted[min_abs == margin].all()
    assert np.array_equal(accepted, min_abs >= margin)


def test_a_window_row_on_the_margin_is_accepted(window):
    inputs = body_window(window(None), N_SHOTS, seed=4)
    min_abs = _window_obs_logits(window(None), inputs).abs().amin(dim=1).numpy()
    margin = _attained_margin(min_abs)

    accepted = window(margin).predict(inputs)[2]

    assert accepted[min_abs == margin].all()
    assert np.array_equal(accepted, min_abs >= margin)


def _permuted(inputs, fields: tuple[str, ...], perm: np.ndarray):
    """The batch `inputs` with its rows in the order `perm`."""
    rows = {f: np.asarray(getattr(inputs, f))[perm] for f in fields}
    return dataclasses.replace(inputs, **rows)


def _changed_neighbours(arrays: dict[str, np.ndarray], keep: int, seed: int):
    """Flip bits of every row from `keep` on, leaving the first `keep` rows."""
    rng = np.random.default_rng(seed)
    changed = {}
    for name, array in arrays.items():
        flips = rng.random(array.shape) < 0.1
        flips[:keep] = False
        changed[name] = array ^ flips
    return changed


def test_a_full_shot_row_decodes_alone_at_one_width(full_shot):
    build, context = full_shot
    inputs = shot_inputs(context, N_SHOTS, seed=5)
    decoder = build(
        _split_margin(
            _full_shot_obs_logits(build(None), inputs).abs().amin(dim=1).numpy()
        )
    )
    perm = np.random.default_rng(6).permutation(N_SHOTS)
    fields = ("det_values", "det_dirty", "meas_lost")
    neighbours = _changed_neighbours(
        {f: np.asarray(getattr(inputs, f)) for f in fields}, N_SHOTS // 2, seed=7
    )

    base = decoder.predict(inputs)
    permuted = decoder.predict(_permuted(inputs, fields, perm))
    changed = decoder.predict(dataclasses.replace(inputs, **neighbours))

    for got, want in zip(permuted[:2], base[:2]):
        assert np.array_equal(got, want[perm])
    for got, want in zip(changed[:2], base[:2]):
        assert np.array_equal(got[: N_SHOTS // 2], want[: N_SHOTS // 2])


def test_a_window_row_decodes_alone_at_one_width(window):
    inputs = body_window(window(None), N_SHOTS, seed=8)
    decoder = window(
        _split_margin(
            _window_obs_logits(window(None), inputs).abs().amin(dim=1).numpy()
        )
    )
    perm = np.random.default_rng(9).permutation(N_SHOTS)
    fields = ("det_values", "det_dirty", "meas_lost", "imprint")
    neighbours = _changed_neighbours(
        {f: np.asarray(getattr(inputs, f)) for f in fields}, N_SHOTS // 2, seed=10
    )

    base = decoder.predict(inputs)
    permuted = decoder.predict(_permuted(inputs, fields, perm))
    changed = decoder.predict(dataclasses.replace(inputs, **neighbours))

    for got, want in zip(permuted[:3], base[:3]):
        assert np.array_equal(got, want[perm])
    for got, want in zip(changed[:3], base[:3]):
        assert np.array_equal(got[: N_SHOTS // 2], want[: N_SHOTS // 2])
