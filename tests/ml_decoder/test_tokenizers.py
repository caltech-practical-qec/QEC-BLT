"""
The code view and the tokenizers read QEC-Atom contexts in the trained layouts.

Feature layouts are pinned by sha256 digests of the features on seeded random shots.
"""

from __future__ import annotations

import functools
import hashlib

import numpy as np
import pytest
import torch
from ml_fixtures import (
    DEP_1E_3_LOSS_1E_3,
    DEP_3E_3,
    MULTI_BLOCK_CODE,
    code_path,
    full_shot_context,
    window_context,
)
from qec_atom.codes import CSSCode
from qec_atom.experiment import (
    AtomicNoiseParams,
    MemoryCircuitParams,
    build_full_shot_context,
    memory_unit_spec,
)
from qec_atom.experiment.window_context import WindowContext

from ml_decoder.models.common.features import FeatureGather
from ml_decoder.models.common.lp_structure.code_layout import (
    LPCodeView,
    load_lp_arrays,
)
from ml_decoder.models.common.lp_structure.memory_layout import MemoryLayout
from ml_decoder.models.common.tokenizer import LPTokenizer
from ml_decoder.models.common.window.tokenizer import WindowLPTokenizer


def test_lp_arrays_of_another_code_are_refused():
    gross = CSSCode.load(code_path("gross_144_12_12.npz"))

    with pytest.raises(ValueError, match="differs"):
        load_lp_arrays(code_path(MULTI_BLOCK_CODE), gross)


# The live rounds the training code derives from the full-shot context of the same
# experiments.
@pytest.mark.parametrize(
    ("tele_period", "commit", "buffer", "live"),
    [(None, 12, 12, [True]), (4, 3, 3, [True, False, False, False])],
)
def test_live_imprint_rounds_match_the_training_repository(
    tele_period, commit, buffer, live
):
    path = code_path("gross_144_12_12.npz")
    code = CSSCode.load(path)
    context = window_context(full_shot_context(code, "X", 24, tele_period), 24)
    view = LPCodeView.from_code(
        code, load_lp_arrays(path, code), MemoryLayout.from_context(context)
    )

    tokenizer = WindowLPTokenizer(view, context, commit, buffer, 1, lossless=False)

    assert tokenizer.live_imprint_rounds.tolist() == live
    assert np.array_equal(
        np.sort(tokenizer.token_of_det), np.arange(tokenizer.tokens.num_check_tokens)
    )


# A column permutation would still load a checkpoint and only decode worse, so every
# layout is pinned by its digest.
FEATURE_DIGESTS = {
    "full-None-knill-True-both": (
        "cb07e2688dde02b5b1978dfb6a35df9279717f9d53c6ac3a71a72023407a5210"
    ),
    "full-2-knill-False-both": (
        "0aafb490de8c97c7f101218618a9e07330375b236288cbc438d08743ebf2ab18"
    ),
    "full-2-knill-False-none": (
        "3b76b197ef331be9cdd1a2c80de70154538131bec38263878038f654d5f82eb2"
    ),
    "full-2-knill-False-dirty": (
        "8c84b5e1c435e3df4ee6b60cadb5ccd5c3839f0378b5fa8a5fe1efd2f8e987b7"
    ),
    "full-2-onebit-False-lost": (
        "f88c3d8e7a09ed0d853492a54ba2d8eb3d6a8cf50792ac4115acc14c52b723d2"
    ),
    "full-2-onebit-False-both": (
        "8f0a82a844bb32f66311c06e5de90123025cef4f8a516ebc5a2508a18a8fd34f"
    ),
    "window-None-knill-True-both": (
        "53fa18eafa569ce3034ccf0cd65c21a49e2ab3669bbf08caaeda23987e8062d1"
    ),
    "window-2-knill-False-both": (
        "a05b28c4c3c4dadca9bece5f8231c22e362f3ae0a16f6cc0c3b291c81267e06f"
    ),
    "window-2-knill-False-none": (
        "51603ffb36a482645846d2b23c33d35d311380e089d65123e720972e591ba2ee"
    ),
    "window-2-knill-False-dirty": (
        "5b815eb684ab28ca6abb158b358dd3091e8b6bfcc61d3dd60fbf22876bf582da"
    ),
    "window-2-onebit-False-lost": (
        "e3d792ccae2b333ff04b843963f310513b1960eb8b263957a7c848836908529d"
    ),
    "window-2-onebit-False-both": (
        "c1681df4206dddcc90c8a755d8831e5dc0d9a3ef3f42c80735b670e2ae6b67e8"
    ),
}


@functools.cache
def _full_shot_tokenizer(tele_period, gadget, lossless):
    path = code_path(MULTI_BLOCK_CODE)
    code = CSSCode.load(path)
    context = full_shot_context(code, "Z", 4, tele_period, gadget)
    view = LPCodeView.from_code(
        code, load_lp_arrays(path, code), MemoryLayout.from_context(context)
    )
    tokenizer = LPTokenizer(view, context, lossless=lossless)
    circuit = context.circuit
    return tokenizer, circuit.num_detectors, circuit.num_measurements


@functools.cache
def _window_tokenizer(tele_period, gadget, lossless):
    path = code_path(MULTI_BLOCK_CODE)
    code = CSSCode.load(path)
    rounds = 16 if gadget == "onebit" else 8
    template = full_shot_context(code, "Z", rounds, tele_period, gadget)
    context = window_context(template, 40)
    view = LPCodeView.from_code(
        code, load_lp_arrays(path, code), MemoryLayout.from_context(context)
    )
    tokenizer = WindowLPTokenizer(view, context, 1, 1, 1, lossless=lossless)
    units = tokenizer.window_units
    n_meas = 0 if lossless else units * tokenizer.num_meas_unit
    return tokenizer, units * tokenizer.num_det_unit, n_meas


def _features(tokenizer, det, dirty, lost):
    gather = FeatureGather(tokenizer.source, tokenizer.feature_index)
    as_tensor = [None if a is None else torch.from_numpy(a) for a in (det, dirty, lost)]
    return gather(*as_tensor).numpy()


@pytest.mark.parametrize(
    ("kind", "tele_period", "gadget", "lossless", "flags"),
    [
        ("full", None, "knill", True, "both"),
        ("full", 2, "knill", False, "both"),
        ("full", 2, "knill", False, "none"),
        ("full", 2, "knill", False, "dirty"),
        ("full", 2, "onebit", False, "lost"),
        ("full", 2, "onebit", False, "both"),
        ("window", None, "knill", True, "both"),
        ("window", 2, "knill", False, "both"),
        ("window", 2, "knill", False, "none"),
        ("window", 2, "knill", False, "dirty"),
        ("window", 2, "onebit", False, "lost"),
        ("window", 2, "onebit", False, "both"),
    ],
)
def test_the_features_keep_the_pinned_layout(
    kind, tele_period, gadget, lossless, flags
):
    build = _full_shot_tokenizer if kind == "full" else _window_tokenizer
    tokenizer, n_det, n_meas = build(tele_period, gadget, lossless)
    rng = np.random.default_rng(7)
    n_shots = 6
    det = rng.random((n_shots, n_det)) < 0.2
    dirty = rng.random((n_shots, n_det)) < 0.1
    lost = rng.random((n_shots, max(n_meas, 1))) < 0.1
    dirty = dirty if flags in ("both", "dirty") and not lossless else None
    lost = lost if flags in ("both", "lost") and not lossless else None

    features = np.asarray(_features(tokenizer, det, dirty, lost))

    assert features.dtype == np.float32 and features.flags.c_contiguous
    assert features.shape == (n_shots, tokenizer.tokens.num_tokens, tokenizer.feat_dim)
    key = f"{kind}-{tele_period}-{gadget}-{lossless}-{flags}"
    digest = hashlib.sha256(features.tobytes()).hexdigest()
    assert FEATURE_DIGESTS[key] == digest


# The tokenizer layouts of the shipped configs on gross_144_12_12, lossless included
# (a layout pin, independent of which weights are released); 4 seeded random shots.
SHIPPED_DIGESTS = {
    "full-lossless": "e6fe170a4199c5b796c5d09a2ea193888090cc56a3e87c457a5b9857f57c1343",
    "full-lossy": "3ec42f6ff6fc6ce96aea63eaf654d21762805742f9863117abc6e1acc715845f",
    "window-lossless": (
        "a4105cbc42897f364b9b07e9897a2462bf3386a8a332f8802577ec4c82c95a3b"
    ),
    "window-lossy": "fa92fa010dc19c872331614490470be1f2a9f57df1fbf2fbb8753c847d0b21d7",
}
SHIPPED_LAYOUTS = {
    "full-lossless": (MemoryCircuitParams("Z", 12, "standard", None), None, 43),
    "full-lossy": (MemoryCircuitParams("Z", 12, "onebit", 4), None, 169),
    "window-lossless": (MemoryCircuitParams("Z", 12, "standard", None), (12, 12), 38),
    "window-lossy": (MemoryCircuitParams("Z", 24, "onebit", 4), (3, 3), 146),
}


def _shipped_tokenizer(key):
    params, units, _ = SHIPPED_LAYOUTS[key]
    lossless = key.endswith("lossless")
    path = code_path("gross_144_12_12.npz")
    code = CSSCode.load(path)
    if units is None:
        context = build_full_shot_context(code, params, AtomicNoiseParams())
    else:
        noise = DEP_3E_3 if lossless else DEP_1E_3_LOSS_1E_3
        template = build_full_shot_context(code, params, noise)
        unit_rounds, unit_offset = memory_unit_spec(params)
        context = WindowContext.build(
            template, num_rounds=100, unit_rounds=unit_rounds, unit_offset=unit_offset
        )
    view = LPCodeView.from_code(
        code, load_lp_arrays(path, code), MemoryLayout.from_context(context)
    )
    if units is None:
        return LPTokenizer(view, context, lossless=lossless)
    return WindowLPTokenizer(view, context, *units, 1, lossless=lossless)


@pytest.mark.parametrize("key", list(SHIPPED_LAYOUTS))
def test_the_shipped_layouts_keep_their_pinned_features(key):
    tokenizer = _shipped_tokenizer(key)
    source = tokenizer.source
    rng = np.random.default_rng(11)
    det = rng.random((4, source.num_det)) < 0.2
    dirty = rng.random((4, source.num_det)) < 0.1
    lost = rng.random((4, max(source.num_meas, 1))) < 0.1
    lossless = key.endswith("lossless")

    features = _features(
        tokenizer, det, None if lossless else dirty, None if lossless else lost
    )

    assert features.shape == (4, 156, SHIPPED_LAYOUTS[key][2])
    assert hashlib.sha256(features.tobytes()).hexdigest() == SHIPPED_DIGESTS[key]
