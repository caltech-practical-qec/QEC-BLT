"""
The tiny models keep the state-dict keys and shapes of the training checkpoints.

A trained checkpoint loads strictly, so every key and shape is part of the contract.
The sorted `(key, shape)` list of each tiny model's checkpoint must hash to its pin.
"""

from __future__ import annotations

import hashlib

import pytest
from ml_fixtures import (
    MULTI_BLOCK_CODE,
    code_path,
    full_shot_checkpoint,
    full_shot_context,
    window_checkpoint,
    window_config,
    window_context,
)

torch = pytest.importorskip("torch")
from qec_atom.codes import CSSCode  # noqa: E402

FULL_SHOT_KEYS = 25
FULL_SHOT_DIGEST = "d47f9dedd58594d93cd1ef6fec8426ff37fdcb4e0e74eebd636fe6adba74b2a8"
WINDOW_KEYS = 40
WINDOW_DIGEST = "e44e8cb250badd9853f7e4d4a5a7f344f05e52ba5a5aa1bb2bdd7845fe4cfba8"


def _layout(checkpoint) -> list[tuple[str, tuple[int, ...]]]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return sorted(
        (key, tuple(value.shape)) for key, value in state["model_state_dict"].items()
    )


def _digest(layout: list[tuple[str, tuple[int, ...]]]) -> str:
    return hashlib.sha256(repr(layout).encode()).hexdigest()


def test_the_full_shot_model_keeps_its_state_dict_layout(tmp_path):
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "Z", 4, 2)

    layout = _layout(full_shot_checkpoint(path, context, tmp_path))

    keys = dict(layout)
    assert keys["feat_linear.weight"][0] == 32
    assert "blocks.0.group_ropes.0.gathered_q_dim2" in keys
    assert {"check_norm.weight", "check_head_x.weight", "check_head_z.bias"} <= set(
        keys
    )
    assert (len(layout), _digest(layout)) == (FULL_SHOT_KEYS, FULL_SHOT_DIGEST)


def test_the_window_model_keeps_its_state_dict_layout(tmp_path):
    path = code_path(MULTI_BLOCK_CODE)
    context = window_context(full_shot_context(CSSCode.load(path), "Z", 8, 2), 40)

    layout = _layout(window_checkpoint(window_config(path, path), context, tmp_path))

    keys = dict(layout)
    assert "imprint_model.input_projection.feat_linear.weight" in keys
    assert "imprint_model.backbone.blocks.0.group_ropes.0.gathered_k_dim2" in keys
    assert "obs_model.head.bias" in keys
    assert (len(layout), _digest(layout)) == (WINDOW_KEYS, WINDOW_DIGEST)
