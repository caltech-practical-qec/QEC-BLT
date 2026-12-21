"""
The builders against the real decoder classes. The constructors allocate no device
memory, so none of these needs a GPU.
"""

from __future__ import annotations

import pytest
from deploy_conf import composed
from qec_atom.data.window_data import WindowKind

from deploy import build


@pytest.mark.slow
def test_ml_stage_builds_the_real_window_config_with_its_margin() -> None:
    # Arrange
    cfg = composed(["data=gross144_onebit4_r1000_lossy_Z"])
    context = build.context(cfg.data)
    frame = build.Frame(context, 3, 3, frozenset({"body"}))
    # Act
    (entry,) = build.ml_stage(
        "window_lp_gross144_final_v1_lossy_memZ_large", 256, frame=frame
    )
    # Assert
    margin = entry.decoder._accept_margin  # type: ignore[union-attr]
    assert margin == 0.05
    assert entry.kinds == frozenset({WindowKind.BODY})


@pytest.mark.slow
def test_ml5_relay1ms_ml_window_lossy_builds_with_the_real_decoders() -> None:
    # Arrange
    cfg = composed(
        ["cascade=ml5_relay1ms_ml_window_lossy", "data=gross144_onebit4_r1000_lossy_Z"]
    )
    context = build.context(cfg.data)
    # Act
    entries = build.cascade(cfg, context)
    # Assert
    body = [e.name for e in entries if WindowKind.BODY in e.kinds]
    stack = [
        "LP2of9_c20",
        "LP2of9_c40",
        "LP2of9_c80",
        "LR2of9_c240",
        "LR2of9_c480",
        "R1of9_c480",
    ]
    assert body == ["ml_first", *(f"{s}@body" for s in stack), "ml_final"]
    assert type(entries[0].decoder).__name__ == "AlgWindowDecoder"
    assert type(entries[-2].decoder).__name__ == "MLWindowDecoder"
