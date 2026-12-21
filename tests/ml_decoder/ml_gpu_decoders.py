"""
Helpers of the GPU tests of the ML decoders: tiny lossy decoders that gauge-fix their
input, built for a given runtime. The full-shot decoder is on `MULTI_BLOCK_CODE`;
the window decoder is on `MULTI_BLOCK_CODE`, whose body unit has no metachecks, or
on gross_144_12_12, whose body unit has, so that its decode runs the imprint OSD.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from ml_fixtures import (
    MULTI_BLOCK_CODE,
    code_path,
    full_shot_checkpoint,
    full_shot_config,
    full_shot_context,
    random_fixing,
    window_checkpoint,
    window_config,
    window_context,
)
from qec_atom.codes import CSSCode

from ml_decoder.config import RuntimeSettings
from ml_decoder.full_shot import MLFullShotDecoder
from ml_decoder.window import MLWindowDecoder


def gauged_full_shot(
    directory: Path, runtime: RuntimeSettings
) -> tuple[MLFullShotDecoder, object]:
    """A tiny gauge-fixing full-shot decoder of `runtime`, and its context."""
    directory.mkdir(parents=True, exist_ok=True)
    path = code_path(MULTI_BLOCK_CODE)
    context = full_shot_context(CSSCode.load(path), "Z", 4, 2)
    checkpoint = full_shot_checkpoint(path, context, directory, fix_readout_gauge=True)
    circuit = context.circuit
    fixing = random_fixing(
        directory / "full_shot_fixing.npz",
        "full_shot",
        circuit.num_detectors,
        circuit.num_measurements,
        span=0,
    )
    config = dataclasses.replace(
        full_shot_config(path, checkpoint),
        readout_gauge_fixing=str(fixing),
        runtime=runtime,
    )
    return MLFullShotDecoder(config, context), context


#: The template rounds and teleportation period of each window decoder's code.
WINDOW_TEMPLATES = {MULTI_BLOCK_CODE: (8, 2), "gross_144_12_12.npz": (24, 4)}


def gauged_window(
    directory: Path, runtime: RuntimeSettings, code: str = MULTI_BLOCK_CODE
) -> MLWindowDecoder:
    """A tiny gauge-fixing 1+1-unit window decoder of `runtime` on `code`."""
    directory.mkdir(parents=True, exist_ok=True)
    path = code_path(code)
    rounds, tele_period = WINDOW_TEMPLATES[code]
    template = full_shot_context(CSSCode.load(path), "Z", rounds, tele_period)
    context = window_context(template, 40)
    layout = window_config(path, path)
    checkpoint = window_checkpoint(layout, context, directory, fix_readout_gauge=True)
    plain_checkpoint = window_checkpoint(layout, context, directory)
    plain = MLWindowDecoder(window_config(path, plain_checkpoint), context)
    tokenizer = plain._tokenizer
    fixing = random_fixing(
        directory / "window_fixing.npz",
        "window",
        tokenizer.num_det_unit,
        tokenizer.num_meas_unit,
        span=1,
    )
    config = window_config(
        path, checkpoint, readout_gauge_fixing=str(fixing), runtime=runtime
    )
    return MLWindowDecoder(config, context)
