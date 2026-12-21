"""
The study's decoders (`scripts.bp_quantization.variant`): the float config,
its `_quant` twin (the message path in fixed point) and its `_fixed` twin
(the whole BP decoder in fixed point), each stage's knobs otherwise the
shipped config's.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from alg_decoder import config
from scripts.bp_quantization import variant

STEP8 = 0.15748031496
SWEEP = (6, 0.5, -1)
#: each label of the committed tables to the `variant.cascade` arguments its
#: decode was given (the 8-bit step as written, not 20/127)
BUILT: dict[str, dict[str, Any]] = {
    "float_m": {},
    "q8_m": {"bits": 8, "step": STEP8},
    "q8_t20": {"bits": 8, "step": STEP8},
    "q8_t10": {"bits": 8, "step": 0.07874015748},
    "q6_m": {"bits": 6, "step": 0.5},
    "q6_s0p5": {"bits": 6, "step": 0.5},
    "q5_m": {"bits": 5, "step": 0.75},
    "q5_s0p75": {"bits": 5, "step": 0.75},
    "q4_m": {"bits": 4, "step": 1.0},
    "q4_s1": {"bits": 4, "step": 1.0},
    "q4_s1p5": {"bits": 4, "step": 1.5},
    "fx8_s0p5": {"bits": 8, "step": STEP8, "sweep": SWEEP},
    "fx6_s0p5": {"bits": 6, "step": 0.5, "sweep": SWEEP},
    "fx5_s0p5": {"bits": 5, "step": 0.75, "sweep": SWEEP},
    "fx4_s0p5": {"bits": 4, "step": 1.0, "sweep": SWEEP},
    "fx8_s0p5_ml": {"bits": 8, "step": STEP8, "sweep": (6, 0.5, 0)},
    "fx8_s1": {"bits": 8, "step": STEP8, "sweep": (6, 1.0, -1)},
    "fx8_w12": {"bits": 8, "step": STEP8, "sweep": (12, STEP8, -1)},
    "fx6_s0p75": {"bits": 6, "step": 0.5, "sweep": (6, 0.75, -1)},
    "fx5_s0p75": {"bits": 5, "step": 0.75, "sweep": (6, 0.75, -1)},
    "fx4_s0p75": {"bits": 4, "step": 1.0, "sweep": (6, 0.75, -1)},
}
DATA = Path(variant.__file__).parent / "data"


def _recorded() -> list[tuple[str, str, str]]:
    """Give (file, label, digest) for each decode the committed tables name."""
    out = []
    for path in sorted(DATA.glob("*.json")):
        made_by = json.loads(path.read_text(encoding="utf-8")).get("made_by", {})
        for label, made in made_by.items():
            if made["decoder_digest"] is not None:
                out.append((path.name, label, made["decoder_digest"]))
    return out


@pytest.mark.parametrize(("table", "label", "digest"), _recorded())
def test_the_tree_builds_every_decoder_the_tables_name(
    table: str, label: str, digest: str
) -> None:
    kwargs = dict(BUILT[label])
    if "sweep" in kwargs:
        kwargs["strength_step"] = 0.0625
    cfg = variant.cascade(**kwargs)
    assert config.digest(cfg.decoder) == digest
    if "bits" in kwargs and "sweep" not in kwargs:
        assert {s.kind for s in cfg.decoder.stages} == {
            "gpu_relay_largest_quant",
            "gpu_relay_agree_quant",
        }


def test_the_fixed_twin_adds_the_sweep_and_the_strengths() -> None:
    base = variant.cascade()
    quant = variant.cascade(bits=5, step=0.75)
    fixed = variant.cascade(bits=5, step=0.75, sweep=(6, 0.5, -1), strength_step=1 / 16)
    assert {s.kind for s in fixed.decoder.stages} == {
        "gpu_relay_largest_fixed",
        "gpu_relay_agree_fixed",
    }
    for b, q, f in zip(
        base.decoder.stages, quant.decoder.stages, fixed.decoder.stages, strict=True
    ):
        assert (f.name, f.label, f.execution if hasattr(f, "execution") else None) == (
            b.name,
            b.label,
            b.execution if hasattr(b, "execution") else None,
        )
        kf = dataclasses.asdict(f.knobs)
        assert {k: kf[k] for k in dataclasses.asdict(q.knobs)} == dataclasses.asdict(
            q.knobs
        )
        assert (kf["sweep_bits"], kf["sweep_step"], kf["sweep_table"]) == (6, 0.5, -1)
        assert kf["strength_step"] == 1 / 16
    assert config.digest(fixed.decoder) != config.digest(quant.decoder)
    text = variant.describe(fixed)
    assert "sweep 6-bit of step 0.5" in text and "a 3-entry table" in text
    assert "grid of 0.0625" in text


@pytest.mark.parametrize(
    "bad",
    [
        {"sweep": (6, 0.5, -1)},  # a sweep word without the message bits
        {"bits": 8, "step": STEP8, "strength_step": 0.0625},  # a grid, no sweep
    ],
)
def test_a_part_without_the_rest_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        variant.cascade(**bad)  # type: ignore[arg-type]
