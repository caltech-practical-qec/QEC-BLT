"""
The stage kinds by name, and the rules for a stage's name and label.

- A stage's name matches `[A-Za-z0-9_.]{1,24}`, is unique within a cascade
  ignoring case, and does not end in `_cpu` or `_shots`. It keys the stage's
  timing (stage `x` is timed as `x_s`, `x_cpu_s`, `x_shots`).
- Its label is what an accept is recorded as, at most 8 characters
  (`protocol.ACCEPT_LABEL_DTYPE`). A kind may fix it (`StageKind.label`: an
  `ip` stage's accepts are "ip").
"""

from __future__ import annotations

import re

from alg_decoder.stages import cpu, gpu, ip
from alg_decoder.stages.kind import StageKind, StageSpec

#: Every stage kind, by name.
KINDS: dict[str, StageKind] = {k.name: k for k in (*gpu.KINDS, *cpu.KINDS, *ip.KINDS)}

_NAME = re.compile(r"^[A-Za-z0-9_.]{1,24}$")
#: Endings a stage name may not have: `decoder.timing_of`'s keys are the name
#: plus "_s", "_cpu_s" and "_shots".
_TIMING_SUFFIXES = ("_cpu", "_shots")
#: The accept-label width (`protocol.ACCEPT_LABEL_DTYPE`).
LABEL_WIDTH = 8


def check_stage_name(name: object) -> None:
    """
    Refuse a stage name that cannot key its timing and records.

    Raises:
        ValueError: If `name` breaks the module docstring's rules or is
            "none" in any case.

    """
    if not isinstance(name, str) or not _NAME.match(name) or name.upper() == "NONE":
        raise ValueError(
            f"stage name {name!r}: use [A-Za-z0-9_.], at most 24 characters"
        )
    if name.lower().endswith(_TIMING_SUFFIXES):
        raise ValueError(
            f"stage name {name!r} ends like a timing key (stage x is timed as "
            "x_s, x_cpu_s and x_shots, so x_cpu's x_cpu_s would be x's): rename it"
        )


def check_label(kind: StageKind, label: object) -> None:
    """
    Refuse an accept label a stage of `kind` cannot record.

    Raises:
        ValueError: If `label` is not 1 to `LABEL_WIDTH` characters, is
            "none", differs from the label `kind` fixes, or is another kind's
            fixed label.

    """
    if (
        not isinstance(label, str)
        or not 0 < len(label) <= LABEL_WIDTH
        or label == "none"
    ):
        raise ValueError(
            f"stage label {label!r}: 1-{LABEL_WIDTH} characters, not 'none'"
        )
    if kind.label is not None and label != kind.label:
        raise ValueError(
            f"a {kind.name} stage's accepts are recorded as {kind.label!r}, "
            f"as the driver's IP check records its solves: drop the "
            f"label {label!r}"
        )
    owner = next(
        (k for k in KINDS.values() if k.label == label and k is not kind), None
    )
    if owner is not None:
        raise ValueError(
            f"the label {label!r} is the {owner.name} kind's: a {kind.name} "
            "stage's accepts would be read as its solves"
        )


def runs_ladder(stage: StageSpec, blend_alpha: float) -> bool:
    """Tell whether a stage runs the ladder, and so the loss model."""
    return bool(KINDS[stage.kind].runs_ladder(stage.knobs, blend_alpha))


__all__ = [
    "KINDS",
    "LABEL_WIDTH",
    "check_label",
    "check_stage_name",
    "runs_ladder",
]
