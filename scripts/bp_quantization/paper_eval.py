"""
The deploy builder of a relay stage wholly in fixed point, for the BLT-n
cascades of `conf/cascade/` that re-decode the paper's full shots.

`fixed_alg_stage` is `deploy.build.alg_stages` for one stage of a shipped relay
config, full shots only, with the stage replaced by its fixed-point twin
(`variant.cascade`). One cascade entry per stage keeps one key per built entry
(`deploy.keys` keys a builder of another module by its spec).
"""

from __future__ import annotations

from typing import Any

from decoder_eval.cascade import ALL_KINDS, Entry
from deploy.build import ALG_MIN_WIDTH, Frame, _alg_decoder, launch_widths

from . import variant

__all__ = ["fixed_alg_stage"]


def fixed_alg_stage(
    config: str,
    stage: str,
    batch_size: int,
    bits: int,
    step: float,
    sweep_bits: int,
    sweep_step: float,
    sweep_table: int,
    strength_step: float,
    min_width: int = ALG_MIN_WIDTH,
    *,
    frame: Frame,
) -> list[Entry]:
    """
    One stage of a shipped relay config in fixed point, as one full-shot entry.

    Args:
        config: The shipped config's name.
        stage: The stage's name in it.
        batch_size: The entry's widest launch width.
        bits, step: The message word's width and one level of it, in LLR.
        sweep_bits, sweep_step: The loss sweep's word width and one level of it.
        sweep_table: The entries of max*'s correction table; -1: all.
        strength_step: The memory strengths' grid.
        min_width: The narrowest launch width (`deploy.build.launch_widths`).
        frame: Supplied by `deploy.build.cascade`.

    Returns:
        One entry, named `<stage>_fixed<bits>`.

    Raises:
        ValueError: On stream data, or a stage the config does not hold.

    """
    from alg_decoder.config import cut

    if frame.is_stream:
        raise ValueError("fixed_alg_stage builds full-shot entries only")
    fixed: Any = variant.cascade(
        name=config,
        bits=bits,
        step=step,
        sweep=(sweep_bits, sweep_step, sweep_table),
        strength_step=strength_step,
    )
    have = [s.name for s in fixed.decoder.stages]
    if stage not in have:
        raise ValueError(f"no stage {stage!r} in {config}; it has {have}")
    decoder = _alg_decoder(cut(fixed, [stage]), (), frame)
    widths = launch_widths(batch_size, min_width)
    return [Entry(f"{stage}_fixed{bits}", decoder, batch_size, ALL_KINDS, widths)]  # type: ignore[arg-type]
