"""
The study's decoder: the tuned relay decoder, in float or in fixed point.

The float decoder is the shipped config `CONFIG`. The fixed-point variant keeps
every stage (name, label, knobs, execution) and changes only its kind:

- to its `_quant` twin (`alg_decoder.stages.gpu.QUANT_KINDS`): what a check
  reads and stores are `bits`-bit words of step `step`; the posteriors, the
  memory term's bias and the live priors are `posterior_bits`-bit words whose
  step is `fraction_bits` binary places finer. The loss sweep's arithmetic and
  the memory strengths stay in float.
- given a sweep word, to its `_fixed` twin (`FIXED_KINDS`): the whole BP
  decoder in fixed point, the sweep on its own word with max* and a correction
  table (`alg_decoder.gpu.kernels.quant.SweepQuant`), the strengths on a grid.
"""

from __future__ import annotations

import dataclasses
from typing import Any

#: The shipped config the study decodes with, by its own name.
CONFIG = "loss_relay_vote_8ms_2026_11"
#: Default extra width of the posterior word over the message word and its
#: fraction: a variable sums its prior and up to 15 messages.
POSTERIOR_EXTRA_BITS = 4


def cascade(
    name: str = CONFIG,
    bits: int | None = None,
    step: float | None = None,
    posterior_bits: int | None = None,
    fraction_bits: int = 0,
    sweep: tuple[int, float, int] | None = None,
    strength_step: float = 0.0,
) -> Any:
    """
    Give the study's decoder.

    Args:
        name: the shipped config's name.
        bits, step: the message word's width (None: the float decoder) and
            one level of it, in LLR.
        posterior_bits: the posterior word's width; None: `bits + fraction_bits
            + POSTERIOR_EXTRA_BITS`.
        fraction_bits: the posterior word's binary places below a message level.
        sweep: the loss sweep's word, `(bits, step, table)` (`SweepQuant`);
            None leaves the sweep in float (the `_quant` kinds).
        strength_step: the memory strengths' grid (with `sweep`); 0: float.

    Returns:
        The `alg_decoder.config.Config`.

    Raises:
        ValueError: On an incomplete format, or a stage without a fixed-point
            twin.

    """
    from alg_decoder import config
    from alg_decoder.stages.gpu import (
        FIXED_KINDS,
        QUANT_KINDS,
        RelayAgreeQuantKnobs,
        RelayFixedKnobs,
    )

    cfg = config.named(name)
    if strength_step and sweep is None:
        raise ValueError("a strengths' grid without the sweep's word")
    if bits is None:
        if step is not None or posterior_bits is not None or fraction_bits or sweep:
            raise ValueError("a step, posterior or sweep word without the message bits")
        return cfg
    if step is None:
        raise ValueError("the message bits without the grid's step")
    wide = posterior_bits
    if wide is None:
        wide = bits + fraction_bits + POSTERIOR_EXTRA_BITS
    kinds = QUANT_KINDS if sweep is None else FIXED_KINDS
    twin = {float_kind: kind for kind, float_kind in kinds.items()}
    stages = []
    for s in cfg.decoder.stages:
        if s.kind not in twin:
            raise ValueError(
                f"stage {s.name} is a {s.kind}: no fixed-point twin ({sorted(twin)})"
            )
        fmt: dict[str, Any] = {
            "message_bits": int(bits),
            "message_step": float(step),
            "posterior_bits": int(wide),
            "posterior_fraction_bits": int(fraction_bits),
        }
        if sweep is None:
            knobs: Any = RelayAgreeQuantKnobs(**dataclasses.asdict(s.knobs), **fmt)
        else:
            knobs = RelayFixedKnobs(
                **dataclasses.asdict(s.knobs),
                **fmt,
                sweep_bits=int(sweep[0]),
                sweep_step=float(sweep[1]),
                sweep_table=int(sweep[2]),
                strength_step=float(strength_step),
            )
        stages.append(dataclasses.replace(s, kind=twin[s.kind], knobs=knobs))
    return dataclasses.replace(
        cfg, decoder=dataclasses.replace(cfg.decoder, stages=tuple(stages))
    )


def describe(cfg: Any) -> str:
    """Say a decoder's message format in a few words."""
    knobs = cfg.decoder.stages[0].knobs
    bits = getattr(knobs, "message_bits", None)
    if bits is None:
        return "float"
    top = (2 ** (bits - 1) - 1) * knobs.message_step
    fraction = knobs.posterior_fraction_bits
    text = (
        f"{bits}-bit messages of step {knobs.message_step:g} (to +-{top:g}), "
        f"{knobs.posterior_bits}-bit posteriors"
        + (f" with {fraction} more binary places" if fraction else "")
    )
    sweep_bits = getattr(knobs, "sweep_bits", None)
    if sweep_bits is None:
        return text
    from alg_decoder.gpu.kernels.quant import SweepQuant

    q = SweepQuant(sweep_bits, knobs.sweep_step, knobs.sweep_table)
    table = "max-log" if q.table_size == 0 else f"a {q.table_size}-entry table"
    grid = (
        f"strengths on a grid of {knobs.strength_step:g}"
        if knobs.strength_step
        else "strengths in float"
    )
    return (
        f"{text}; sweep {sweep_bits}-bit of step {knobs.sweep_step:g} "
        f"(to +-{q.top:g}), {table}; {grid}"
    )


def labels(name: str = CONFIG) -> list[str]:
    """Give the labels the accepts of a config's stages carry, in order."""
    from alg_decoder import config

    return [s.label or s.name for s in config.named(name).decoder.stages]
