"""
The loss masking: a batch's loss flags to its starting channel LLRs and the
wires lost on each shot, and the frozen-mechanism convention.

A shot opens only the loss mechanisms whose heralding measurement
(`mech_meas`) reported a loss; each starts at its static prior `cond_llr`,
which the ladder sweep then overwrites (or, below `blend_alpha` 1, blends)
every iteration. The all-round mechanisms are the exception: no sweep reads
them, so they start at `all_llr` blended with `cond_llr` at `blend_alpha`.

A mechanism not opened stays at `BIG_LLR` (frozen) and no kernel may write it:
it is impossible on this shot. "Active" is `llr < FROZEN_THR` everywhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph

#: A frozen mechanism's LLR: every loss mechanism's value until a shot's loss
#: unfreezes it.
BIG_LLR = 20.0
#: The decoders' "frozen" test, `llr >= FROZEN_THR`. No real prior may reach it
#: (`check_priors`). The GPU engines compile it into the kernels; the CPU
#: engines trim the graph on it before the C kernels run.
FROZEN_THR = 18.0


def check_priors(ctx: FactorGraph) -> None:
    """
    Refuse a context whose own priors would read as frozen.

    The loss mechanisms' `channel_llr_base` entries are `BIG_LLR` by design
    and are not checked.

    Raises:
        ValueError: If a Pauli LLR (`channel_llr_base[:num_mech_pauli]`) or a
            static loss LLR (`cond_llr`) has |LLR| >= `FROZEN_THR`.

    """
    pauli = np.asarray(ctx.channel_llr_base)[: ctx.num_mech_pauli]
    priors = {
        "a Pauli prior (channel_llr_base)": pauli,
        "a static loss prior (cond_llr)": np.asarray(ctx.cond_llr),
    }
    for name, llr in priors.items():
        worst = float(np.abs(llr).max(initial=0.0))
        if worst >= FROZEN_THR:
            raise ValueError(
                f"{name} of the context has |llr| {worst:.1f} >= FROZEN_THR "
                f"({FROZEN_THR}): the decoder would read it as a frozen mechanism, "
                f"one the shot rules out (INVARIANTS.md #4b)"
            )


def loss_masks(
    ctx: FactorGraph,
    meas_lost: npt.ArrayLike,
    *,
    blend_alpha: float,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """
    Mask one batch: its loss flags to its starting channel LLRs and the wires
    each shot loses.

    Args:
        ctx: the decoder's factor graph.
        meas_lost: bool `[n_shots, n_meas]`, True where lost; its columns are
            the absolute measurement indices `mech_meas` and `wire_meas` hold.
        blend_alpha: the decoder's loss blend, at which the all-round
            mechanisms' open LLR (`all_llr`) is blended with `cond_llr`.

    Returns:
        `(channel_llr, wire_active)`: float32 `[n_shots, n_mech]` the starting
        LLRs, unopened loss mechanisms at `BIG_LLR`; bool `[n_wire, n_shots]`,
        True where the wire's measurement was lost (the wires the GPU sweep runs).

    Raises:
        ValueError: If `meas_lost` is not `[n_shots, ctx.num_measurements]`.

    """
    meas_lost = np.asarray(meas_lost, dtype=bool)
    if meas_lost.ndim != 2 or meas_lost.shape[1] != ctx.num_measurements:
        raise ValueError(
            f"meas_lost of shape {meas_lost.shape}; this DEM's circuit has "
            f"{ctx.num_measurements} measurements: the DEM and the sampler disagree "
            f"about the circuit, and decoding would mask the wrong mechanisms"
        )
    n_P = ctx.num_mech_pauli
    open_llr = np.array(ctx.cond_llr, dtype=np.float32)
    every_round = np.asarray(ctx.all_mech, dtype=np.int64) - n_P
    if blend_alpha > 0.0 and every_round.size:
        v = np.asarray(ctx.all_llr, dtype=np.float32)
        if blend_alpha < 1.0:
            open_llr[every_round] = (
                blend_alpha * v + (1.0 - blend_alpha) * open_llr[every_round]
            )
        else:
            open_llr[every_round] = v
    is_open = meas_lost[
        :, np.asarray(ctx.mech_meas, dtype=np.int64)
    ]  # bool `[n_shots, n_mech_loss]`
    channel_llr = np.tile(ctx.channel_llr_base, (meas_lost.shape[0], 1)).astype(
        np.float32, copy=False
    )
    channel_llr[:, n_P:] = np.where(is_open, open_llr, channel_llr[:, n_P:])
    wire_meas = np.asarray(ctx.wire_meas, dtype=np.int64)
    return channel_llr, meas_lost[:, wire_meas].T.copy()


def llr_to_priors(llr: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Turn channel LLRs into probabilities, `p = sigmoid(-llr)`.

    Clipped so `BIG_LLR` mechanisms land near 0 rather than at exactly 0,
    which would make downstream log-odds infinite.

    Args:
        llr: the channel LLRs, any shape.

    Returns:
        float64 of `llr`'s shape, in `[1e-12, 1 - 1e-12]`.

    """
    llr = np.asarray(llr, dtype=np.float64)
    return cast(
        "npt.NDArray[np.float64]",
        np.clip(1.0 / (1.0 + np.exp(np.clip(llr, -700, 700))), 1e-12, 1.0 - 1e-12),
    )


def ip_priors(llr: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Turn channel LLRs into the IP's probabilities: `llr_to_priors`, with
    frozen mechanisms (`llr >= FROZEN_THR`) at exactly 0.

    `ip.ip_rescue` pins a p == 0 variable to 0, so the solver never uses a
    mechanism the shot rules out; at `llr_to_priors`' clipped value it would
    cost only weight 20.

    Args:
        llr: the channel LLRs, any shape.

    Returns:
        float64 of `llr`'s shape: `llr_to_priors(llr)`, 0 where
        `llr >= FROZEN_THR`.

    """
    p = llr_to_priors(llr)
    p[np.asarray(llr) >= FROZEN_THR] = 0.0
    return p


def override_priors(
    masked: npt.NDArray[np.float32], channel_llr: npt.ArrayLike
) -> npt.NDArray[np.float32]:
    """
    Check per-shot priors that replace the masked ones.

    An override may move any live prior and freeze more, but never reopen a
    mechanism the masking froze: it is impossible on the shot.

    Args:
        masked: float32 `[n_shots, n_mech]` the masking's channel LLRs.
        channel_llr: `[n_shots, n_mech]` the caller's channel LLRs.

    Returns:
        float32 `[n_shots, n_mech]` `channel_llr`, C-contiguous.

    Raises:
        ValueError: If `channel_llr` is not of `masked`'s shape, is not
            finite, or reopens a mechanism the masking froze.

    """
    llr = np.ascontiguousarray(channel_llr, dtype=np.float32)
    if llr.shape != masked.shape:
        raise ValueError(
            f"per-shot priors of shape {llr.shape}; the masking gives {masked.shape}"
        )
    if not np.isfinite(llr).all():
        raise ValueError(
            "per-shot priors must be finite: freeze a mechanism at BIG_LLR"
        )
    reopened = (masked >= FROZEN_THR) & (llr < FROZEN_THR)
    if reopened.any():
        b, c = np.argwhere(reopened)[0]
        raise ValueError(
            f"per-shot priors reopen {int(reopened.sum())} mechanism(s) the loss "
            f"masking froze (first: shot {b}, mechanism {c}); a frozen mechanism is a "
            f"mechanism this shot's measurements rule out (INVARIANTS.md #4b)"
        )
    return llr


__all__ = [
    "BIG_LLR",
    "FROZEN_THR",
    "check_priors",
    "ip_priors",
    "llr_to_priors",
    "loss_masks",
    "override_priors",
]
