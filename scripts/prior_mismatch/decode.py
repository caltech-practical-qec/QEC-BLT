"""
Decoding the study's whole 12-round shots under one arm, on one card.

`load_cascade` gives the arm's cascade (the shipped config `CONFIG`, every
stage unless `STAGES` cuts it), `decode_blocks` decodes blocks of prepared
shots with it, and `ArmDecoder` keeps it on the card.

The engines of a long cascade on whole shots may not fit on one card together.
The cascade can then run a SEGMENT of consecutive stages at a time
(`segment_of`), each on the shots the earlier ones did not accept, and a
segment is rebuilt when the card runs short. Neither changes a decode: a GPU
stage receives only the unaccepted shots' inputs, and a shot decodes the same
in any batch and on a fresh engine. `oracle_arms anchor` checks this.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import oracle

#: The shipped config the study decodes with (the vote relay, BP8), named
#: explicitly so that it does not follow `alg_decoder.config.TUNED`.
CONFIG = "loss_relay_vote_8ms_2026_11"
#: Its stages the study runs, in cascade order, or None for every stage (every
#: read of the relay). A shot none of them accepts goes to the ML full-shot
#: decoder (`fallback`).
STAGES: tuple[str, ...] | None = None
#: The command lines' default for `--stages`.
STAGES_ARG = list(STAGES) if STAGES else ["all"]
#: The label of a shot no stage accepted (`alg_decoder.protocol`).
NONE = "none"
#: Free card memory, in GB, below which a segment is rebuilt before a batch:
#: room for the engines of a batch that reaches two more late stages.
MIN_FREE_GB = 2.5
Array = npt.NDArray[Any]
#: A segment of the cascade: its first stage and one past its last (None: to
#: the end). `WHOLE` is the cascade uncut.
Segment = tuple[int, int | None]
WHOLE: Segment = (0, None)


def cascade_name(
    name: str, stages: Sequence[str] | None, relay_seed: int | None = None
) -> str:
    """
    Name a cascade for its records' directory.

    Args:
        name: the shipped config's name, or "tuned".
        stages: the stages kept, or None for all.
        relay_seed: the relays' seed in place of the config's (`load_cascade`).

    Returns:
        The config's name, the last stage kept when the cascade is cut, and
        `_seed<relay_seed>` when one is given.

    """
    from alg_decoder import config

    full = config.TUNED if name == "tuned" else name
    seed = "" if relay_seed is None else f"_seed{relay_seed}"
    if stages is None:
        return full + seed
    kept = config.cut(config.named(full), stages).decoder.stages
    return f"{full}.to_{kept[-1].name}{seed}"


def accept_labels(name: str, stages: Sequence[str] | None) -> list[str]:
    """
    Give the labels the accepts of a cascade's stages carry.

    Args:
        name: the shipped config's name, or "tuned".
        stages: the stages kept, or None for all.

    Returns:
        Per kept stage, in cascade order, the label a shot it accepts is
        recorded under (`alg_decoder`'s `accept_tier`).

    """
    return [s.label or s.name for s in load_cascade(name, stages).decoder.stages]


def load_cascade(
    name: str = CONFIG,
    stages: Sequence[str] | None = STAGES,
    oracle_arm: bool = False,
    relay_seed: int | None = None,
) -> Any:
    """
    Load the arm's cascade: the stages `stages` of the shipped config `name`;
    for an oracle arm (and S) with the ladder off: blend 0, no soft merge and
    no loss model.

    The soft merge would decode a Pauli mechanism with a live loss twin at the
    static prior, whatever the shot's prior, so it is off for the arms' priors
    to be the ones decoded with. The loss model lives in the ladder's factors.

    Args:
        name: the shipped config's name, or "tuned".
        stages: the stages kept (`alg_decoder.config.cut`), or None for all.
        oracle_arm: turn the ladder off.
        relay_seed: the seed of every seeded stage (None: the config's).

    Returns:
        The `alg_decoder.config.Config`.

    """
    from alg_decoder import config
    from alg_decoder.loss.loss_model import LossModel

    cfg = config.named(name)
    if stages is not None:
        cfg = config.cut(cfg, stages)
    if relay_seed is not None:
        seeded = tuple(
            dataclasses.replace(s, knobs=dataclasses.replace(s.knobs, seed=relay_seed))
            if hasattr(s.knobs, "seed")
            else s
            for s in cfg.decoder.stages
        )
        cfg = dataclasses.replace(
            cfg, decoder=dataclasses.replace(cfg.decoder, stages=seeded)
        )
    if not oracle_arm:
        return cfg
    plain = tuple(
        dataclasses.replace(s, knobs=dataclasses.replace(s.knobs, soft_merge=None))
        if getattr(s.knobs, "soft_merge", None) is not None
        else s
        for s in cfg.decoder.stages
    )
    return dataclasses.replace(
        cfg,
        decoder=dataclasses.replace(
            cfg.decoder, stages=plain, blend_alpha=0.0, loss_model=LossModel()
        ),
    )


def segment_of(cfg: Any, lo: int, hi: int | None) -> Any:
    """
    The cascade's stages `lo` to `hi - 1` as a cascade of their own.

    Args:
        cfg: the cascade.
        lo: the first stage.
        hi: one past the last stage (None: to the end).

    Returns:
        The config.

    Raises:
        ValueError: If the cascade has a CPU stage, which hands the next a
            carry, so a cut would change the decode.

    """
    if (lo, hi) == WHOLE:
        return cfg
    if any(not s.kind.startswith("gpu_") for s in cfg.decoder.stages):
        raise ValueError("a cascade with a CPU stage cannot be cut")
    stages = cfg.decoder.stages[lo:hi]
    return dataclasses.replace(
        cfg,
        decoder=dataclasses.replace(
            cfg.decoder, stages=type(cfg.decoder.stages)(stages)
        ),
        execution=dataclasses.replace(
            cfg.execution,
            stages={s.name: cfg.execution.stages[s.name] for s in stages},
        ),
    )


class ArmDecoder:
    """
    One arm's cascade on one card, a segment of it at a time.

    Asking for another segment, or running short of memory, drops the one on
    the card and builds anew; a build does not change a decode. `builds`
    counts them and `least_free_gb` is the least free card memory seen after a
    decode.

    Args:
        ctx: the point's `DemContext` (`points.load_context`).
        cascade: the arm's cascade (`load_cascade`).

    """

    def __init__(self, ctx: Any, cascade: Any) -> None:
        self.ctx = ctx
        self._whole = cascade
        self._on_card: tuple[Segment, Any] | None = None
        self._calls = 0
        self.builds = 0
        self.least_free_gb = float("inf")

    def _build(self, segment: Segment) -> Any:
        from alg_decoder.decoder import Decoder, has_gpu
        from alg_decoder.device import free_device_memory
        from alg_decoder.stages.gpu import t1_chunk_scale

        self._on_card = None
        free_device_memory()
        cfg = segment_of(self._whole, *segment)
        # chunk width as the full-shot adapter sets it; execution only
        scale = t1_chunk_scale() if has_gpu(cfg) else 1
        dec = Decoder(cfg, self.ctx, t1_chunk_scale=scale)
        self._on_card, self._calls = (segment, dec), 0
        self.builds += 1
        return dec

    def release(self) -> None:
        """Drop the engines on the card; the next decode builds anew."""
        from alg_decoder.device import free_device_memory

        self._on_card = None
        free_device_memory()

    def decode(
        self,
        det: Array,
        lost: Array,
        llr: Any,
        segment: Segment = WHOLE,
    ) -> Any:
        """
        Decode one batch (`Decoder.decode`, unprojected).

        Args:
            det: the shots' detector values.
            lost: their lost measurements.
            llr: their per-shot priors, or None.
            segment: the stages to decode with, `(first, one past the last)`;
                `(0, None)` is the whole cascade.

        Returns:
            The decoder's output.

        """
        import cupy

        short = cupy.cuda.Device().mem_info[0] < MIN_FREE_GB * 2**30
        if (
            self._on_card is None
            or self._on_card[0] != segment
            or (short and self._calls >= 2)
        ):
            self._build(segment)
        self._calls += 1
        assert self._on_card is not None  # built above
        try:
            out = self._on_card[1].decode(det, lost, channel_llr=llr, project=False)
            free = cupy.cuda.Device().mem_info[0] / 2**30
            self.least_free_gb = min(self.least_free_gb, free)
            return out
        except (
            cupy.cuda.memory.OutOfMemoryError,
            cupy.cuda.runtime.CUDARuntimeError,
        ) as err:
            out_of_memory = isinstance(err, cupy.cuda.memory.OutOfMemoryError) or (
                "cudaErrorMemoryAllocation" in str(err)
            )
            if not out_of_memory:
                raise
        # outside the handler: its traceback's frames held the engines
        return self._build(segment).decode(det, lost, channel_llr=llr, project=False)


def segments(cuts: Sequence[int]) -> list[Segment]:
    """The cascade's segments when a new one starts at each stage of `cuts`."""
    starts = [0, *cuts]
    return list(zip(starts, [*starts[1:], None], strict=True))


def inputs(ctx: Any, blk: Any) -> tuple[Array, Array]:
    det = np.unpackbits(blk["det"], axis=1, count=int(ctx.num_detectors))
    lost = np.unpackbits(blk["lost"], axis=1, count=int(ctx.num_measurements))
    return det.astype(np.uint8), lost.astype(bool)


def static_priors(ctx: Any, lost: Array) -> Array:
    """
    The blend-0 masking in the DEM's mechanism order: every mechanism of a
    lost measurement open at its static prior, the rest frozen.
    """
    n_p = int(ctx.num_mech_pauli)
    llr = np.empty((len(lost), int(ctx.num_mech)), dtype=np.float32)
    llr[:, :n_p] = np.asarray(ctx.pauli_llr, np.float32)
    is_open = lost[:, np.asarray(ctx.mech_meas, np.int64)]
    llr[:, n_p:] = np.where(
        is_open, np.asarray(ctx.cond_llr, np.float32), oracle.BIG_LLR
    )
    return llr


def shots(out: Any) -> tuple[Array, Array, Array]:
    """
    A decode's per-shot record: prediction, accepting stage, and the
    iterations to the accept where the decoder records them (else -1).
    """
    it = getattr(out.result, "accept_iters", None)
    return (
        out.obs.astype(bool),
        np.asarray(out.result.accept_tier).astype("U32"),
        (np.full(len(out.obs), -1) if it is None else np.asarray(it)).astype(np.int32),
    )


def decode_blocks(
    dec: ArmDecoder,
    blks: list[Any],
    mk: tuple[float, float] | None,
    batch: int,
    cuts: tuple[int, ...] = (),
    turn_on: Callable[[int, list[int], Array], Array] | None = None,
) -> list[dict[str, Array]]:
    """
    Decode blocks under one arm.

    With `cuts` the cascade runs a segment at a time: stages `0` to
    `cuts[0] - 1` on every shot, the next segment on the shots those did not
    accept, and so on; the result is the whole cascade's (`anchor` checks it).

    Args:
        dec: the arm's cascade.
        blks: the blocks (`prep`'s arrays).
        mk: the arm's `(m, k)`, or None for no per-shot priors.
        batch: shots per decode call.
        cuts: the stages at which a new segment starts, ascending.
        turn_on: with `mk`, maps a block's number, its shots in the call and
            their priors to the priors decoded with (arm `Eall`: `complete`).

    Returns:
        Per block its `pred`, `tier` and `iters`.

    """
    ctx = dec.ctx
    data = [inputs(ctx, blk) for blk in blks]
    blocks = [oracle.Block.load(blk) for blk in blks]
    recs = [
        {
            "pred": np.zeros(blk["obs"].shape, dtype=bool),
            "tier": np.full(len(det), NONE, dtype="U32"),
            "iters": np.full(len(det), -1, dtype=np.int32),
        }
        for blk, (det, _) in zip(blks, data, strict=True)
    ]
    todo = [np.arange(len(det)) for det, _ in data]
    for segment in segments(cuts):
        at = [(b, int(i)) for b, idx in enumerate(todo) for i in idx]
        for lo in range(0, len(at), batch):
            rows = at[lo : lo + batch]
            by_block: dict[int, list[int]] = {}
            for b, i in rows:
                by_block.setdefault(b, []).append(i)
            llr = None
            if mk is not None:
                parts = [
                    blocks[b].select(i).priors(ctx, *mk) for b, i in by_block.items()
                ]
                if turn_on is not None:
                    parts = [
                        turn_on(b, i, part)
                        for (b, i), part in zip(by_block.items(), parts, strict=True)
                    ]
                llr = np.concatenate(parts)
            out = dec.decode(
                np.concatenate([data[b][0][i] for b, i in by_block.items()]),
                np.concatenate([data[b][1][i] for b, i in by_block.items()]),
                llr,
                segment,
            )
            for (b, i), pred, tier, iters in zip(rows, *shots(out), strict=True):
                recs[b]["pred"][i], recs[b]["tier"][i] = pred, tier
                recs[b]["iters"][i] = iters
        todo = [idx[recs[b]["tier"][idx] == NONE] for b, idx in enumerate(todo)]
    return recs
