"""
The two decoders on a shard.

`Cascade` is a shipped BP cascade (`CONFIG` by default) decoded with the bin's
own priors, the accepting stage kept per shot. A stage receives nothing from the
stages before it, so the record cut after stage k is the decode of the first k
stages (`report`). With atom loss (`loss=True`) it runs as shipped and takes the
shot's loss flags; on a lossless DEM it runs in its `lossless` variant.

`ML` is the full-shot ML decoder of the memory. It answers every shot; the
record keeps per shot whether the smallest observable logit clears `MARGIN`,
the margin of the BLT pre-filter. The Pauli-only (lossless) decode path needs
model weights that are not released.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from scripts.shot_weight import loss_design, loss_model, weight
from scripts.shot_weight.store import NONE, LossShard, Record, Shard

#: The shipped BP cascade, named explicitly so that a change of
#: `alg_decoder.config.TUNED` leaves the study's decode unchanged.
CONFIG = "loss_relay_vote_8ms_2026_11"
#: The full-shot model of a memory (`src/ml_decoder/configs/<name>.json`),
#: without loss and with it.
ML_CONFIG = "attn_lp_gross144_final_v1_lossless_mem{basis}_large"
LOSS_ML_CONFIG = "attn_lp_gross144_final_v1_lossy_mem{basis}_large"
#: Shots per ML decode call: the ML entry's width in the shipped full-shot cascades.
ML_WIDTH = 512
#: The margin on the observable logits of the shipped ML pre-filter: recorded
#: per shot, never used to drop one.
MARGIN = 5.0
#: The ML config's fields that are paths from the repository root.
PATH_FIELDS = ("checkpoint", "code_path", "readout_gauge_fixing")


def lossless(cfg: Any) -> Any:
    """
    Give a cascade's lossless variant: the same stages with the loss blend at
    0 and no soft merge, the two settings the decoder refuses on a lossless
    DEM (both act on loss mechanisms only).

    Args:
        cfg: the `alg_decoder.config.Config`.

    Returns:
        The variant.

    """
    stages = tuple(
        dataclasses.replace(s, knobs=dataclasses.replace(s.knobs, soft_merge=None))
        if getattr(s.knobs, "soft_merge", None) is not None
        else s
        for s in cfg.decoder.stages
    )
    return dataclasses.replace(
        cfg, decoder=dataclasses.replace(cfg.decoder, stages=stages, blend_alpha=0.0)
    )


def stage_names(name: str = CONFIG) -> list[str]:
    """Give the stages of the shipped config `name`, in cascade order."""
    from alg_decoder import config

    return [s.name for s in config.named(name).decoder.stages]


def stage_labels(name: str = CONFIG) -> list[str]:
    """Give the label each stage's accepts carry (`accept_tier`), in cascade order."""
    from alg_decoder import config

    return [s.label or s.name for s in config.named(name).decoder.stages]


def out_of_memory(err: BaseException) -> bool:
    """
    Tell whether an exception is the card running out of memory (cupy's
    pool, a CUDA graph that cannot be instantiated, or torch's allocator).
    """
    name = type(err).__name__
    text = str(err)
    return (
        name == "OutOfMemoryError"
        or "cudaErrorMemoryAllocation" in text
        or "out of memory" in text.lower()
    )


@functools.cache
def decoder_tree() -> str:
    """
    Give the commit of the tree `alg_decoder` is imported from, "+dirty" when
    its `src/` has changes; `QEC_DECODER_COMMIT` where the tree is not a git
    checkout (a container's image), "" when neither is known.
    """
    import alg_decoder

    root = Path(alg_decoder.__file__).resolve().parents[2]

    def git(*args: str) -> str:
        try:
            out = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:  # no git at all
            return ""
        return out.stdout.strip() if out.returncode == 0 else ""

    head = git("rev-parse", "HEAD")
    if not head:
        return os.environ.get("QEC_DECODER_COMMIT", "")
    return head + ("+dirty" if git("status", "--porcelain", "--", "src") else "")


class Cascade:
    """
    The tuned cascade on one bin's DEM: its lossless variant on the memory
    without loss, the cascade as shipped on the memory with atom loss.

    Args:
        basis: the memory, "Z" or "X".
        lo: the bin's lowest weight.
        name: the shipped config's name.
        loss: the bin is of the memory with atom loss.
        design: the design of a bin with atom loss (default `loss_design`);
            the decoder takes its model at the design's rates.

    """

    @staticmethod
    def config_name(name: str = CONFIG) -> str:
        """Give the shipped config's own name ("tuned" resolved)."""
        from alg_decoder import config

        return config.TUNED if name == "tuned" else name

    def __init__(
        self,
        basis: str,
        lo: int,
        name: str = CONFIG,
        loss: bool = False,
        design: Any = None,
    ) -> None:
        from alg_decoder import config, problem
        from alg_decoder.decoder import Decoder, has_gpu
        from alg_decoder.stages.gpu import t1_chunk_scale

        cfg = config.named(name)
        self.name = self.config_name(name)
        self.digest = config.digest(cfg.decoder)
        self.loss = loss
        design = loss_design if loss and design is None else design
        self.point = (
            (design.rate(lo), design.loss_rate(lo)) if loss else (weight.rate(lo), 0.0)
        )
        circuit = (
            design.experiment(basis, lo)
            if loss
            else weight.experiment(basis, weight.rate(lo))
        ).circuit
        self.context = problem.circuit_dem(circuit)
        # the BP stages' chunk width on this card: execution only
        scale = t1_chunk_scale() if has_gpu(cfg) else 1
        self._build: Callable[[], Any] = lambda: Decoder(
            cfg if loss else lossless(cfg), self.context, t1_chunk_scale=scale
        )
        self._decoder: Any = self._build()

    def unload(self) -> None:
        """Drop the stages and return their device memory. Idempotent."""
        from alg_decoder.device import free_device_memory

        self._decoder = None
        free_device_memory()

    def decode_within_memory(self, shard: Shard, batch: int = 2000) -> Record:
        """
        Decode a shard, halving the decode call where the card runs short.

        A shot decodes the same in any batch, so the record does not depend
        on the batch that fits.

        Args:
            shard: the shots.
            batch: shots per decode call to start from.

        Returns:
            The record (`decode`), its meta's `batch` the one that fit.

        Raises:
            Exception: The card's out-of-memory error, when 125 shots a call
                do not fit either.

        """
        while True:
            try:
                if self._decoder is None:
                    self._decoder = self._build()
                rec = self.decode(shard, batch=batch)
                rec.meta["batch"] = batch
                return rec
            except Exception as err:
                if not out_of_memory(err) or batch <= 125:
                    raise
            # outside the handler: its traceback's frames held the stages
            self.unload()
            batch //= 2

    def decode(
        self, shard: Shard, batch: int = 2000, log: Callable[[str], None] | None = None
    ) -> Record:
        """
        Decode every shot of a shard.

        Args:
            shard: the shots.
            batch: shots per decode call.
            log: takes a progress line, or None.

        Returns:
            The record: per shot the prediction, the accepting stage and its
            iterations.

        """
        n = shard.n
        pred = np.zeros(shard.obs.shape, dtype=bool)
        tier = np.full(n, NONE, dtype="U32")
        iters = np.full(n, -1, dtype=np.int32)
        wall = 0.0
        for lo in range(0, n, batch):
            rows = slice(lo, min(n, lo + batch))
            t0 = time.perf_counter()
            # a lossless DEM takes no loss flags
            lost = shard.lost[rows] if isinstance(shard, LossShard) else None
            if (lost is None) == self.loss:
                raise ValueError("the shard and the cascade are not of one memory")
            out = self._decoder.decode(
                shard.det[rows].astype(np.uint8), lost, project=False
            )
            wall += time.perf_counter() - t0
            pred[rows] = out.obs.astype(bool)
            tier[rows] = out.result.accept_tier
            got = getattr(out.result, "accept_iters", None)
            if got is not None:
                iters[rows] = got
            if log is not None:
                done = rows.stop
                log(
                    f"{done}/{n} shots, {wall:.0f} s, unaccepted "
                    f"{int((tier[:done] == NONE).sum())}"
                )
        meta = {
            "config": self.name,
            "decoder_digest": self.digest,
            "decoder_tree": decoder_tree(),
            "rates": list(self.point),
            "lossless_variant": not self.loss,
            "wall_s": wall,
            "shard": shard.meta.get("name"),
        }
        wrong = (pred != shard.obs).any(1)
        return Record(self.name, pred, wrong, tier, iters, np.ones(n, bool), meta)


class ML:
    """
    The full-shot ML decoder of one memory on the visible card.

    Args:
        basis: the memory, "Z" or "X".
        width: shots per decode call.
        loss: the memory with atom loss, and the model trained on it.

    """

    def __init__(self, basis: str, width: int = ML_WIDTH, loss: bool = False) -> None:
        import ml_decoder
        from ml_decoder.config import FullShotConfig
        from ml_decoder.full_shot import MLFullShotDecoder

        repo = Path(ml_decoder.__file__).resolve().parents[2]
        self.name = (LOSS_ML_CONFIG if loss else ML_CONFIG).format(basis=basis)
        cfg = FullShotConfig.from_json(
            repo / "src" / "ml_decoder" / "configs" / f"{self.name}.json"
        )
        paths: dict[str, Any] = {
            f: str(repo / getattr(cfg, f))
            for f in PATH_FIELDS
            if getattr(cfg, f) is not None and not Path(getattr(cfg, f)).is_absolute()
        }
        cfg = dataclasses.replace(cfg, accept_margin=MARGIN, **paths)
        self.width = width
        self.compile_mode = cfg.runtime.compile_mode
        self.checkpoint = cfg.checkpoint
        # the decoder reads the experiment's tables only, the same at every rate
        exp = (loss_model if loss else weight).experiment(basis, 1e-3)
        self._decoder = MLFullShotDecoder(cfg, exp)
        self._m2d: Any = None
        if loss:
            from qec_atom.circuit_maps import build_m2d_matrix

            self._m2d = build_m2d_matrix(exp.circuit)

    def decode(self, shard: Shard) -> Record:
        """
        Decode every shot of a shard.

        A decode's bits may differ between batch widths
        (`deploy.build.ml_stage`), so every batch has the one width, the last
        one padded with its first shot.

        Args:
            shard: the shots.

        Returns:
            The record: per shot the prediction and whether the smallest
            observable logit clears `MARGIN`.

        """
        from qec_atom.codes.gf2 import or_product
        from qec_atom.data.data_classes import InputData, RecordConvention

        if isinstance(shard, LossShard) != (self._m2d is not None):
            raise ValueError("the shard and the ML decoder are not of one memory")
        n = shard.n
        pred = np.zeros(shard.obs.shape, dtype=bool)
        sure = np.zeros(n, dtype=bool)
        wall = 0.0
        for lo in range(0, n, self.width):
            d = shard.det[lo : lo + self.width]
            k = len(d)
            pad = np.zeros(self.width - k, dtype=np.int64)
            if k < self.width:
                d = np.concatenate([d, d[pad]])
            lost = dirty = None
            if isinstance(shard, LossShard):
                lost = shard.lost[lo : lo + self.width]
                if k < self.width:
                    lost = np.concatenate([lost, lost[pad]])
                # a detector that holds a lost measurement
                dirty = or_product(self._m2d, lost.T).T
            obs, accepted, seconds = self._decoder.predict(
                InputData(
                    meas_lost=lost,
                    det_values=d,
                    det_dirty=dirty,
                    info=[{} for _ in range(self.width)],
                    convention=RecordConvention.FLIP,
                )
            )
            wall += seconds
            pred[lo : lo + k] = np.asarray(obs, bool)[:k]
            sure[lo : lo + k] = np.asarray(accepted, bool)[:k]
        meta = {
            "config": self.name,
            "checkpoint": Path(self.checkpoint).name,
            "width": self.width,
            "compile_mode": self.compile_mode,
            "margin": MARGIN,
            "wall_s": wall,
            "shard": shard.meta.get("name"),
        }
        wrong = (pred != shard.obs).any(1)
        return Record(
            "ml",
            pred,
            wrong,
            np.full(n, "ml", dtype="U32"),
            np.full(n, -1, dtype=np.int32),
            sure,
            meta,
        )
