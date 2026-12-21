"""
The model's shots at one point of the memory with atom loss, decoded: the
model's side of the check against QEC-Atom's tableau sampler (`anchor_table`).

    python -m scripts.shot_weight.anchor --gpu 0 --basis Z --per 0.0025 --shots 16000

Draws `--shots` shots at `--per` from the linear approximation DEM
(`loss_model`), checks them against their labels, weighs them (`loss_weight`),
and decodes them with the shipped cascade and the lossy full-shot ML decoder
(`decode`). Writes `<out>/<tag>_n<shots>_s<seed>.npz` (`record_name`) with the
shots, their weights and atoms lost, both decoders' predictions, the ML's
`ml_sure`, the accepting read (`tier`) and the reads' `labels`. Needs a GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.shot_weight import decode, loss_design, loss_model, loss_weight
from scripts.shot_weight.store import NONE, LossShard

#: The sampler's seed of the study's anchor points.
SEED = 20261126
#: Where the records go, from the repository root.
OUT = loss_design.ROOT / "anchor"


@dataclasses.dataclass(frozen=True)
class Point:
    """One rate as a design (`decode.Cascade`): every Pauli and loss rate at `per`."""

    per: float

    def rate(self, lo: int) -> float:
        """Give the Pauli rate: the point's."""
        del lo
        return self.per

    def loss_rate(self, lo: int) -> float:
        """Give the loss rate: the point's."""
        del lo
        return self.per

    def experiment(self, basis: str, lo: int) -> Any:
        """Give the memory with atom loss at the point's rate."""
        del lo
        return loss_model.experiment(basis, self.per)


def record_name(basis: str, per: float, shots: int, seed: int = SEED) -> str:
    """Name the record of `shots` model shots at a point."""
    return f"{loss_model.tag(basis, per)}_n{shots}_s{seed}.npz"


def draw(
    basis: str, per: float, shots: int, seed: int = SEED, chunk: int = 4000
) -> tuple[LossShard, loss_weight.LossWeights]:
    """
    Draw labeled model shots at a point, each with its weight.

    Args:
        basis: the memory, "Z" or "X".
        per: the physical error rate.
        shots: the shots.
        seed: the sampler's seed.
        chunk: shots a draw (the draws of one seed differ with it).

    Returns:
        The shots, and their weights (`loss_weight.greedy_weight`).

    Raises:
        ValueError: If a shot's labels do not reproduce it
            (`loss_model.check_batch`).

    """
    model = loss_model.LossDem.of(loss_model.experiment(basis, per).circuit)
    moves = model.move_set()
    sampler = loss_model.LossSampler(model, seed)
    batches, weights = [], []
    for lo in range(0, shots, chunk):
        b = sampler.sample(min(chunk, shots - lo))
        loss_model.check_batch(model, b)
        batches.append(b)
        weights.append(loss_weight.greedy_weight(moves, b.pauli, b.gauge))
    b = loss_model.LossBatch.stack(batches)
    w = loss_weight.LossWeights(
        *(
            np.concatenate([getattr(x, f.name) for x in weights])
            for f in dataclasses.fields(loss_weight.LossWeights)
        )
    )
    shard = LossShard(
        det=b.det,
        obs=b.obs,
        pauli=b.pauli,
        weight=w.weight,
        drawn=np.diff(b.pauli.indptr).astype(np.int64),
        meta={"name": record_name(basis, per, shots, seed), "basis": basis},
        lost=b.lost,
        locations=b.locations,
        coins=b.coins,
        atoms=b.atoms,
        absorbed=w.absorbed,
        in_class=w.in_class,
    )
    return shard, w


def run(a: argparse.Namespace) -> Path:
    """Draw, decode and write one point's record; give its path."""
    out: Path = a.out / record_name(a.basis, a.per, a.shots, a.seed)
    t0 = time.time()
    shard, w = draw(a.basis, a.per, a.shots, a.seed, a.chunk)
    print(
        f"[anchor] {shard.n} model shots at {a.basis} {a.per}: "
        f"{time.time() - t0:.0f} s; weight {shard.weight.mean():.2f}, atoms "
        f"{shard.atoms.mean():.1f}, in_class {shard.in_class.mean():.4f}",
        flush=True,
    )
    ml = decode.ML(a.basis, loss=True)
    ml_rec = ml.decode(shard)
    del ml
    import torch

    torch.cuda.empty_cache()
    print(f"[anchor] ML {ml_rec.meta['config']}: wrong {int(ml_rec.wrong.sum())}")
    cascade = decode.Cascade(a.basis, 0, a.config, loss=True, design=Point(a.per))
    bp_rec = cascade.decode_within_memory(shard, batch=a.batch)
    labels = decode.stage_labels(a.config)
    none = bp_rec.tier == NONE
    print(
        f"[anchor] BP {cascade.name}: wrong accepts "
        f"{int((bp_rec.wrong & ~none).sum())}, unaccepted {int(none.sum())}",
        flush=True,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        det=np.packbits(shard.det, axis=1),
        obs=shard.obs,
        lost=np.packbits(shard.lost, axis=1),
        weight=shard.weight,
        atoms=shard.atoms,
        drawn=shard.drawn,
        in_class=shard.in_class,
        rank=w.rank,
        free=w.free,
        ml_pred=ml_rec.pred,
        ml_sure=ml_rec.sure,
        bp_pred=bp_rec.pred,
        tier=bp_rec.tier,
        labels=np.array(labels),
    )
    return out


def main() -> None:
    """Run one point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpu", required=True, help="the card (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--basis", default="Z", choices=loss_design.BASES)
    ap.add_argument("--per", type=float, required=True)
    ap.add_argument("--shots", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--chunk", type=int, default=4000, help="shots a draw")
    ap.add_argument("--config", default=decode.CONFIG, help="the shipped cascade")
    ap.add_argument("--batch", type=int, default=250, help="shots a cascade call")
    ap.add_argument("--out", type=Path, default=OUT, help="the records' folder")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    print(f"[anchor] wrote {run(a)}", flush=True)


if __name__ == "__main__":
    main()
