"""
Decode the study's shards with one of its two decoders on one card: the tuned
BP cascade (`bp`) or the full-shot ML decoder (`ml`)
(`scripts.shot_weight.decode`).

    python -m scripts.shot_weight.decode_shards ml --gpu 0 --loss --basis Z X
    python -m scripts.shot_weight.decode_shards bp --gpu 0 --loss --shards 0/2

One record per shard under `<root>/records/<records>/` (default the decoder's
name); a shard already recorded is skipped, so a run resumes where it stopped
and processes share the shards with `--shards K/N` (every N-th from the K-th).
`--config` picks another shipped cascade than `decode.CONFIG`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from scripts.shot_weight import decode, loss_design, store, weight


def commit() -> str:
    """Give the study's commit; outside git (an image) `QEC_STUDY_COMMIT`, or ""."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # no git at all
        return os.environ.get("QEC_STUDY_COMMIT", "")
    if out.returncode:
        return os.environ.get("QEC_STUDY_COMMIT", "")
    return out.stdout.strip()


def main() -> None:
    """Decode the shards asked for."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("decoder", choices=("bp", "ml"))
    ap.add_argument("--gpu", required=True, help="the card (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--basis", choices=weight.BASES, nargs="+", default=["Z"])
    ap.add_argument("--bins", type=int, nargs="*", help="lowest weights; default all")
    ap.add_argument("--shards", default="0/1", help="K/N: every N-th shard from K")
    ap.add_argument("--first", type=int, help="a bin's first this many shards a memory")
    ap.add_argument("--batch", type=int, default=2000, help="bp: shots a decode call")
    ap.add_argument("--root", type=Path, help="default: the design's")
    ap.add_argument("--loss", action="store_true", help="the part with atom loss")
    ap.add_argument("--config", default=decode.CONFIG, help="bp: the shipped config")
    ap.add_argument("--records", help="the records' folder; default: the decoder")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    loss = a.loss
    design: Any = loss_design if a.loss else weight
    a.root = a.root or design.ROOT
    k, n = (int(v) for v in a.shards.split("/"))
    todo = [
        (basis, lo, path)
        for basis in a.basis
        for lo in a.bins or design.bins()
        for path in store.bin_shards(a.root, basis, lo, design)[: a.first]
    ][k::n]
    decode_paths(
        a.decoder, todo, a.root, a.records or a.decoder, a.config, a.batch, design, loss
    )
    print(f"DECODE {a.decoder} {a.shards} DONE", flush=True)


def decode_paths(
    decoder: str,
    todo: list[tuple[str, int, Path]],
    root: Path,
    records: str,
    config: str,
    batch: int,
    design: Any,
    loss: bool,
) -> list[Path]:
    """
    Decode the shards of `todo` (memory, bin, path) not recorded yet with one decoder.

    Args:
        decoder: "bp" (the cascade `config`) or "ml".
        todo: the shards, grouped by memory and bin for the cascade's sake.
        root: the design's root; records go to `<root>/records/<records>/`.
        records: the records' folder name.
        config: the cascade's shipped config.
        batch: the cascade's shots a decode call to start from.
        design: the shards' design (`weight` or `loss_design`).
        loss: the shards are of the memory with atom loss.

    Returns:
        The records written.

    """
    load = store.LossShard.load if loss else store.Shard.load
    head = commit()
    written = []
    current: tuple[tuple[str, int | None], decode.Cascade | decode.ML] | None = None
    for basis, lo, path in todo:
        out = root / "records" / records / path.name
        if out.exists():
            continue
        # the cascade is built per bin (its priors), the ML per memory
        key = (basis, lo if decoder == "bp" else None)
        if current is None or current[0] != key:
            if current is not None and isinstance(current[1], decode.Cascade):
                current[1].unload()  # the last bin's stages leave the card
            current = None
            t0 = time.perf_counter()
            dec = (
                decode.Cascade(
                    basis, lo, config, loss=loss, design=design if loss else None
                )
                if decoder == "bp"
                else decode.ML(basis, loss=loss)
            )
            current = (key, dec)
            print(f"decoder on {key}: {time.perf_counter() - t0:.1f} s", flush=True)
        shard = load(path)
        dec = current[1]
        if isinstance(dec, decode.Cascade):
            rec = dec.decode_within_memory(shard, batch=batch)
        else:
            rec = dec.decode(shard)
        rec.meta["commit"] = head
        rec.meta["n"] = shard.n
        out.parent.mkdir(parents=True, exist_ok=True)
        rec.save(out)
        written.append(out)
        none = rec.tier == store.NONE
        if rec.meta.get("batch", batch) != batch:
            print(f"  the card ran short: {rec.meta['batch']} shots a call", flush=True)
        print(
            f"{path.name}: {shard.n} shots, {rec.meta['wall_s']:.1f} s "
            f"({1e3 * rec.meta['wall_s'] / shard.n:.1f} ms a shot), wrong "
            f"{int((rec.wrong & ~none).sum())}, unaccepted {int(none.sum())}",
            flush=True,
        )
    return written


if __name__ == "__main__":
    main()
