"""
Decode the sub-layer order test's blocks with one arm's decoder, BP alone to
its last read, on one card.

    python -m scripts.fpga_estimates.order_decode --shots <runs/prior_mismatch> \
        --records <records> --arm A --basis Z --per 0.0025 --gpu 0

One record per block under `<records>/<arm>/<point>/`; a block already
recorded is skipped, so a run resumes. A `--records` inside the run directory
is refused. An arm's directory holds the records of one writer
(`order_shots.IDENTITY`): a run into one whose records name another is refused.

`--relay-batch` (every stage's relay batch) and `--batch` (shots a decode
call) affect execution only: a shot decodes the same in any batch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.fpga_estimates import order_shots as shots
from scripts.fpga_estimates import order_variant as variant


def decoder_tree(module_file: str | Path) -> dict[str, Any]:
    """
    Name the code a module is imported from: its git tree's commit, and
    whether that tree has uncommitted or untracked changes under `src/`.

    Outside a git tree (a container image), `QEC_DECODER_COMMIT` names the
    commit and `QEC_DECODER_DIRTY` ("1") whether `src/` had changes.

    Args:
        module_file: the module's `__file__` (`alg_decoder.__file__`).

    Returns:
        `{"commit": <HEAD>, "dirty": <bool>}`.

    Raises:
        RuntimeError: Outside a git tree without `QEC_DECODER_COMMIT`.

    """

    def git(cwd: Path, *args: str) -> str:
        try:
            done = subprocess.run(
                ["git", "-C", str(cwd), *args], capture_output=True, text=True
            )
        except OSError as err:  # no git at all
            raise RuntimeError(f"no git to name {module_file}'s commit") from err
        if done.returncode:
            raise RuntimeError(
                f"{module_file} is not in a git tree, so no commit names it: "
                f"git {' '.join(args)}: {done.stderr.strip()}"
            )
        return done.stdout.strip()

    try:
        top = Path(
            git(Path(module_file).resolve().parent, "rev-parse", "--show-toplevel")
        )
    except RuntimeError:
        commit = os.environ.get("QEC_DECODER_COMMIT")
        if not commit:
            raise
        return {"commit": commit, "dirty": os.environ.get("QEC_DECODER_DIRTY") == "1"}
    return {
        "commit": git(top, "rev-parse", "HEAD"),
        "dirty": bool(git(top, "status", "--porcelain", "--", "src")),
    }


def others(folders: list[Path], mine: tuple[Any, ...]) -> list[str]:
    """
    Name the records that name another `order_shots.IDENTITY` than `mine`.

    Args:
        folders: an arm's record folders, one a point.
        mine: the identity this run writes.

    Returns:
        A point's name and its blocks (`order_shots.name_blocks`), one item a
        point.

    """
    said = []
    for folder in folders:
        names = [
            p.name
            for p in sorted(folder.glob("block_*.npz"))
            if shots.record_identity(p) != mine
        ]
        if names:
            said.append(f"{folder.name} {shots.name_blocks(names)}")
    return said


def inside(path: Path, top: Path) -> bool:
    """Tell whether `path` is `top` or lies under it, links resolved."""
    path, top = Path(path).resolve(), Path(top).resolve()
    return path == top or top in path.parents


def decode_shots(
    dec: Any, det: shots.Array, lost: shots.Array, batch: int
) -> dict[str, shots.Array]:
    """
    Decode shots, `batch` a call.

    A shot decodes the same in any batch, so `batch` affects execution only.

    Args:
        dec: the `alg_decoder.decoder.Decoder`.
        det: uint8 `[n, n_det]` the detector values.
        lost: bool `[n, n_meas]` the lost measurements.
        batch: shots per decode call.

    Returns:
        `pred` bool `[n, n_obs]` and `tier`, the accepting read's label
        (`order_shots.NONE` where no read accepted).

    """
    pred, tier = [], []
    for lo in range(0, len(det), batch):
        # project: observables computed on the GPU, the same accepts and answers
        out = dec.decode(det[lo : lo + batch], lost[lo : lo + batch], project=True)
        pred.append(out.obs.astype(bool))
        tier.append(np.asarray(out.result.accept_tier).astype("U32"))
    return {"pred": np.concatenate(pred), "tier": np.concatenate(tier)}


def write_record(folder: Path, name: str, meta: dict[str, Any], rec: Any) -> None:
    """Write one block's record, whole or not at all."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, meta=np.array(json.dumps(meta)), pred=rec["pred"], tier=rec["tier"]
        )
    tmp.replace(folder / name)


def main() -> None:
    """Decode the blocks asked for."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=Path, required=True, help="runs/prior_mismatch")
    ap.add_argument("--tag", default="fig2")
    ap.add_argument("--records", type=Path, required=True, help="where records go")
    ap.add_argument("--arm", required=True, help="A to D, or the arm's name")
    ap.add_argument("--config", default=variant.CONFIG)
    ap.add_argument("--basis", choices=shots.BASES, required=True)
    ap.add_argument("--per", type=float, required=True, help="the stored rate")
    ap.add_argument("--skip", type=int, default=0, help="blocks to leave out")
    ap.add_argument("--blocks", type=int, help="one past the last block")
    ap.add_argument("--batch", type=int, default=500, help="shots a decode call")
    ap.add_argument("--relay-batch", type=int, help="every stage's relay batch")
    ap.add_argument("--group", type=int, default=8, help="blocks read at a time")
    ap.add_argument("--gpu", required=True)
    a = ap.parse_args()
    if inside(a.records, a.shots):
        raise SystemExit(f"--records {a.records} is inside --shots, which is only read")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    import alg_decoder
    from alg_decoder import config
    from alg_decoder.decoder import Decoder

    arm = variant.arm(a.arm)
    cfg = variant.cascade(arm.letter, a.config, a.relay_batch)
    digest = config.digest(cfg.decoder)
    tree = decoder_tree(alg_decoder.__file__)
    meta = {
        "config": a.config,
        **variant.describe(arm.letter, cfg),
        "decoder_digest": digest,
        **tree,
    }
    point = shots.point_dir(a.shots, a.basis, a.per, a.tag)
    out = shots.record_dir(a.records, arm.folder, point)
    # the arm at every point: `order_score` takes one writer across them
    folders = sorted(p for p in out.parent.glob("*") if p.is_dir())
    foreign = others(folders, shots.identity(meta))
    if foreign:
        raise SystemExit(
            f"{out.parent} holds records of another decoder or tree than this one "
            f"(commit {tree['commit'][:12]}, src/ dirty {tree['dirty']}, digest "
            f"{digest[:12]}): {'; '.join(foreign)}; give another --records"
        )
    todo = [
        p for p in shots.blocks(point)[a.skip : a.blocks] if not (out / p.name).exists()
    ]
    head = f"[order {arm.letter} {a.basis} {a.per:g}]"
    print(
        f"{head} arm {arm.letter} ({arm.name}: {arm.what}), digest {digest[:12]}, "
        f"tree {tree['commit'][:12]}{' (src/ dirty)' if tree['dirty'] else ''}; "
        f"{len(todo)} blocks"
    )
    if not todo:
        print(f"DECODE {arm.letter} {a.basis} {a.per:g} DONE", flush=True)
        return
    ctx = shots.load_context(a.shots, a.basis, a.per)
    # every stage is a relay: the BP stages' chunk widening reads no stage
    dec = Decoder(cfg, ctx, t1_chunk_scale=1)
    labels = variant.labels(cfg)
    key_at = [i for i, r in enumerate(variant.reads(cfg)) if r in variant.KEY_READS]
    t0 = time.time()
    n = wrong = 0
    by_read = np.zeros(len(labels) + 1, dtype=np.int64)
    for g in range(0, len(todo), a.group):
        paths = todo[g : g + a.group]
        data = [shots.inputs(ctx, path) for path in paths]
        sizes = np.cumsum([0] + [len(d[0]) for d in data])
        whole = decode_shots(
            dec,
            np.concatenate([d[0] for d in data]),
            np.concatenate([d[1] for d in data]),
            a.batch,
        )
        for k, (path, (_, _, obs)) in enumerate(zip(paths, data, strict=True)):
            rec = {name: v[sizes[k] : sizes[k + 1]] for name, v in whole.items()}
            idx = shots.read_index(rec["tier"], labels)
            n += len(idx)
            by_read += np.bincount(idx, minlength=len(labels) + 1)
            wrong += int(((idx < len(labels)) & (rec["pred"] != obs).any(1)).sum())
            write_record(out, path.name, meta, rec)
        done = np.cumsum(by_read[:-1])
        shares = " ".join(f"{labels[i]} {100 * done[i] / n:.1f}%" for i in key_at)
        print(
            f"{head} to {paths[-1].name}: {n} shots, {time.time() - t0:.0f} s, "
            f"accepted by {shares}, unaccepted {by_read[-1]}, wrong accepts {wrong}",
            flush=True,
        )
    print(f"DECODE {arm.letter} {a.basis} {a.per:g} DONE", flush=True)


if __name__ == "__main__":
    main()
