"""
Decode the study's blocks with the tuned relay decoder, in float or with its
BP messages on a fixed-point grid, BP alone to its last read.

    python -m scripts.bp_quantization.decode --shots <runs/prior_mismatch> \
        --label q8_m --bits 8 --step 0.15748031496 --basis Z --per 0.0025 --gpu 0

Without `--bits` the decoder is the float reference. One record per block goes
under `<point>/knob_<label>/arm_A/`; a block already recorded is skipped, so a
run resumes. A label holds the records of one writer (`shots.IDENTITY`): a run
under a label whose records name another is refused. `--check LABEL` compares
the decode with that label's records instead of writing.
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

from scripts.bp_quantization import shots, variant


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
    Name the records that name another `shots.IDENTITY` than `mine`.

    Args:
        folders: a label's record folders (`shots.record_dir`), one a point.
        mine: the identity this run writes.

    Returns:
        A point's name and its blocks (`shots.name_blocks`), one item a point.

    """
    said = []
    for folder in folders:
        names = [
            p.name
            for p in sorted(folder.glob("block_*.npz"))
            if shots.record_identity(p) != mine
        ]
        if names:
            said.append(f"{folder.parent.parent.name} {shots.name_blocks(names)}")
    return said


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
        `pred` bool `[n, n_obs]`, `tier` the accepting stage's label (`NONE`
        where no stage accepted), `iters` int32 (-1: the relay records none).

    """
    pred, tier = [], []
    for lo in range(0, len(det), batch):
        # project: observables computed on the GPU, the same accepts and answers
        out = dec.decode(det[lo : lo + batch], lost[lo : lo + batch], project=True)
        pred.append(out.obs.astype(bool))
        tier.append(np.asarray(out.result.accept_tier).astype("U32"))
    return {
        "pred": np.concatenate(pred),
        "tier": np.concatenate(tier),
        "iters": np.full(len(det), -1, dtype=np.int32),
    }


def main() -> None:
    """Decode the blocks asked for."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=Path, required=True, help="runs/prior_mismatch")
    ap.add_argument("--tag", default="fig2")
    ap.add_argument("--label", required=True, help="the records' name")
    ap.add_argument("--config", default=variant.CONFIG)
    ap.add_argument("--bits", type=int, help="message bits; float without")
    ap.add_argument("--step", type=float, help="the grid's step, in LLR")
    ap.add_argument("--fraction-bits", type=int, default=0)
    ap.add_argument("--sweep-bits", type=int, help="the sweep's word; float without")
    ap.add_argument("--sweep-step", type=float, help="its step (with --sweep-bits)")
    ap.add_argument("--sweep-table", type=int, default=-1, help="-1 full, 0 max-log")
    ap.add_argument("--strength-step", type=float, default=0.0, help="0: float")
    ap.add_argument("--posterior-bits", type=int, help="default: bits + fraction + 4")
    ap.add_argument("--basis", choices=shots.BASES, required=True)
    ap.add_argument("--per", type=float, required=True)
    ap.add_argument("--skip", type=int, default=0, help="blocks to leave out")
    ap.add_argument("--blocks", type=int, help="one past the last block")
    ap.add_argument("--batch", type=int, default=500, help="shots a decode call")
    ap.add_argument("--group", type=int, default=8, help="blocks read at a time")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--check", help="compare with this label's records, write none")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    import alg_decoder
    from alg_decoder import config
    from alg_decoder.decoder import Decoder, has_gpu
    from alg_decoder.stages.gpu import t1_chunk_scale

    if (a.sweep_bits is None) != (a.sweep_step is None):
        raise SystemExit("--sweep-bits and --sweep-step go together")
    sweep = (
        None if a.sweep_bits is None else (a.sweep_bits, a.sweep_step, a.sweep_table)
    )
    cfg = variant.cascade(
        a.config,
        a.bits,
        a.step,
        a.posterior_bits,
        a.fraction_bits,
        sweep=sweep,
        strength_step=a.strength_step,
    )
    digest = config.digest(cfg.decoder)
    tree = decoder_tree(alg_decoder.__file__)
    what = "float" if a.bits is None else variant.describe(cfg)
    meta = {"config": a.config, "decoder_digest": digest, "quant": what, **tree}
    point = shots.point_dir(a.shots, a.basis, a.per, a.tag)
    out = shots.record_dir(point, a.label)
    todo = shots.blocks(point)[a.skip : a.blocks]
    if a.check:
        ref = shots.record_dir(point, a.check)
        todo = [p for p in todo if (ref / p.name).exists()]
    else:
        # the label at every point: `score` takes one writer across them
        folders = sorted(point.parent.glob(f"*/{out.parent.name}/{out.name}"))
        foreign = others(folders, shots.identity(meta))
        if foreign:
            raise SystemExit(
                f"knob_{a.label} holds records of another decoder or tree than "
                f"this one (commit {tree['commit'][:12]}, src/ dirty "
                f"{tree['dirty']}, digest {digest[:12]}): {'; '.join(foreign)}; "
                "give another --label"
            )
        todo = [p for p in todo if not (out / p.name).exists()]
    head = f"[decode {a.label} {a.basis} {a.per:g}]"
    print(
        f"{head} {a.config} ({what}), digest {digest[:12]}, tree "
        f"{tree['commit'][:12]}{' (src/ dirty)' if tree['dirty'] else ''}; "
        f"{len(todo)} blocks"
    )
    if not todo:
        print(f"DECODE {a.label} {a.basis} {a.per:g} DONE", flush=True)
        return
    ctx = shots.load_context(a.shots, a.basis, a.per)
    dec = Decoder(cfg, ctx, t1_chunk_scale=t1_chunk_scale() if has_gpu(cfg) else 1)
    t0 = time.time()
    n = accepted = wrong = differ = 0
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
            rec = {key: v[sizes[k] : sizes[k + 1]] for key, v in whole.items()}
            ok = rec["tier"] != shots.NONE
            n += len(ok)
            accepted += int(ok.sum())
            wrong += int((ok & (rec["pred"] != obs).any(1)).sum())
            if a.check:
                pred, tier = shots.load_record(ref / path.name)
                # a fixed-point stage keeps its float stage's label
                same = (rec["pred"] == pred).all(1) & (rec["tier"] == tier)
                differ += int((~same).sum())
            else:
                tmp = out / (path.name + ".part")
                out.mkdir(parents=True, exist_ok=True)
                with open(tmp, "wb") as f:
                    np.savez_compressed(
                        f,
                        meta=np.array(json.dumps(meta)),
                        pred=rec["pred"],
                        tier=rec["tier"],
                        iters=rec["iters"],
                    )
                tmp.replace(out / path.name)
        line = (
            f"{head} to {paths[-1].name}: {n} shots, {time.time() - t0:.0f} s, "
            f"accepted {accepted}, wrong accepts {wrong}"
        )
        if a.check:
            line += f", differ from knob_{a.check}: {differ}"
        print(line, flush=True)
    print(
        f"DECODE {a.label} {a.basis} {a.per:g} DONE"
        + (f": {differ} of {n} shots differ from knob_{a.check}" if a.check else ""),
        flush=True,
    )
    if a.check and differ:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
