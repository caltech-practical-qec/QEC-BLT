"""
The oracle arms: the logical error rate under the decoder's priors against the
exact priors, on paired shots (Fig. prior-mismatch (b)).

Shots of one point are drawn with their losses known, sampled with those losses
forced, and decoded whole by one cascade (`decode.CONFIG`) under several arms,
every arm on the same shots:

  A          the cascade as shipped, inferring the loss locations itself.
  S          the oracle arms' cascade (ladder off) on the static masking.
  s<m>p<k>   told the true loss locations; Pauli classes at exact + m x (ours -
             exact), phantoms at k x ours. B = s1p1 is ours; the exact model is
             C = s0p0 or E = s0p0.0001 (for stages without a frozen Pauli prior).
  Eall/Eoff  E on the context extended by a column per exact class ours lacks
             (X memory), each shot's own on (Eall) or every one off (Eoff).

Phases (`run_*`), each resumable by block: prep, anchor, decode (one arm), ml,
scan, extension, anchor-all, summary. Output goes to
runs/prior_mismatch/oracle/<tag>/<point tag>/: block_*.npz, ml/block_*.npz, and
per cascade <cascade>/arm_<arm>/block_*.npz and <cascade>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import uuid
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import census, complete, decode, oracle, points, score
from scripts.prior_mismatch.decode import NONE

SWEEP = re.compile(r"s(-?\d+(?:\.\d+)?)p(\d+(?:\.\d+)?)")
ALIASES = {"B": "s1p1", "C": "s0p0", "E": "s0p0.0001"}
ALIASES |= {"Eall": "s0p0.0001", "Eoff": "s0p0.0001"}  # E's priors, extended context
#: the exact model in full, and the same graph with those classes off
ALL, OFF = "Eall", "Eoff"
#: what an arm's records must share (`provenance`): a decode refuses an arm whose
#: records name another (the study's own commit is recorded, not compared)
SAME_DECODER = ("cascade", "decoder_digest", "decoder_commit", "decoder_dirty")
_W: dict[str, Any] = {}


def arm_mk(arm: str) -> tuple[float, float] | None:
    """`(m, k)` of an oracle arm's name, None for A and S."""
    hit = SWEEP.fullmatch(ALIASES.get(arm, arm))
    return (float(hit[1]), float(hit[2])) if hit else None


def _arm(arm: str) -> str:
    if arm in ("A", "S") or arm_mk(arm):
        return arm
    raise argparse.ArgumentTypeError(f"{arm!r}: A, S, B, C, E, Eall, Eoff or s<m>p<k>")


def root(args: argparse.Namespace) -> Path:
    """The run's directory: one point's blocks."""
    return Path(points.ROOT / "oracle" / args.tag / points.tag(args.basis, args.per))


def stages_of(args: argparse.Namespace) -> tuple[str, ...] | None:
    """The stages kept of `--config`: `--stages`, or None for all of them."""
    return None if args.stages == ["all"] else tuple(args.stages)


def cascade_of(args: argparse.Namespace) -> str:
    """The name of the run's cascade (`decode.cascade_name`)."""
    seed = getattr(args, "relay_seed", None)
    return decode.cascade_name(args.config, stages_of(args), seed)


def cascade_cfg(args: argparse.Namespace, oracle_arm: bool) -> Any:
    """The run's cascade (`decode.load_cascade`), its relays' seed `--relay-seed`."""
    seed = getattr(args, "relay_seed", None)
    return decode.load_cascade(args.config, stages_of(args), oracle_arm, seed)


def arms_root(args: argparse.Namespace) -> Path:
    """The directory of the cascade's arms."""
    return root(args) / cascade_of(args)


def _save(path: Path, **arrays: Any) -> None:
    """
    Write then rename, so a decode never reads half a block; the temporary
    file is per process, so two processes (`--reverse`) never share one.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


# ------------------------------------------------------------------ prep -


def _init(dem_dir: str) -> None:
    # A Pool respawns a failing initializer forever: raise from the first task.
    try:
        _W["point"] = census.Point.load(dem_dir)
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def draw_shot(
    point: census.Point, rng: np.random.Generator, scale: float
) -> tuple[census.Shot, Any]:
    """
    Draw one shot: its loss events, both models of them, and the sampler's
    data on the circuit with those losses forced.

    Args:
        point: the circuit.
        rng: the shot's generator (`census.shot_rng` of `points.shot_key`).
        scale: multiplies every loss probability.

    Returns:
        `(shot, data)`: the `census.Shot` and QEC-Atom's sample.

    Raises:
        AssertionError: If the sampler lost other readouts than the events.

    """
    from qec_atom.simulation.full_shot_sampler.tableau_sampler import TableauSampler

    events = point.sites.draw(rng, scale)
    shot = point.models(events)
    sampler = TableauSampler(
        point.sites.forced(events),
        seed=int(rng.integers(2**62)),
        convention="flip",
    )
    data = sampler.sample()
    assert data.meas_lost is not None  # a lossy circuit
    if not np.array_equal(np.asarray(data.meas_lost[0], bool), shot.meas_lost):
        raise AssertionError("the sampler lost other readouts")
    return shot, data


def _prep_block(task: tuple[int, int, float, str, str, int, str, float]) -> str:
    if "error" in _W:
        raise _W["error"]
    block, n, scale, path, seeding, seed, basis, per = task
    if Path(path).exists():  # another prep process of the point wrote it meanwhile
        return path
    point, t0 = _W["point"], time.time()
    det, lost, obs, ents, stats = [], [], [], [], []
    for s in range(n):
        rng = census.shot_rng(*points.shot_key(seeding, seed, basis, per, block, s))
        try:
            shot, data = draw_shot(point, rng, scale)
        except AssertionError as err:
            raise AssertionError(f"block {block} shot {s}: {err}") from err
        e = oracle.entries(point, shot, allow_new=True)
        det.append(np.asarray(data.det_values[0], bool))
        lost.append(shot.meas_lost)
        obs.append(np.asarray(data.obs[0], bool))
        ents.append(e)
        stats.append((len(e.locs), len(e.shift_cols), len(e.phantom_cols), e.num_new))
    _save(
        Path(path),
        det=np.packbits(np.array(det), axis=1),
        lost=np.packbits(np.array(lost), axis=1),
        obs=np.array(obs),
        stats=np.array(stats, dtype=np.int64),
        seconds=np.array(time.time() - t0),
        seeding=np.array(seeding),
        seed=np.array(seed),
        **oracle.Block.of(ents).arrays(),
    )
    return path


def prep_seeding(args: argparse.Namespace, out: Path) -> str:
    """
    The seeding the prep phase draws the point's new blocks with.

    `--seeding`, or else that of the blocks the point holds, or else, for a
    point with no block yet, "point". A point's blocks resume under their own
    seeding, so a block regenerates bit for bit.

    Raises:
        SystemExit: If the result would mix two seedings in the point without
            `--mix-seeding`.

    """
    have = sorted({points.seeding_of(np.load(p)) for p in out.glob("block_*.npz")})
    seeding = args.seeding or (have[0] if len(have) == 1 else "point")
    if len(have) > 1 and not args.seeding:
        raise SystemExit(f"[prep] the point's blocks mix {have}: pass --seeding")
    if set(have) - {seeding} and not args.mix_seeding:
        raise SystemExit(
            f"[prep] the point's blocks are seeded {have}: blocks seeded "
            f"{seeding!r} would mix two seedings in one point. Prepare them "
            "under another tag, or pass --mix-seeding (a table then scores one "
            "seeding at a time unless told to mix them)"
        )
    return seeding


def run_prep(args: argparse.Namespace) -> None:
    """Sample the blocks and build their entries."""
    out = root(args)
    out.mkdir(parents=True, exist_ok=True)
    seeding = prep_seeding(args, out)
    dem_dir = points.dem_dir(args.basis, args.per)
    census.Point.load(dem_dir).anchor()
    (out / "prep.json").write_text(
        json.dumps({**vars(args), "seeding": seeding}, indent=1, default=str)
    )
    point = (args.basis, args.per)
    tasks = [
        (b, args.block_size, args.loss_scale, str(p), seeding, args.seed, *point)
        for b in range(args.first_block, args.first_block + args.blocks)
        if not (p := out / f"block_{b:05d}.npz").exists()
    ]
    if args.reverse:  # a second process of the point, working toward the first
        tasks.reverse()
    print(
        f"[prep] {len(tasks)} blocks of {args.block_size}, seeding {seeding}; "
        "anchor passed",
        flush=True,
    )
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(str(dem_dir),)) as pool:
        for i, done in enumerate(pool.imap_unordered(_prep_block, tasks)):
            print(
                f"[prep] {i + 1}/{len(tasks)} {Path(done).name} "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    print("PREP DONE", flush=True)


# ---------------------------------------------------------------- decode -


def git_tree(folder: Path) -> dict[str, Any]:
    """
    The git tree a folder lies in: its top, its commit, and whether a tracked
    file under the folder differs from that commit ("dirty"). Without git (a
    container image), the commit is read from `QEC_DECODER_COMMIT` or
    `QEC_STUDY_COMMIT` and the tree is "image".
    """

    def git(*argv: str) -> str:
        try:
            out = subprocess.run(
                ["git", "-C", str(folder), *argv],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:  # no git at all
            return ""
        return out.stdout.strip() if out.returncode == 0 else ""

    if not git("rev-parse", "HEAD"):
        env = (
            "QEC_DECODER_COMMIT" if "alg_decoder" in str(folder) else "QEC_STUDY_COMMIT"
        )
        return {"tree": "image", "commit": os.environ.get(env, ""), "dirty": False}
    return {
        "tree": git("rev-parse", "--show-toplevel"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".")),
    }


def provenance(args: argparse.Namespace) -> dict[str, Any]:
    """
    What a decode ran: the cascade's name, its stages, the digest of the
    shipped config's decoder block, the commit of this folder's tree and
    that of the tree `alg_decoder` was imported from, each with its dirty flag.
    """
    import alg_decoder
    from alg_decoder import config

    cfg = cascade_cfg(args, oracle_arm=False)
    study = git_tree(Path(__file__).resolve().parent)
    dec = git_tree(Path(alg_decoder.__file__).resolve().parent)
    return {
        "cascade": cascade_of(args),
        "cascade_stages": [s.name for s in cfg.decoder.stages],
        "decoder_digest": config.digest(cfg.decoder),
        "commit": study["commit"],
        "study_dirty": study["dirty"],
        "decoder_tree": dec["tree"],
        "decoder_commit": dec["commit"],
        "decoder_dirty": dec["dirty"],
    }


def _arm_decoder(
    args: argparse.Namespace, oracle_arm: bool, extended: bool = False
) -> decode.ArmDecoder:
    """The point's context (for Eall extended) and the arm's cascade, for the card."""
    ctx = points.load_context(points.dem_dir(args.basis, args.per))
    if extended:
        ctx = complete.extend(ctx, extension(args))
    return decode.ArmDecoder(ctx, cascade_cfg(args, oracle_arm))


def _block_range(text: str | None) -> tuple[int, int]:
    """The blocks a decode takes: "A:B" (numbers A to B - 1); None, every block."""
    if text is None:
        return 0, 10**9
    first, _, last = text.partition(":")
    lo, hi = int(first), int(last)
    if not 0 <= lo < hi:
        raise ValueError(f"--block-range {text}: not A:B with 0 <= A < B")
    return lo, hi


def run_decode(args: argparse.Namespace) -> None:
    """Decode every block not yet decoded under `args.arm`, a group at a time."""
    mk = arm_mk(args.arm)
    full = args.arm in (ALL, OFF)  # on the extended context
    dec = _arm_decoder(args, oracle_arm=args.arm != "A", extended=full)
    out = arms_root(args) / f"arm_{args.arm}"
    out.mkdir(parents=True, exist_ok=True)
    made = provenance(args)
    if full:
        ext = extension(args)
        made |= {
            "extension_digest": complete.digest(ext),
            "extension_columns": len(ext),
        }
    if (out / "decode.json").exists():  # an arm's records are of one decoder
        had = json.loads((out / "decode.json").read_text())
        keys = [*SAME_DECODER, *(["extension_digest"] if full else [])]
        if differ := {
            k: (had.get(k), made.get(k)) for k in keys if had.get(k) != made.get(k)
        }:
            raise SystemExit(
                f"[decode {args.arm}] arm_{args.arm} holds records of another decoder "
                f"(was, now: {differ}): they would mix"
            )
    (out / "decode.json").write_text(
        json.dumps({**vars(args), **made}, indent=1, default=str)
    )
    lo, hi = _block_range(args.block_range)
    todo = [
        p
        for p in sorted(root(args).glob("block_*.npz"))
        if not (out / p.name).exists() and lo <= int(p.stem.split("_")[1]) < hi
    ]
    t0 = time.time()
    for g in range(0, len(todo), args.group):
        paths = todo[g : g + args.group]
        blks = [np.load(p) for p in paths]
        on = None
        if args.arm == ALL:
            classes = [new_of(args, p, dec.ctx) for p in paths]
            first = int(dec.ctx.num_mech_pauli) - len(extension(args))

            def on(b: int, rows: list[int], llr: Any, c: list[Any] = classes) -> Any:
                return complete.turn_on(llr, first, [c[b][i] for i in rows])

        t1 = time.time()
        recs = decode.decode_blocks(
            dec, blks, mk, args.batch, tuple(args.cut), turn_on=on
        )
        seconds = (time.time() - t1) / len(paths)
        for path, blk, rec in zip(paths, blks, recs, strict=True):
            _save(out / path.name, seconds=np.array(seconds), **rec)
            wrong = (rec["pred"] != blk["obs"]).any(axis=1)
            none = rec["tier"] == NONE
            print(
                f"[decode {args.arm}] {path.name}: {seconds:.0f} s, wrong accepts "
                f"{int((wrong & ~none).sum())}, unaccepted {int(none.sum())} "
                f"({time.time() - t0:.0f} s, {dec.builds} builds, least free "
                f"{dec.least_free_gb:.1f} GB)",
                flush=True,
            )
    print(f"DECODE {args.arm} DONE", flush=True)


def _same(x: Any, y: Any) -> bool:
    return (
        np.array_equal(x.obs, y.obs)
        and np.array_equal(x.result.accept_tier, y.result.accept_tier)
        and np.array_equal(x.result.corrections, y.result.corrections)
    )


def _shipped_adapter_agrees(
    args: argparse.Namespace, det: npt.NDArray[Any], lost: npt.NDArray[Any]
) -> bool:
    """
    Whether the study's loop under arm A gives the predictions and
    acceptances of `alg_decoder.full_shot.AlgFullShotDecoder`, the adapter
    `deploy` runs, on the same shots.
    """
    from qec_atom.data.data_classes import InputData, RecordConvention

    from alg_decoder.full_shot import AlgFullShotDecoder

    cfg = cascade_cfg(args, oracle_arm=False)
    arm = _arm_decoder(args, oracle_arm=False)
    ours = arm.decode(det, lost, None)
    arm.release()  # one cascade on the card at a time
    shipped = AlgFullShotDecoder(cfg, points.experiment(args.basis, args.per))
    obs, accepted, _ = shipped.predict(
        InputData(
            meas_lost=lost,
            det_values=det.astype(bool),
            det_dirty=None,
            info=[{} for _ in range(len(det))],
            convention=RecordConvention.FLIP,
        )
    )
    shipped.unload()
    took = np.asarray(ours.result.accept_tier) != NONE
    same = bool(
        np.array_equal(ours.obs.astype(bool), obs) and np.array_equal(took, accepted)
    )
    print(
        f"[anchor] {len(det)} shots: the cascade as shipped "
        f"{'decodes as' if same else 'DOES NOT DECODE AS'} the decoder's "
        f"full-shot adapter (accepted {int(took.sum())})",
        flush=True,
    )
    return same


def run_anchor(args: argparse.Namespace) -> None:
    """
    The identity cases of the decode, a segment at a time: the static
    masking handed over as per-shot priors decodes as no priors at all, shot
    for shot; and the cascade cut at `--cut` decodes as cut at `--cut-check`
    (none: the whole cascade).
    """
    dec = _arm_decoder(args, oracle_arm=True)
    ctx = dec.ctx
    blk = np.load(sorted(root(args).glob("block_*.npz"))[0])
    det, lost = decode.inputs(ctx, blk)
    det, lost = det[: args.shots], lost[: args.shots]
    static = decode.static_priors(ctx, lost)
    todo, same, reached = np.arange(len(det)), True, []
    for segment in decode.segments(args.cut):
        if not len(todo):
            break
        plain = dec.decode(det[todo], lost[todo], None, segment)
        given = dec.decode(det[todo], lost[todo], static[todo], segment)
        same = same and _same(plain, given)
        reached.append(len(todo))
        todo = todo[np.asarray(plain.result.accept_tier) == NONE]
    print(
        f"[anchor] {len(det)} shots (per segment {reached}): the static masking "
        f"as per-shot priors "
        f"{'decodes identically' if same else 'DECODES DIFFERENTLY'} "
        f"(unaccepted {len(todo)})",
        flush=True,
    )
    if same:
        dec.release()  # the next check builds two more cascades
        same = _shipped_adapter_agrees(args, det, lost)
    if same and args.cut:
        mk = arm_mk(args.reference)
        head = {k: blk[k][: args.shots] for k in ("det", "lost", "obs")}
        head.update(oracle.Block.load(blk).take(0, args.shots).arrays())
        check, cut = (
            decode.decode_blocks(dec, [head], mk, args.batch, cuts)[0]
            for cuts in (tuple(args.cut_check), tuple(args.cut))
        )
        same = all(np.array_equal(check[k], cut[k]) for k in check)
        other = f"cut at {args.cut_check}" if args.cut_check else "the whole one"
        print(
            f"[anchor] the cascade cut at stages {args.cut} decodes "
            f"{'as' if same else 'NOT AS'} {other} "
            f"(arm {args.reference}, {len(det)} shots)",
            flush=True,
        )
    if not same:
        raise SystemExit("anchor failed: stop and debug")


# -------------------------------------------------------------- complete -


def _init_scan(dem_dir: str) -> None:
    _init(dem_dir)
    try:
        ctx = points.load_context(dem_dir)
        _W["bits"] = int(ctx.num_detectors) + int(ctx.num_observables)
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def _scan_block(task: tuple[str, str, str, float, float, int]) -> str:
    if "error" in _W:
        raise _W["error"]
    path, out, basis, per, scale, prep_seed = task
    if Path(out).exists():
        return out
    point, bits, t0 = _W["point"], _W["bits"], time.time()
    blk = np.load(path)
    # a block without a `seed` of its own takes the prep's
    seeding, seed = (
        points.seeding_of(blk),
        int(blk["seed"] if "seed" in blk else prep_seed),
    )
    block = int(Path(path).stem.split("_")[1])
    counts = blk["stats"][:, 3]
    ptr, sigs, probs = [0], [], []
    for s, count in enumerate(counts):
        if count:
            rng = census.shot_rng(*points.shot_key(seeding, seed, basis, per, block, s))
            shot, data = draw_shot(point, rng, scale)
            same = (
                np.array_equal(
                    np.packbits(np.asarray(data.det_values[0], bool)), blk["det"][s]
                )
                and np.array_equal(np.packbits(shot.meas_lost), blk["lost"][s])
                and np.array_equal(np.asarray(data.obs[0], bool), blk["obs"][s])
            )
            if not same:
                raise AssertionError(
                    f"{Path(path).name} shot {s}: drawn again, not the block's"
                )
            new = complete.new_classes(point, shot)
            if len(new) != count:
                raise AssertionError(
                    f"{Path(path).name} shot {s}: {len(new)} new classes, "
                    f"the block says {count}"
                )
            sigs += [sig for sig, _ in new]
            probs += [p for _, p in new]
        ptr.append(len(sigs))
    _save(
        Path(out),
        new_ptr=np.array(ptr, dtype=np.int64),
        new_sig=complete.pack(sigs, bits),
        new_p=np.array(probs, dtype=np.float64),
        seconds=np.array(time.time() - t0),
    )
    return out


def run_scan(args: argparse.Namespace) -> None:
    """The classes ours lacks on every block's shots that hold one (for Eall)."""
    out = root(args) / "new"
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((root(args) / "prep.json").read_text())
    scale, prep_seed = float(prep["loss_scale"]), int(prep["seed"])
    lo, hi = _block_range(args.block_range)
    tasks = [
        (str(p), str(out / p.name), args.basis, args.per, scale, prep_seed)
        for p in sorted(root(args).glob("block_*.npz"))
        if not (out / p.name).exists() and lo <= int(p.stem.split("_")[1]) < hi
    ]
    print(f"[scan] {len(tasks)} blocks", flush=True)
    t0 = time.time()
    dem_dir = str(points.dem_dir(args.basis, args.per))
    with Pool(args.workers, initializer=_init_scan, initargs=(dem_dir,)) as pool:
        for i, done in enumerate(pool.imap_unordered(_scan_block, tasks)):
            print(
                f"[scan] {i + 1}/{len(tasks)} {Path(done).name} "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    print("SCAN DONE", flush=True)


def extension(args: argparse.Namespace) -> npt.NDArray[np.uint8]:
    """The point's extension (`run_extension`)."""
    path = root(args) / "extension.npz"
    if not path.exists():
        raise SystemExit(f"no extension at {path}: run the extension phase")
    ext: npt.NDArray[np.uint8] = np.load(path)["sig"]
    return ext


def new_of(
    args: argparse.Namespace, block: Path, ctx: Any
) -> list[list[tuple[int, float]]]:
    """
    A block's new classes as `(column, probability)` per shot, the column an
    index into the point's extension.

    Raises:
        SystemExit: If the block is not scanned, or holds a class the
            extension lacks.

    """
    path = root(args) / "new" / block.name
    if not path.exists():
        raise SystemExit(f"{block.name} is not scanned: run the scan phase")
    col = {row.tobytes(): j for j, row in enumerate(extension(args))}
    z = np.load(path)
    ptr, sig, prob = z["new_ptr"], z["new_sig"], z["new_p"]
    try:
        return [
            [(col[sig[j].tobytes()], float(prob[j])) for j in range(ptr[s], ptr[s + 1])]
            for s in range(len(ptr) - 1)
        ]
    except KeyError:
        raise SystemExit(f"{block.name} holds a class the extension lacks") from None


def run_extension(args: argparse.Namespace) -> None:
    """The point's extension: every class its blocks' scans found."""
    blocks = sorted(root(args).glob("block_*.npz"))
    scans = [root(args) / "new" / p.name for p in blocks]
    if lack := [p.name for p in scans if not p.exists()]:
        raise SystemExit(
            f"[extension] {len(lack)} blocks are not scanned ({lack[0]} ...)"
        )
    found = [np.load(p) for p in scans]
    ext = complete.columns([z["new_sig"] for z in found])
    path = root(args) / "extension.npz"
    if path.exists() and not np.array_equal(np.load(path)["sig"], ext):
        raise SystemExit(
            f"[extension] {path} exists and differs: records of Eall may be of it"
        )
    _save(path, sig=ext, blocks=np.array(len(blocks)))
    shots = sum(int((np.diff(z["new_ptr"]) > 0).sum()) for z in found)
    print(
        f"[extension] {len(ext)} columns from {len(blocks)} blocks ({shots} shots "
        f"hold a class ours lacks), digest {complete.digest(ext)[:12]}",
        flush=True,
    )


def run_anchor_all(args: argparse.Namespace) -> None:
    """
    The identity case of Eall and Eoff: an extension of no column decodes as
    E on the point's own context, shot for shot. Then, on the same shots, how
    many Eoff moves from E (the added columns change the schedule) and Eall
    from Eoff (the classes turned on), and each one's wrong shots.
    """
    path = sorted(root(args).glob("block_*.npz"))[0]
    blk = np.load(path)
    head = {k: blk[k][: args.shots] for k in ("det", "lost", "obs")}
    head.update(oracle.Block.load(blk).take(0, args.shots).arrays())
    mk, cuts = arm_mk("E"), tuple(args.cut)
    ctx = points.load_context(points.dem_dir(args.basis, args.per))
    cascade = cascade_cfg(args, oracle_arm=True)
    ext = extension(args)

    def run(c: Any, on: Any = None) -> dict[str, Any]:
        dec = decode.ArmDecoder(c, cascade)
        out = decode.decode_blocks(dec, [head], mk, args.batch, cuts, turn_on=on)[0]
        dec.release()
        return out

    def moved(a: dict[str, Any], b: dict[str, Any]) -> int:
        return int(((a["tier"] != b["tier"]) | (a["pred"] != b["pred"]).any(1)).sum())

    def wrong(a: dict[str, Any]) -> int:
        return int((a["pred"] != head["obs"]).any(1).sum())

    e = run(ctx)
    same = moved(e, run(complete.extend(ctx, ext[:0]))) == 0
    wide = complete.extend(ctx, ext)
    classes = new_of(args, path, wide)[: args.shots]
    first = int(ctx.num_mech_pauli)
    off = run(wide)
    full = run(
        wide,
        lambda b, rows, llr: complete.turn_on(llr, first, [classes[i] for i in rows]),
    )
    verdict = "decodes as" if same else "DOES NOT DECODE AS"
    print(
        f"[anchor-all] {args.shots} shots of {path.name}: an extension of no column "
        f"{verdict} E; {len(ext)} columns off (Eoff) move {moved(e, off)} shots "
        f"from E, each shot's classes on (Eall; {sum(map(bool, classes))} shots hold "
        f"one) {moved(off, full)} from Eoff; wrong shots E {wrong(e)}, Eoff "
        f"{wrong(off)}, Eall {wrong(full)}",
        flush=True,
    )
    if not same:
        raise SystemExit("anchor failed: stop and debug")


# -------------------------------------------------------------------- ml -


def _masked(path: Path) -> bool:
    """Whether an ML file answers only some shots (`--ml-unaccepted`)."""
    with np.load(path) as f:
        return "decoded" in f.files


def run_ml(args: argparse.Namespace) -> None:
    """
    Decode every block not yet decoded with the ML fallback.

    With `--ml-unaccepted` (or `--ml-records`), only the shots the named arms
    (or records) leave unaccepted, marked in the file (`decoded`); a block
    answered for other arms before is topped up under the same settings.
    """
    from scripts.prior_mismatch import fallback

    out = root(args) / "ml"
    out.mkdir(parents=True, exist_ok=True)
    blocks = sorted(root(args).glob("block_*.npz"))
    todo = [p for p in blocks if not (out / p.name).exists()]
    named = args.ml_unaccepted or []
    others = [Path(d) for d in args.ml_records or []]
    only = bool(named or others)
    if only:  # a block waits until every arm named has decoded it
        recs = [arms_root(args) / f"arm_{_arm(a)}" for a in named] + others
        todo += [p for p in blocks if (out / p.name).exists() and _masked(out / p.name)]
        todo = sorted(p for p in todo if all((r / p.name).exists() for r in recs))
        read = (
            set(decode.accept_labels(args.config, args.ml_read))
            if args.ml_read is not None
            else None
        )
    if not todo:
        print("ML DONE", flush=True)
        return
    topping_up = any((out / p.name).exists() for p in todo)
    made: dict[str, Any] = {}

    def model() -> tuple[Any, Any]:
        """The fallback and the point's context, made at the first shot answered."""
        if not made:
            fb = fallback.Fallback(
                args.basis, args.per, width=args.ml_width, compile_mode=args.ml_compile
            )
            settings = {
                "model": fb.name,
                "width": fb.width,
                "compile_mode": fb.compile_mode,
                "margin": fallback.MARGIN,
            }
            meta = out / "decode.json"
            if topping_up and meta.exists():
                if json.loads(meta.read_text()) != settings:
                    raise SystemExit(
                        f"{out}: answered with {meta.read_text().strip()}; a "
                        f"top-up needs the same settings, not {settings}"
                    )
            meta.write_text(json.dumps(settings, indent=1))
            made["fb"] = fb
            made["ctx"] = points.load_context(points.dem_dir(args.basis, args.per))
        return made["fb"], made["ctx"]

    t0, wrong, shots = time.time(), 0, 0
    for i, path in enumerate(todo):
        blk = np.load(path)
        if not only:
            fb, ctx = model()
            det, lost = decode.inputs(ctx, blk)
            pred, sure = fb.decode(det, lost)
            _save(out / path.name, pred=pred, sure=sure)
            wrong += int((pred != blk["obs"]).any(axis=1).sum())
            shots += len(pred)
        else:
            need = np.zeros(len(blk["obs"]), bool)
            for r in recs:
                tier = np.load(r / path.name)["tier"]
                need |= tier == decode.NONE
                if read is not None:
                    need |= ~np.isin(tier, list(read))
            if (out / path.name).exists():  # answered for other arms before
                with np.load(out / path.name) as f:
                    had = {k: f[k] for k in f.files}
                pred, sure, done = had["pred"], had["sure"], had["decoded"]
                need &= ~done
                if not need.any():
                    continue
            else:
                pred = np.zeros(blk["obs"].shape, bool)
                sure = np.zeros(len(need), bool)
                done = np.zeros(len(need), bool)
            rows = np.flatnonzero(need)
            if len(rows):
                fb, ctx = model()
                det, lost = decode.inputs(ctx, blk)
                pred[rows], sure[rows] = fb.decode(det[rows], lost[rows])
            _save(out / path.name, pred=pred, sure=sure, decoded=done | need)
            wrong += int((pred[rows] != blk["obs"][rows]).any(axis=1).sum())
            shots += len(rows)
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            print(
                f"[ml] {i + 1}/{len(todo)} blocks, {shots} shots, wrong {wrong} "
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
    print("ML DONE", flush=True)


# --------------------------------------------------------------- summary -


def run_summary(args: argparse.Namespace) -> None:
    """Score every decoded arm and pair it against the reference arm."""
    read = None
    name = "summary.json"
    if args.read:
        read = decode.accept_labels(args.config, args.read)
        name = f"summary.to_{args.read[-1]}.json"
    select = score.Selection.of(args.score_blocks, args.seeding, args.mix_seeding)
    if select != score.Selection():
        name = name.replace(".json", ".selected.json")
    try:
        run = score.Run.load(root(args), cascade_of(args), read, select)
    except ValueError as e:  # blocks of two seedings
        raise SystemExit(str(e)) from e
    tab = {**score.table(run, args.reference), "selection": select.record()}
    arms_root(args).mkdir(parents=True, exist_ok=True)
    (arms_root(args) / name).write_text(json.dumps(tab, indent=1))
    print("\n".join(score.lines(tab)))


def main() -> None:
    """Run one phase."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "phase",
        choices=(
            "prep",
            "anchor",
            "decode",
            "ml",
            "summary",
            "scan",
            "extension",
            "anchor-all",
        ),
    )
    ap.add_argument("--tag", required=True)
    ap.add_argument("--basis", required=True, choices=points.BASES)
    ap.add_argument("--per", required=True, type=float)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--first-block", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=250)
    ap.add_argument("--loss-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument(
        "--reverse", action="store_true",
        help="prep: take the blocks last first (a second process of a point "
        "shares its blocks with the first: each skips a block the other wrote)",
    )  # fmt: skip
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument(
        "--seeding", choices=points.SEEDINGS,
        help="prep: draw the new blocks under this seeding (default: the "
        "point's blocks' own, or 'point' for a point with none); summary: "
        "score only the blocks of this seeding",
    )  # fmt: skip
    ap.add_argument(
        "--mix-seeding", action="store_true",
        help="prep: let a point hold blocks of two seedings; summary: let the "
        "blocks scored mix two seedings",
    )  # fmt: skip
    ap.add_argument(
        "--score-blocks", nargs="+",
        help="summary: score only these blocks (ranges of block numbers: "
        "0-399, 400-, 12)",
    )  # fmt: skip
    ap.add_argument("--arm", type=_arm)
    ap.add_argument("--reference", default="E", type=_arm)
    ap.add_argument(
        "--config", default=decode.CONFIG,
        help="the shipped alg config decoded with (tuned: the tuned one)",
    )  # fmt: skip
    ap.add_argument(
        "--stages", nargs="+", default=decode.STAGES_ARG,
        help="its stages kept, in cascade order (all: every stage)",
    )  # fmt: skip
    ap.add_argument(
        "--read", nargs="+",
        help="summary: read the records as the decode of these stages only, a "
        "cut of the stages decoded with (default: all of them)",
    )  # fmt: skip
    ap.add_argument("--batch", type=int, default=1000, help="shots a decode call")
    ap.add_argument(
        "--relay-seed", type=int, default=None,
        help="the relays' seed in place of the config's; the records go to "
        "<cascade>_seed<N>/ (the decoder's own randomness, varied alone)",
    )  # fmt: skip
    ap.add_argument(
        "--cut", type=int, nargs="*", default=[],
        help="decode a segment of the cascade at a time: the stages at which "
        "a new segment starts (none: the whole cascade at once)",
    )  # fmt: skip
    ap.add_argument(
        "--cut-check", type=int, nargs="*", default=[],
        help="anchor: the cutting the --cut one is compared with (none: whole)",
    )  # fmt: skip
    ap.add_argument("--group", type=int, default=16, help="blocks per decode group")
    ap.add_argument(
        "--block-range",
        help="decode and scan: only blocks A to B - 1 (A:B); default every block",
    )
    ap.add_argument("--shots", type=int, default=64, help="anchor: shots decoded")
    ap.add_argument("--gpu", help="the card (CUDA_VISIBLE_DEVICES), decode and anchor")
    ap.add_argument(
        "--ml-width", type=int, default=512, help="ml: shots per decode call"
    )
    ap.add_argument(
        "--ml-unaccepted", nargs="+", default=None, metavar="ARM",
        help="ml: decode only the shots some of these arms left unaccepted (under "
        "--ml-read's cut of the cascade, if given), a block once all of them "
        "have decoded it; the file marks them (`decoded`), and scoring checks "
        "that every shot it needs an answer for has one (default: every shot)",
    )  # fmt: skip
    ap.add_argument(
        "--ml-records", nargs="+", default=None, metavar="DIR",
        help="ml: as --ml-unaccepted, for the records of an arm decoded on the "
        "point's blocks elsewhere (always_opposite's arm_AO)",
    )  # fmt: skip
    ap.add_argument(
        "--ml-read", nargs="*", default=None, metavar="STAGE",
        help="ml: with --ml-unaccepted, the stages read (a cut: a shot a later "
        "stage accepts counts as unaccepted)",
    )  # fmt: skip
    ap.add_argument(
        "--ml-fraction", type=float, default=None,
        help="ml: use at most this share of the card's memory (a shared card)",
    )  # fmt: skip
    ap.add_argument(
        "--ml-compile", default="config",
        help="ml: the decode's compile mode (config: the model config's own; "
        "none: eager, for a card torch's compiler refuses)",
    )  # fmt: skip
    args = ap.parse_args()
    if args.phase in ("decode", "anchor", "ml", "anchor-all"):
        if args.gpu is None or (args.phase == "decode" and args.arm is None):
            ap.error(
                "decode needs --arm and --gpu, anchor, anchor-all and ml need --gpu"
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.ml_fraction is not None:  # after the card is chosen: this starts CUDA
        import torch

        torch.cuda.set_per_process_memory_fraction(args.ml_fraction)
    if args.ml_compile == "none":
        args.ml_compile = None
    {
        "prep": run_prep,
        "anchor": run_anchor,
        "decode": run_decode,
        "ml": run_ml,
        "summary": run_summary,
        "scan": run_scan,
        "extension": run_extension,
        "anchor-all": run_anchor_all,
    }[args.phase](args)


if __name__ == "__main__":
    main()
