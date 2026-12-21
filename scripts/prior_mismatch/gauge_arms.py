"""
The exact gauge against ours, under the decoder: two arms on one graph.

Our gauge is larger than the shot's exact one (`gauge_excess`). BP is not an exact
decoder, so the effect of the extra directions is measured by decoding:

  U   exact Pauli priors on OUR gauge: arm E with every class ours lacks turned on
      (as Eall).
  X   (`--target exact`) the exact model on the EXACT gauge: our loss columns inside
      it stay live, the others are frozen, columns completing it are added
      (`completion`), and the Pauli classes are taken modulo it at their exact
      probability.
  T   (`--target costly`) as X, on our gauge with only its costly (reachable)
      directions taken out (`costly_removed`).

Both arms decode on one extended context and schedule, so they differ only in the
gauge and the Pauli classes that come with it. Phases, each resumable:

  scan    CPU: every shot of a point's blocks (with --costly, those `gauge_scan`
          found with a costly direction), drawn again and checked.
  anchor  GPU: U on the point's own context with no class on decodes as arm E.
  decode  GPU: per group of scanned shots, U and the target.
  summary U against the target, with the ML answers behind the cascade, and the
          change the target makes to the point's logical error rate.

Writes runs/prior_mismatch/gauge_arms/<tag>/<point>/<target>/[costly_shots/]:
scan/block_*.npz, <cascade>/arm_{U,X or T}/block_*.npz and <cascade>/summary.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import (
    census,
    complete,
    decode,
    gauge,
    gauge_excess,
    oracle,
    points,
)
from scripts.prior_mismatch.oracle import BIG_LLR, LIVE_MAX, llr_of

Array = npt.NDArray[Any]
#: E's phantoms: live at this multiple of our probability (`oracle_arms` ALIASES)
PHANTOM_K = 0.0001
#: the target gauge -> its arm: the exact gauge, or ours with only its costly
#: directions taken out
TARGET_ARM = {"exact": "X", "costly": "T"}
_W: dict[str, Any] = {}


def arms_of(target: str) -> tuple[str, str]:
    return ("U", TARGET_ARM[target])


def out_root(tag: str, basis: str, per: float, costly: bool, target: str) -> Path:
    base = points.ROOT / "gauge_arms" / tag / points.tag(basis, per) / target
    return base / "costly_shots" if costly else base


def blocks_root(tag: str, basis: str, per: float) -> Path:
    return points.ROOT / "oracle" / tag / points.tag(basis, per)


# ------------------------------------------------------------------ scan -


def tanh_xor(llrs: list[float]) -> float:
    """The LLR of the XOR of independent events of these LLRs."""
    t = 1.0
    for x in llrs:
        t *= math.tanh(x / 2)
        if t == 0.0:
            return 0.0
    return 2 * math.atanh(t)


def completion(
    G: gauge.GaugeSpan, model: Any, locs: list[int]
) -> tuple[list[int], list[tuple[int, list[int]]]]:
    """
    Our loss columns of a shot outside the exact gauge, and columns that
    complete the exact gauge from the ones inside it: each a sum of outside
    columns lying in the exact gauge, the sparsest first, kept while
    independent of what is there.

    Args:
        G: the shot's exact gauge.
        model: our model (`model.OurModel`).
        locs: the shot's locations.

    Returns:
        The outside columns (global mechanism indices), and per completion
        its signature and the outside columns it sums.

    Raises:
        AssertionError: If the columns inside and the completions do not
            span exactly the exact gauge.

    """
    cols = [mm for k in locs for mm in model.loc_mechs[k]]
    inside = [mm for mm in cols if model.sig[mm] in G]
    outside = [mm for mm in cols if model.sig[mm] not in G]
    piv: dict[int, tuple[int, int]] = {}
    kernel = []
    for i, mm in enumerate(outside):
        v, c = G.reduce(model.sig[mm]), 1 << i
        while v:
            lead = v.bit_length() - 1
            if lead not in piv:
                piv[lead] = (v, c)
                break
            pv, pc = piv[lead]
            v, c = v ^ pv, c ^ pc
        if not v:
            kernel.append(c)
    span = gauge.GaugeSpan(model.sig[mm] for mm in inside)
    comps = []
    for c in sorted(kernel, key=lambda c: (bin(c).count("1"), c)):
        idx = [outside[i] for i in range(len(outside)) if c >> i & 1]
        vec = 0
        for mm in idx:
            vec ^= model.sig[mm]
        if span.add(vec):
            comps.append((vec, idx))
    if span != G:
        raise AssertionError(
            "inside columns and completions do not span the exact gauge"
        )
    return outside, comps


def _same_entries(a: oracle.Entries, blk: Any, s: int) -> bool:
    """Whether recomputed entries are row `s`'s stored ones (E's priors)."""
    b = oracle.Block.load(blk).select([s])
    ka = sorted(zip(a.shift_cols.tolist(), a.shift_llr.tolist()))
    kb = sorted(zip(b.shift_cols.tolist(), b.shift_llr.tolist()))
    return (
        len(ka) == len(kb)
        and all(
            x[0] == y[0] and abs(x[1] - y[1]) <= 1e-9 * max(1.0, abs(y[1]))
            for x, y in zip(ka, kb)
        )
        and sorted(a.phantom_cols.tolist()) == sorted(b.phantom_cols.tolist())
    )


def costly_removed(
    shot: Any, G: gauge.GaugeSpan, n_det: int
) -> tuple[gauge.GaugeSpan, int]:
    """
    Our gauge with only its costly directions taken out: the exact gauge plus
    a basis of the extra directions completed so that no combination of the
    added ones lies in span(truth faults, truth gauge) on the detectors.

    Returns:
        The gauge and the number of directions taken out.

    """
    mask = (1 << n_det) - 1
    S = gauge.GaugeSpan(v & mask for v in G.basis.values())
    for sig, p in shot.exact:
        if p < gauge.GAUGE_P and sig & mask:
            S.add(sig & mask)
    piv: dict[int, int] = {}
    keep, out = [], 0
    for e in gauge_excess.extra_directions(shot.span, G):
        v = S.reduce(e & mask)
        while v:
            lead = v.bit_length() - 1
            if lead not in piv:
                piv[lead] = v
                break
            v ^= piv[lead]
        if v:
            keep.append(e)
        else:
            out += 1
    T = gauge.GaugeSpan([*G.basis.values(), *keep])
    if T.rank != shot.span.rank - out:
        raise AssertionError("the costly directions are not independent of the rest")
    return T, out


def shot_record(
    point: census.Point, events: Any, blk: Any, s: int, n_p: int, target: str = "exact"
) -> dict[str, Any]:
    """One shot's entries for both arms, with the per-shot checks."""
    m = point.model
    shot = point.models(events)
    G = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
    if not all(v in shot.span for v in G.basis.values()):
        raise AssertionError("our gauge does not hold the exact one")
    removed = shot.span.rank - G.rank
    if target == "costly":
        G, removed = costly_removed(shot, G, _W["n_det"])
    outside, comps = completion(G, m, shot.locs.tolist())
    cond = _W["cond_llr"]
    eU = oracle.entries(point, shot, allow_new=True)
    if not _same_entries(eU, blk, s):
        raise AssertionError("E's stored entries are not the ones computed again")
    shotG = dataclasses.replace(shot, span=G, classes=m.classes(G))
    eG = oracle.entries(point, shotG, allow_new=True)
    return {
        "off": [mm - n_p for mm in outside],
        "comp": [v for v, _ in comps],
        "comp_llr": [
            tanh_xor([float(cond[mm - n_p]) for mm in idx]) for _, idx in comps
        ],
        "gshift_cols": eG.shift_cols.tolist(),
        "gshift_llr": eG.shift_llr.tolist(),
        "gph_cols": eG.phantom_cols.tolist(),
        "gnew": complete.new_classes(point, shotG),
        "unew": complete.new_classes(point, shot),
        "rank": (G.rank, shot.span.rank, removed),
    }


def _init(dem_dir: str) -> None:
    try:
        _W["point"] = census.Point.load(dem_dir)
        ctx = points.load_context(dem_dir)
        _W["n_p"] = int(ctx.num_mech_pauli)
        _W["bits"] = int(ctx.num_detectors) + int(ctx.num_observables)
        _W["n_det"] = int(ctx.num_detectors)
        _W["cond_llr"] = np.asarray(ctx.cond_llr, np.float64)
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def _scan_block(
    task: tuple[str, str, str, float, float, int, list[int] | None, str],
) -> str:
    if "error" in _W:
        raise _W["error"]
    path, out, basis, per, scale, prep_seed, rows, target = task
    if Path(out).exists():
        return out
    point, n_p, bits, t0 = _W["point"], _W["n_p"], _W["bits"], time.time()
    blk = dict(np.load(path))
    seeding = points.seeding_of(blk)
    seed = int(blk["seed"] if "seed" in blk else prep_seed)
    block = int(Path(path).stem.split("_")[1])
    loc_ptr, locs = blk["loc_ptr"], blk["locs"]
    rows = list(range(len(loc_ptr) - 1)) if rows is None else rows
    recs: list[dict[str, Any]] = []
    for s in rows:
        rng = census.shot_rng(*points.shot_key(seeding, seed, basis, per, block, s))
        events = point.sites.draw(rng, scale)
        mine = point.model.locations_of(point.sites.lost_slots(events))
        if not np.array_equal(
            np.asarray(mine, np.int64), locs[loc_ptr[s] : loc_ptr[s + 1]]
        ):
            raise AssertionError(
                f"{Path(path).name} shot {s}: drawn again, not the block's"
            )
        recs.append(shot_record(point, events, blk, s, n_p, target))

    def csr(key: str, dtype: Any) -> tuple[Array, Array]:
        return oracle._csr([np.asarray(r[key], dtype) for r in recs], dtype)

    def sigs(key: str) -> tuple[Array, Array, Array]:
        ptr = np.concatenate([[0], np.cumsum([len(r[key]) for r in recs])]).astype(
            np.int64
        )
        flat = [x for r in recs for x in r[key]]
        if key == "comp":
            return (
                ptr,
                complete.pack(flat, bits),
                np.asarray([x for r in recs for x in r["comp_llr"]], np.float64),
            )
        return (
            ptr,
            complete.pack([x for x, _ in flat], bits),
            np.asarray([p for _, p in flat], np.float64),
        )

    off_ptr, off = csr("off", np.int64)
    gs_ptr, gs_cols = csr("gshift_cols", np.int64)
    _, gs_llr = csr("gshift_llr", np.float64)
    gp_ptr, gp_cols = csr("gph_cols", np.int64)
    c_ptr, c_sig, c_llr = sigs("comp")
    gn_ptr, gn_sig, gn_p = sigs("gnew")
    un_ptr, un_sig, un_p = sigs("unew")
    oracle_arms_save(
        Path(out),
        rows=np.asarray(rows, np.int64),
        off_ptr=off_ptr,
        off=off,
        comp_ptr=c_ptr,
        comp_sig=c_sig,
        comp_llr=c_llr,
        gshift_ptr=gs_ptr,
        gshift_cols=gs_cols,
        gshift_llr=gs_llr,
        gph_ptr=gp_ptr,
        gph_cols=gp_cols,
        gnew_ptr=gn_ptr,
        gnew_sig=gn_sig,
        gnew_p=gn_p,
        unew_ptr=un_ptr,
        unew_sig=un_sig,
        unew_p=un_p,
        rank=np.asarray([r["rank"] for r in recs], np.int64).reshape(-1, 3),
        seconds=np.array(time.time() - t0),
    )
    return out


def oracle_arms_save(path: Path, **arrays: Any) -> None:
    from scripts.prior_mismatch.oracle_arms import _save

    _save(path, **arrays)


def costly_rows(tag: str, basis: str, per: float) -> dict[int, list[int]]:
    """The census's shots with a costly direction, by block."""
    scan = points.ROOT / "gauge_scan" / tag / points.tag(basis, per)
    out: dict[int, list[int]] = {}
    for f in sorted(scan.glob("block_*.npz")):
        z = np.load(f)
        if (z["status"] != 0).any():
            raise SystemExit(f"{f}: a shot failed the census's checks")
        rows = np.flatnonzero(z["costly"] > 0).tolist()
        if rows:
            out[int(f.stem.split("_")[1])] = rows
    return out


def run_scan(args: argparse.Namespace) -> None:
    src = blocks_root(args.tag, args.basis, args.per)
    out = out_root(args.tag, args.basis, args.per, args.costly, args.target) / "scan"
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((src / "prep.json").read_text())
    scale, prep_seed = float(prep["loss_scale"]), int(prep["seed"])
    lo, hi = _block_range(args.block_range)
    tasks: list[tuple[Any, ...]]
    if args.costly:
        want = costly_rows(args.tag, args.basis, args.per)
        tasks = [
            (
                str(src / f"block_{b:05d}.npz"),
                str(out / f"block_{b:05d}.npz"),
                args.basis,
                args.per,
                scale,
                prep_seed,
                rows,
                args.target,
            )
            for b, rows in sorted(want.items())
            if lo <= b < hi
        ]
    else:
        tasks = [
            (
                str(p),
                str(out / p.name),
                args.basis,
                args.per,
                scale,
                prep_seed,
                None,
                args.target,
            )
            for p in sorted(src.glob("block_*.npz"))
            if lo <= int(p.stem.split("_")[1]) < hi
        ]
    tasks = [t for t in tasks if not Path(t[1]).exists()]
    print(
        f"[gauge_arms scan] {args.target} {args.basis} {args.per}"
        f"{' costly shots' if args.costly else ''}: {len(tasks)} blocks",
        flush=True,
    )
    t0 = time.time()
    with Pool(
        args.workers,
        initializer=_init,
        initargs=(str(points.dem_dir(args.basis, args.per)),),
    ) as pool:
        for i, done in enumerate(pool.imap_unordered(_scan_block, tasks)):
            print(
                f"[gauge_arms scan] {i + 1}/{len(tasks)} {Path(done).name} "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    print("GAUGE_ARMS SCAN DONE", flush=True)


def _block_range(text: str | None) -> tuple[int, int]:
    if text is None:
        return 0, 10**9
    a, _, b = text.partition(":")
    return int(a), int(b)


# ---------------------------------------------------------------- decode -


@dataclasses.dataclass
class Scanned:
    """One scanned block's records, the rows decoded and their entries."""

    name: str
    z: dict[str, Array]

    @property
    def rows(self) -> Array:
        """The shots' rows in their block."""
        return self.z["rows"]

    def part(self, key: str, i: int) -> slice:
        """Shot i's slice of the packed entries under key."""
        ptr = self.z[f"{key}_ptr"]
        return slice(int(ptr[i]), int(ptr[i + 1]))


def extension_of(units: list[tuple[Scanned, int]]) -> tuple[Array, dict[bytes, int]]:
    """The columns a group of shots needs (completions, new classes), by bytes."""
    seen: set[bytes] = set()
    for sc, i in units:
        for key in ("comp", "gnew", "unew"):
            seen.update(row.tobytes() for row in sc.z[f"{key}_sig"][sc.part(key, i)])
    order = sorted(seen)
    if not order:
        return np.zeros((0, 0), np.uint8), {}
    ext = np.stack([np.frombuffer(b, np.uint8) for b in order])
    return ext, {b: j for j, b in enumerate(order)}


def cost(sc: Scanned, i: int) -> int:
    """At most the columns shot `i` of a scan adds."""
    return sum(
        int(np.diff(sc.z[f"{k}_ptr"][i : i + 2])[0]) for k in ("comp", "gnew", "unew")
    )


def priors(
    ctx: Any, n_p0: int, blk: Any, sc: Scanned, idx: list[int], col: dict[bytes, int]
) -> tuple[Array, Array]:
    """
    The priors of U and X for the scanned rows `idx` (positions in `sc.rows`).

    Args:
        ctx: the extended context.
        n_p0: the point's own Pauli count (the extension's first column).
        blk: the block's arrays.
        sc: its scan.
        idx: positions in the scan's rows.
        col: extension column of a signature's bytes.

    Returns:
        float32 `[len(idx), n_mech]` priors of U and of X.

    """
    rows = sc.rows[idx]
    block = oracle.Block.load(blk).select(rows)
    base = block.priors(ctx, 0.0, PHANTOM_K)  # E on the extended context
    U, X = base, base.copy()
    n_p = int(ctx.num_mech_pauli)
    ours = np.asarray(ctx.pauli_llr, np.float32)
    p_ours = np.asarray(ctx.pauli_p, np.float64)
    z = sc.z
    for r, i in enumerate(idx):
        # U: E with the classes ours lacks on
        on: dict[int, float] = {}
        s = sc.part("unew", i)
        for row, p in zip(z["unew_sig"][s], z["unew_p"][s], strict=True):
            j = col[row.tobytes()]
            on[j] = gauge.xor_p(on.get(j, 0.0), float(p))
        for j, p in on.items():
            U[r, n_p0 + j] = min(float(llr_of(p)), LIVE_MAX)
        # X: E's Pauli entries back to ours, then the classes modulo the exact gauge
        e = block.select([r])
        touched = np.concatenate([e.shift_cols, e.phantom_cols]).astype(np.int64)
        X[r, touched] = ours[touched]
        s = sc.part("gshift", i)
        X[r, z["gshift_cols"][s]] = np.minimum(z["gshift_llr"][s], LIVE_MAX)
        s = sc.part("gph", i)
        cols = z["gph_cols"][s]
        X[r, cols] = np.minimum(llr_of(PHANTOM_K * p_ours[cols]), LIVE_MAX)
        # X's gauge: our columns outside the exact gauge frozen, the completions on
        s = sc.part("off", i)
        X[r, n_p + z["off"][s]] = BIG_LLR
        on = {}
        s = sc.part("comp", i)
        for row, llr in zip(z["comp_sig"][s], z["comp_llr"][s], strict=True):
            j = col[row.tobytes()]
            on[j] = gauge.xor_p(on.get(j, 0.0), 1.0 / (1.0 + math.exp(float(llr))))
        s = sc.part("gnew", i)
        for row, p in zip(z["gnew_sig"][s], z["gnew_p"][s], strict=True):
            j = col[row.tobytes()]
            on[j] = gauge.xor_p(on.get(j, 0.0), float(p))
        for j, p in on.items():
            X[r, n_p0 + j] = min(float(llr_of(p)), LIVE_MAX) if p < 0.5 else 0.0
    return U, X


def run_anchor(args: argparse.Namespace) -> None:
    """Check that U on the point's own context decodes as the point's arm-E records."""
    src = blocks_root(args.tag, args.basis, args.per)
    path = sorted(src.glob("block_*.npz"))[0]
    blk = np.load(path)
    rec = np.load(src / args.config / "arm_E" / path.name)
    ctx = points.load_context(points.dem_dir(args.basis, args.per))
    dec = decode.ArmDecoder(
        ctx, decode.load_cascade(args.config, None, oracle_arm=True)
    )
    det, lost = decode.inputs(ctx, blk)
    n = args.shots
    llr = oracle.Block.load(blk).take(0, n).priors(ctx, 0.0, PHANTOM_K)
    pred, tier, _ = decode.shots(dec.decode(det[:n], lost[:n], llr))
    same = np.array_equal(pred, rec["pred"][:n]) and np.array_equal(
        tier, rec["tier"][:n]
    )
    print(
        f"[gauge_arms anchor] {n} shots of {path.name}: E decodes "
        f"{'as fig3 records it' if same else 'OTHERWISE than fig3 records it'}",
        flush=True,
    )
    if not same:
        raise SystemExit(1)


def run_decode(args: argparse.Namespace) -> None:
    """
    Decode U and the target's arm on every scanned shot not yet decoded, a
    group of shots at a time on the context extended by the group's columns
    (at most `--group-columns` new ones and `--group-shots` shots a group).
    A block's records are written once all its shots are decoded.
    """
    src = blocks_root(args.tag, args.basis, args.per)
    base = out_root(args.tag, args.basis, args.per, args.costly, args.target)
    ARMS = arms_of(args.target)
    lo, hi = _block_range(args.block_range)
    scans = [
        p
        for p in sorted((base / "scan").glob("block_*.npz"))
        if lo <= int(p.stem.split("_")[1]) < hi
    ]
    outs = {a: base / args.config / f"arm_{a}" for a in ARMS}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    todo = [
        Scanned(p.name, dict(np.load(p)))
        for p in scans
        if not all((outs[a] / p.name).exists() for a in ARMS)
    ]
    ctx0 = points.load_context(points.dem_dir(args.basis, args.per))
    n_p0 = int(ctx0.num_mech_pauli)
    cascade = decode.load_cascade(args.config, None, oracle_arm=True)
    groups: list[list[tuple[Scanned, int]]] = []
    cur: list[tuple[Scanned, int]] = []
    c = 0
    for sc in todo:
        for i in range(len(sc.rows)):
            k = cost(sc, i)
            if cur and (c + k > args.group_columns or len(cur) >= args.group_shots):
                groups.append(cur)
                cur, c = [], 0
            cur.append((sc, i))
            c += k
    if cur:
        groups.append(cur)
    n_shots = sum(len(g) for g in groups)
    print(
        f"[gauge_arms decode] {args.target}: {len(todo)} blocks, {n_shots} shots "
        f"in {len(groups)} groups",
        flush=True,
    )
    res: dict[str, dict[str, dict[str, Array]]] = {}
    left = {sc.name: len(sc.rows) for sc in todo}
    blocks: dict[str, dict[str, Array]] = {}
    t0 = time.time()
    for g, group in enumerate(groups):
        t1 = time.time()
        ext, col = extension_of(group)
        ctx = complete.extend(ctx0, ext) if len(ext) else ctx0
        dec = decode.ArmDecoder(ctx, cascade)
        by_scan: dict[str, tuple[Scanned, list[int]]] = {}
        for sc, i in group:
            by_scan.setdefault(sc.name, (sc, []))[1].append(i)
        for name, (sc, idx) in by_scan.items():
            if name not in blocks:
                blocks[name] = dict(np.load(src / name))
                n = len(sc.rows)
                res[name] = {
                    a: {
                        "pred": np.zeros((n, blocks[name]["obs"].shape[1]), bool),
                        "tier": np.full(n, decode.NONE, dtype="U32"),
                        "iters": np.full(n, -1, np.int32),
                        "ext_cols": np.zeros(n, np.int64),
                    }
                    for a in ARMS
                }
            blk = blocks[name]
            det, lost = decode.inputs(ctx, blk)
            for b in range(0, len(idx), args.batch):
                part = idx[b : b + args.batch]
                rows = sc.rows[part]
                U, X = priors(ctx, n_p0, blk, sc, part, col)
                for a, llr in zip(ARMS, (U, X), strict=True):
                    pred, tier, iters = decode.shots(
                        dec.decode(det[rows], lost[rows], llr)
                    )
                    r = res[name][a]
                    r["pred"][part], r["tier"][part], r["iters"][part] = (
                        pred,
                        tier,
                        iters,
                    )
                    r["ext_cols"][part] = len(ext)
            left[name] -= len(idx)
            if left[name] == 0:
                for a in ARMS:
                    oracle_arms_save(outs[a] / name, rows=sc.rows, **res[name][a])
                obs = blk["obs"][sc.rows]
                w = {
                    a: int((res[name][a]["pred"] != obs).any(axis=1).sum())
                    for a in ARMS
                }
                print(
                    f"[gauge_arms decode] {name}: {len(sc.rows)} shots, wrong "
                    f"{' '.join(f'{a} {w[a]}' for a in ARMS)} "
                    f"({time.time() - t0:.0f} s)",
                    flush=True,
                )
                del res[name], blocks[name]
        dec.release()
        if g < 3 or (g + 1) % 20 == 0:
            print(
                f"[gauge_arms decode] group {g + 1}/{len(groups)}: {len(group)} shots, "
                f"{len(ext)} columns, {time.time() - t1:.0f} s",
                flush=True,
            )
    print("GAUGE_ARMS DECODE DONE", flush=True)


def run_summary(args: argparse.Namespace) -> None:
    """
    Score U against the target's arm on the decoded shots, with the point's ML
    answers behind the cascade: the paired counts, the ratio of the target's
    arm over U (`score.ratio_of_counts`) and the change in the point's logical
    error rate the target makes. With --costly the point has 250 shots a block.
    Each scanned shot without records in both arms widens the interval by one
    shot of the point on either side.
    """
    from scripts.prior_mismatch import score

    src = blocks_root(args.tag, args.basis, args.per)
    base = out_root(args.tag, args.basis, args.per, args.costly, args.target)
    u, t = arms_of(args.target)
    recs = sorted((base / args.config / f"arm_{t}").glob("block_*.npz"))
    both = only_u = only_t = n = 0
    for p in recs:
        ru, rt = np.load(base / args.config / f"arm_{u}" / p.name), np.load(p)
        rows = ru["rows"]
        if not np.array_equal(rows, rt["rows"]):
            raise SystemExit(f"{p.name}: the arms' rows differ")
        obs = np.load(src / p.name)["obs"][rows]
        ml_path = src / "ml" / p.name
        if not ml_path.exists():
            raise SystemExit(f"{p.name}: no ML fallback answers")
        ml_wrong = (np.load(ml_path)["pred"][rows] != obs).any(axis=1)

        def fails(r: Any) -> Array:
            wrong = (r["pred"] != obs).any(axis=1)
            none = r["tier"] == decode.NONE
            out: Array = (wrong & ~none) | (none & ml_wrong)
            return out

        fu, ft = fails(ru), fails(rt)
        both += int((fu & ft).sum())
        only_u += int((fu & ~ft).sum())
        only_t += int((~fu & ft).sum())
        n += len(rows)
    all_shots = len(list(src.glob("block_*.npz"))) * 250 if args.costly else n
    scanned = sum(
        len(np.load(q)["rows"]) for q in sorted((base / "scan").glob("block_*.npz"))
    )
    undecoded = scanned - n
    r = score.ratio_of_counts(both, only_t, only_u, n) if n else None
    draws = (
        np.random.default_rng(0).dirichlet(
            np.array([both, only_t, only_u, n - both - only_t - only_u]) + 0.5,
            size=40_000,
        )
        if n
        else None
    )
    delta = None
    if draws is not None:
        d = (
            (draws[:, 1] - draws[:, 2]) * n / all_shots
        )  # target minus U, per shot of the point
        lo, hi = np.quantile(d, [0.025, 0.975]).tolist()
        delta = [
            (only_t - only_u) / all_shots,
            lo - undecoded / all_shots,
            hi + undecoded / all_shots,
        ]
    out = {
        "basis": args.basis,
        "per": args.per,
        "paper_p": 2 * args.per,
        "target": args.target,
        "costly_shots_only": args.costly,
        "blocks": len(recs),
        "shots": n,
        "scanned_shots": scanned,
        "undecoded_shots": undecoded,
        "point_shots": all_shots,
        "arms": [u, t],
        "both": both,
        f"only_{u}": only_u,
        f"only_{t}": only_t,
        f"fail_{u}": both + only_u,
        f"fail_{t}": both + only_t,
        "ratio_target_over_U": r,
        "ler_change_target_minus_U": delta,
    }
    (base / args.config / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=("scan", "anchor", "decode", "summary"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--basis", required=True, choices=points.BASES)
    ap.add_argument("--per", required=True, type=float)
    ap.add_argument(
        "--target",
        choices=tuple(TARGET_ARM),
        default="exact",
        help="the second arm's gauge: the exact one (X), or ours without its costly "
        "directions (T)",
    )
    ap.add_argument(
        "--costly",
        action="store_true",
        help="only the census's shots with a costly direction",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--block-range", help="A:B, blocks A to B - 1")
    ap.add_argument("--config", default=decode.CONFIG)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument(
        "--group-shots",
        type=int,
        default=500,
        help="decode: at most these shots a graph",
    )
    ap.add_argument(
        "--group-columns",
        type=int,
        default=20000,
        help="decode: at most these new columns a graph",
    )
    ap.add_argument("--shots", type=int, default=64, help="anchor: shots decoded")
    ap.add_argument("--gpu", help="decode and anchor: the card (CUDA_VISIBLE_DEVICES)")
    a = ap.parse_args()
    if a.phase in ("anchor", "decode"):
        if a.gpu is None:
            ap.error("anchor and decode need --gpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    {
        "scan": run_scan,
        "anchor": run_anchor,
        "decode": run_decode,
        "summary": run_summary,
    }[a.phase](a)


if __name__ == "__main__":
    main()
