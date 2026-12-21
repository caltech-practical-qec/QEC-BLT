"""
Score fixed-point decodes against the float decode, paired on the same shots,
with the ML decoder behind both.

    python -m scripts.bp_quantization.score --shots <runs/prior_mismatch> \
        --float float_m --arms q8_m q6_m q5_m q4_m --skip-tuning \
        --out scripts/bp_quantization/data/results.json

A shot fails when it is accepted wrongly, or left unaccepted and the ML
decoder's recorded answer is wrong. Each arm is paired with the float decode
(or with its own `--float` label): the shots only one of the two fails, the
exact two-sided test on them, the paired ratio of failures with a credible
interval, and the share of shots accepted by each read. The "all" row pools
the rates' shots, so it is weighted by each rate's shots.

Scored: every block of each point asked for, or each point's first N
(`--first`), less the tuning blocks with `--skip-tuning`. A decode that lacks
a scored block, or whose records name more than one writer (`shots.IDENTITY`),
is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.bp_quantization import shots, variant

CONFIDENCE = 0.95
#: The tuning blocks: each memory's first 40 at stored rate 0.0025.
TUNING = (0.0025, 40)


def exact_p(only_a: int, only_b: int) -> float:
    """
    Give the exact two-sided p of discordant counts under "a failure on
    either side alone is equally likely"; 1.0 with no discordant shot.
    """
    if only_a + only_b == 0:
        return 1.0
    from scipy.stats import binomtest

    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def paired_ratio(
    both: int, only_arm: int, only_ref: int, n: int, draws: int = 40_000
) -> tuple[float, float, float] | None:
    """
    Give the arm's failures over the reference's on the same shots.

    The four outcomes of a paired shot get the Jeffreys posterior (a
    Dirichlet at the counts plus one half); the interval is the central one
    of the ratio's posterior, drawn from a fixed seed.

    Args:
        both: the shots both fail.
        only_arm: the shots only the arm fails.
        only_ref: the shots only the reference fails.
        n: the shots.
        draws: posterior draws.

    Returns:
        `(ratio, low, high)` at `CONFIDENCE`, or None when the reference has
        no failure.

    """
    if both + only_ref == 0:
        return None
    counts = np.array([both, only_arm, only_ref, n - both - only_arm - only_ref])
    p = np.random.default_rng(0).dirichlet(counts + 0.5, size=draws)
    r = (p[:, 0] + p[:, 1]) / (p[:, 0] + p[:, 2])
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(r, [tail, 1.0 - tail])
    return (both + only_arm) / (both + only_ref), float(low), float(high)


def outcome(
    pred: shots.Array, tier: shots.Array, obs: shots.Array, ml_wrong: shots.Array
) -> dict[str, shots.Array]:
    """Split one decode's shots: accepted, wrong accept, failed with the ML behind."""
    accepted = tier != shots.NONE
    wrong = accepted & (pred != obs).any(1)
    return {
        "accepted": accepted,
        "wrong": wrong,
        "failed": wrong | (~accepted & ml_wrong),
    }


def scored_blocks(
    point: Path, first: int | None, skip_tuning: bool = False
) -> list[str]:
    """
    Name a point's blocks that are scored: all, or its first `first`; with
    `skip_tuning`, less the blocks the steps were chosen on (`TUNING`).
    """
    names = [p.name for p in shots.blocks(point)[:first]]
    per, tuned = TUNING
    if skip_tuning and point.name in {shots.point_name(b, per) for b in shots.BASES}:
        names = names[tuned:]
    return names


def check_complete(
    points: list[Path], decodes: list[str], first: int | None, skip_tuning: bool = False
) -> None:
    """
    Refuse points on which a decode lacks a scored block.

    Args:
        points: the directories of the points scored.
        decodes: the labels whose records are scored (the float one, arms).
        first: each point's first this many blocks are scored; None: all.
        skip_tuning: less the blocks the steps were chosen on.

    Raises:
        ValueError: Naming every point without blocks and every missing block.

    """
    gaps = []
    for point in points:
        names = scored_blocks(point, first, skip_tuning)
        if not names:
            gaps.append(f"{point}: no blocks")
            continue
        for label in decodes:
            folder = shots.record_dir(point, label)
            lack = [n for n in names if not (folder / n).exists()]
            if lack:
                gaps.append(
                    f"knob_{label} at {point.name} lacks {len(lack)} of "
                    f"{len(names)} blocks: {shots.name_blocks(lack)}"
                )
    if gaps:
        raise ValueError(
            "a decode lacks blocks to score (--first N scores each point's first "
            "N blocks only):\n  " + "\n  ".join(gaps)
        )


def check_identity(
    points: list[Path], label: str, first: int | None, skip_tuning: bool = False
) -> dict[str, Any]:
    """
    Give what wrote a decode's scored records, the same for every one.

    Args:
        points: the directories of the points scored.
        label: the decode's label.
        first: each point's first this many blocks are scored; None: all.
        skip_tuning: less the blocks the steps were chosen on.

    Returns:
        `shots.IDENTITY` key to value (None: the records do not name it).

    Raises:
        ValueError: If the records name more than one writer.

    """
    found: dict[tuple[Any, ...], dict[str, list[str]]] = {}
    for point in points:
        folder = shots.record_dir(point, label)
        for name in scored_blocks(point, first, skip_tuning):
            path = folder / name
            if path.exists():
                ident = shots.record_identity(path)
                found.setdefault(ident, {}).setdefault(point.name, []).append(name)
    if len(found) > 1:
        lines = []
        for ident, where in found.items():
            said = ", ".join(f"{k} {v}" for k, v in zip(shots.IDENTITY, ident))
            for point_name, names in where.items():
                lines.append(f"{said}: {point_name} {shots.name_blocks(names)}")
        raise ValueError(
            f"the records of {label} name more than one commit, src/ state or "
            "decoder digest:\n  " + "\n  ".join(lines)
        )
    ident = next(iter(found), (None,) * len(shots.IDENTITY))
    return dict(zip(shots.IDENTITY, ident, strict=True))


def score_point(
    point: Path,
    arm: str,
    ref: str,
    labels: list[str],
    first: int | None,
    skip_tuning: bool = False,
) -> dict[str, Any]:
    """
    Pair an arm with the reference on the scored blocks of one point.

    Args:
        point: the point's directory.
        arm: the arm's label.
        ref: the reference's label.
        labels: the cascade's accept labels, in read order.
        first: count only each point's first this many blocks; None: all.
        skip_tuning: less the blocks the steps were chosen on.

    Returns:
        The counts.

    Raises:
        ValueError: If `check_complete` refuses, or an ML file's `decoded` mask
            misses a shot that either decode leaves unaccepted.

    """
    check_complete([point], [ref, arm], first, skip_tuning)
    a_dir, r_dir = shots.record_dir(point, arm), shots.record_dir(point, ref)
    names = scored_blocks(point, first, skip_tuning)
    index = {label: i for i, label in enumerate(labels)}
    index[shots.NONE] = len(labels)
    t = {
        "blocks": len(names), "shots": 0, "both": 0, "only_arm": 0, "only_ref": 0,
        "wrong_only_arm": 0, "wrong_only_ref": 0,
    }  # fmt: skip
    sides: dict[str, dict[str, Any]] = {
        k: {"right": 0, "wrong": 0, "unaccepted": 0, "failed": 0,
            "by_read": np.zeros(len(labels) + 1, dtype=np.int64)}
        for k in ("arm", "ref")
    }  # fmt: skip
    for name in names:
        with np.load(point / name) as z:
            obs = z["obs"].astype(bool)
        with np.load(point / "ml" / name) as z:
            ml_wrong = (z["pred"].astype(bool) != obs).any(1)
            decoded = z["decoded"].astype(bool) if "decoded" in z else None
        got = {}
        for key, d in (("arm", a_dir), ("ref", r_dir)):
            pred, tier = shots.load_record(d / name)
            o = outcome(pred, tier, obs, ml_wrong)
            got[key] = o
            s = sides[key]
            s["right"] += int((o["accepted"] & ~o["wrong"]).sum())
            s["wrong"] += int(o["wrong"].sum())
            s["unaccepted"] += int((~o["accepted"]).sum())
            s["failed"] += int(o["failed"].sum())
            s["by_read"] += np.bincount(
                [index[x] for x in tier.tolist()], minlength=len(labels) + 1
            )
        if decoded is not None:
            lack = ~decoded & ~(got["arm"]["accepted"] & got["ref"]["accepted"])
            if lack.any():
                raise ValueError(
                    f"{point.name}: ml/{name} did not decode {int(lack.sum())} "
                    "shot(s) a decode leaves unaccepted (an ML file written for "
                    "other decodes' unaccepted shots)"
                )
        fa, fr = got["arm"]["failed"], got["ref"]["failed"]
        wa, wr = got["arm"]["wrong"], got["ref"]["wrong"]
        t["shots"] += len(obs)
        t["both"] += int((fa & fr).sum())
        t["only_arm"] += int((fa & ~fr).sum())
        t["only_ref"] += int((fr & ~fa).sum())
        t["wrong_only_arm"] += int((wa & ~wr).sum())
        t["wrong_only_ref"] += int((wr & ~wa).sum())
    for s in sides.values():
        s["by_read"] = s["by_read"].tolist()
    return {**t, **sides}


def arm_format(points: list[Path], arm: str) -> str | None:
    """
    Give the message format the arm's records name.

    Args:
        points: the directories of the points scored.
        arm: the arm's label.

    Returns:
        The format, or None when no record names one.

    Raises:
        ValueError: If two points' records name different formats.

    """
    found = set()
    for point in points:
        records = sorted(shots.record_dir(point, arm).glob("block_*.npz"))
        if records:
            found.add(shots.record_format(records[0]))
    if len(found) > 1:
        raise ValueError(f"the records of {arm} name several formats: {found}")
    return found.pop() if found else None


def add(a: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    """Add two points' counts."""
    if a is None:
        copy: dict[str, Any] = json.loads(json.dumps(b))
        return copy
    out: dict[str, Any] = {}
    for k, v in b.items():
        if isinstance(v, dict):
            out[k] = add(a[k], v)
        elif isinstance(v, list):
            out[k] = [x + y for x, y in zip(a[k], v, strict=True)]
        else:
            out[k] = a[k] + v
    return out


def finish(t: dict[str, Any]) -> dict[str, Any]:
    """Add the test, the ratio and the cumulative shares to a table of counts."""
    t = dict(t)
    t["p"] = exact_p(t["only_arm"], t["only_ref"])
    t["wrong_p"] = exact_p(t["wrong_only_arm"], t["wrong_only_ref"])
    r = paired_ratio(t["both"], t["only_arm"], t["only_ref"], t["shots"])
    t["ratio"] = None if r is None else {"value": r[0], "low": r[1], "high": r[2]}
    for key in ("arm", "ref"):
        by = np.asarray(t[key]["by_read"], dtype=np.float64)
        t[key] = dict(
            t[key], accepted_by_read=(np.cumsum(by[:-1]) / t["shots"]).tolist()
        )
    return t


def block_set(
    first: int | None, per: list[float], basis: list[str], skip_tuning: bool = False
) -> str:
    """Say which blocks are scored, as the tables state it."""
    where = (
        f"p = {', '.join(f'{100 * p:g}%' for p in per)}; {' and '.join(basis)} memory"
    )
    said = (
        f"every block of each point ({where})"
        if first is None
        else f"each point's first {first} blocks only ({where})"
    )
    tuned_per, tuned = TUNING
    if skip_tuning and tuned_per in per:
        said += (
            f", less the first {tuned} of each memory at p = {100 * tuned_per:g}% "
            "(the steps were chosen on them)"
        )
    return said


def main() -> None:
    """Print the tables and write them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=Path, required=True, help="runs/prior_mismatch")
    ap.add_argument("--tag", default="fig2")
    ap.add_argument(
        "--float",
        dest="ref",
        nargs="+",
        required=True,
        help="the reference's label (float), or one per arm, paired in order",
    )
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--per", type=float, nargs="*", default=list(shots.RATES))
    ap.add_argument("--basis", nargs="*", default=list(shots.BASES))
    ap.add_argument(
        "--first",
        type=int,
        help="score each point's first this many blocks only (default: every "
        "block; a decode that lacks one is refused)",
    )
    ap.add_argument(
        "--skip-tuning",
        action="store_true",
        help="leave out the blocks the steps were chosen on (a table of results)",
    )
    ap.add_argument("--config", default=variant.CONFIG)
    ap.add_argument("--out", type=Path, help="write the tables (JSON)")
    a = ap.parse_args()
    if a.skip_tuning and a.first is not None:
        raise SystemExit(
            "--skip-tuning scores the blocks after the tuning ones: not with --first"
        )
    if len(a.ref) not in (1, len(a.arms)):
        raise SystemExit(
            f"one --float label, or one per arm: {len(a.ref)} for {len(a.arms)} arms"
        )
    ref_of = dict(zip(a.arms, a.ref * len(a.arms) if len(a.ref) == 1 else a.ref))
    decodes = list(dict.fromkeys([*a.ref, *a.arms]))
    labels = variant.labels(a.config)
    points = [shots.point_dir(a.shots, b, p, a.tag) for p in a.per for b in a.basis]
    try:
        check_complete(points, decodes, a.first, a.skip_tuning)
        made_by = {
            x: check_identity(points, x, a.first, a.skip_tuning) for x in decodes
        }
    except ValueError as e:
        raise SystemExit(f"score refused: {e}") from None
    result: dict[str, Any] = {
        "config": a.config, "float": a.ref[0] if len(a.ref) == 1 else ref_of,
        "labels": labels,
        "first_blocks": a.first, "skip_tuning": a.skip_tuning,
        "per": a.per, "basis": a.basis,
        "blocks": block_set(a.first, a.per, a.basis, a.skip_tuning),
        "confidence": CONFIDENCE, "formats": {}, "made_by": made_by, "arms": {},
    }  # fmt: skip
    print(f"blocks scored: {result['blocks']}")
    for arm in a.arms:
        rows: dict[str, Any] = {}
        total = None
        result["formats"][arm] = arm_format(points, arm)
        for per in a.per:
            pooled = None
            for basis in a.basis:
                point = shots.point_dir(a.shots, basis, per, a.tag)
                t = score_point(point, arm, ref_of[arm], labels, a.first, a.skip_tuning)
                rows[f"{per:g} {basis}"] = finish(t)
                pooled = add(pooled, t)
            if pooled is None:
                continue
            rows[f"{per:g}"] = finish(pooled)
            total = add(total, pooled)
        if total is not None:
            rows["all"] = finish(total)
        result["arms"][arm] = rows
        print(
            f"\n== {arm} against {ref_of[arm]} "
            "(failed = wrong accept, or unaccepted and the ML wrong; ratio with "
            f"its {CONFIDENCE:.0%} credible interval; all: the rates' shots pooled)"
        )
        for key, t in rows.items():
            if " " in key:
                continue  # one memory: in the JSON
            r = t["ratio"]
            ratio = (
                "n/a"
                if r is None
                else f"{r['value']:.3f} ({r['low']:.3f} to {r['high']:.3f})"
            )
            print(
                f"{key:>7}: {t['shots']:,} shots | failed {t['arm']['failed']} vs "
                f"{t['ref']['failed']}, one only {t['only_arm']} / {t['only_ref']} "
                f"(p = {t['p']:.3g}), ratio {ratio} | wrong accepts "
                f"{t['arm']['wrong']} vs {t['ref']['wrong']}, unaccepted "
                f"{t['arm']['unaccepted']} vs {t['ref']['unaccepted']}"
            )
            if key != "all":
                for side, name in (("arm", arm), ("ref", ref_of[arm])):
                    share = " ".join(
                        f"{100 * x:.2f}" for x in t[side]["accepted_by_read"]
                    )
                    print(f"         accepted by each read, %, {name}: {share}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
