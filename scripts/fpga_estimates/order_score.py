"""
Score the sub-layer order test: each arm's accepts by read and its wrong
accepts, and each arm paired with arm A on the same shots.

    python -m scripts.fpga_estimates.order_score --shots <runs/prior_mismatch> \
        --records <records> --per 0.0025 \
        --out scripts/fpga_estimates/out/order_test.json

BP alone is scored. By read r an arm has accepted a shot when a read up to r
accepted it, wrongly when its observables are not the truth. Paired with arm A
at each read: the shots one arm alone has accepted, the exact two-sided test
on them, and the difference of the shares with its credible interval; the
same for the wrong accepts, with their ratio (arm over A). The intervals give
a shot's four paired outcomes the Jeffreys posterior, a Dirichlet at the
counts plus one half, drawn from a fixed seed.

Rows: each rate with both memories pooled, each rate and memory (JSON only),
and "all". Scored: every block of each point, or its first N (`--first`). An
arm that lacks a scored block, or whose records name more than one writer or
another digest than its decoder's, is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.fpga_estimates import order_shots as shots
from scripts.fpga_estimates import order_tables as tables
from scripts.fpga_estimates import order_variant as variant

CONFIDENCE = 0.95


def exact_p(only_a: int, only_b: int) -> float:
    """
    Give the exact two-sided p of discordant counts under "a shot on either
    side alone is equally likely"; 1.0 with no discordant shot.
    """
    if only_a + only_b == 0:
        return 1.0
    from scipy.stats import binomtest

    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def _posterior(both: int, only_arm: int, only_ref: int, n: int, draws: int) -> Any:
    """Draw the four outcomes' probabilities of a paired shot (module docstring)."""
    counts = np.array([both, only_arm, only_ref, n - both - only_arm - only_ref])
    return np.random.default_rng(0).dirichlet(counts + 0.5, size=draws)


def _central(x: Any) -> tuple[float, float]:
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(x, [tail, 1.0 - tail])
    return float(low), float(high)


def paired_diff(
    both: int, only_arm: int, only_ref: int, n: int, draws: int = 40_000
) -> tuple[float, float, float]:
    """
    Give the arm's share less the reference's on the same `n` shots.

    Args:
        both: the shots both count (accepted, or wrongly accepted).
        only_arm: the shots only the arm counts.
        only_ref: the shots only the reference counts.
        n: the shots.
        draws: posterior draws.

    Returns:
        `(difference, low, high)` at `CONFIDENCE`.

    """
    p = _posterior(both, only_arm, only_ref, n, draws)
    return ((only_arm - only_ref) / n, *_central(p[:, 1] - p[:, 2]))


def paired_ratio(
    both: int, only_arm: int, only_ref: int, n: int, draws: int = 40_000
) -> tuple[float, float, float] | None:
    """
    Give the arm's count over the reference's on the same shots.

    Args:
        both, only_arm, only_ref, n, draws: as `paired_diff`'s.

    Returns:
        `(ratio, low, high)` at `CONFIDENCE`, or None when the reference
        counts no shot.

    """
    if both + only_ref == 0:
        return None
    p = _posterior(both, only_arm, only_ref, n, draws)
    ratio = (both + only_arm) / (both + only_ref)
    return (ratio, *_central((p[:, 0] + p[:, 1]) / (p[:, 0] + p[:, 2])))


def scored_blocks(point: Path, first: int | None) -> list[str]:
    """Name a point's blocks that are scored: all, or its first `first`."""
    return [p.name for p in shots.blocks(point)[:first]]


def check_records(
    records: Path, points: list[Path], first: int | None, digests: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """
    Give what wrote each arm's scored records, refusing what `order_score`
    refuses (module docstring).

    Args:
        records: the records' directory.
        points: the directories of the points scored.
        first: each point's first this many blocks are scored; None: all.
        digests: arm letter to its decoder's digest now.

    Returns:
        Arm letter to `order_shots.IDENTITY` key to value.

    Raises:
        ValueError: Naming every point without blocks, every missing block,
            and every arm with records of several writers or another digest.

    """
    gaps = [f"{p}: no blocks" for p in points if not scored_blocks(p, first)]
    made_by: dict[str, dict[str, Any]] = {}
    for letter, digest in digests.items():
        folder = variant.ARMS[letter].folder
        found: dict[tuple[Any, ...], list[str]] = {}
        for point in points:
            names = scored_blocks(point, first)
            where = shots.record_dir(records, folder, point)
            lack = [n for n in names if not (where / n).exists()]
            if lack:
                gaps.append(
                    f"{folder} at {point.name} lacks {len(lack)} of {len(names)} "
                    f"blocks: {shots.name_blocks(lack)}"
                )
            for n in sorted(set(names) - set(lack)):
                ident = shots.record_identity(where / n)
                found.setdefault(ident, []).append(f"{point.name}/{n}")
        if len(found) > 1:
            said = "; ".join(f"{ident}: {len(v)} records" for ident, v in found.items())
            gaps.append(f"{folder}'s records name more than one writer: {said}")
        ident = next(iter(found), (None,) * len(shots.IDENTITY))
        made_by[letter] = dict(zip(shots.IDENTITY, ident, strict=True))
        if found and made_by[letter]["decoder_digest"] != digest:
            gaps.append(
                f"{folder}'s records name digest {made_by[letter]['decoder_digest']}, "
                f"not its decoder's {digest}: the arm changed since they were written"
            )
    if gaps:
        raise ValueError("\n  ".join(["the records cannot be scored:", *gaps]))
    return made_by


def point_counts(
    records: Path, point: Path, letters: list[str], labels: list[str], first: int | None
) -> dict[str, Any]:
    """
    Count one point's scored blocks: each arm's accepts and wrong accepts at
    each read, and each arm's pairs with `variant.REF`.

    Args:
        records: the records' directory.
        point: the point's directory.
        letters: the arms, `variant.REF` among them.
        labels: the decoders' accept labels, in read order.
        first: count only the point's first this many blocks; None: all.

    Returns:
        The counts (`finish` turns them into a row).

    """
    n_reads = len(labels)
    zeros = [0] * n_reads
    pair = {"both": zeros, "only_arm": zeros, "only_ref": zeros}
    t: dict[str, Any] = {
        "blocks": 0,
        "shots": 0,
        "arms": {
            x: {"by_read": [0] * (n_reads + 1), "wrong_at": zeros} for x in letters
        },
        "pairs": {
            x: {"accepted": dict(pair), "wrong": dict(pair)}
            for x in letters
            if x != variant.REF
        },
    }
    for name in scored_blocks(point, first):
        obs = shots.truth(point / name)
        got = {}
        for x in letters:
            folder = shots.record_dir(records, variant.ARMS[x].folder, point)
            pred, tier = shots.load_record(folder / name)
            if pred.shape != obs.shape:
                raise ValueError(f"{folder / name}: {pred.shape}; block {obs.shape}")
            idx = shots.read_index(tier, labels)
            wrong = (idx < n_reads) & (pred != obs).any(1)
            got[x] = (idx, wrong)
            s = t["arms"][x]
            by = np.bincount(idx, minlength=n_reads + 1)
            s["by_read"] = (np.asarray(s["by_read"]) + by).tolist()
            at = np.bincount(idx[wrong], minlength=n_reads)
            s["wrong_at"] = (np.asarray(s["wrong_at"]) + at).tolist()
        t["blocks"] += 1
        t["shots"] += len(obs)
        ref_idx, ref_wrong = got[variant.REF]
        reads = np.arange(n_reads)[:, None]
        for x, p in t["pairs"].items():
            idx, wrong = got[x]
            a_acc, r_acc = idx[None, :] <= reads, ref_idx[None, :] <= reads
            for kind, a, r in (
                ("accepted", a_acc, r_acc),
                ("wrong", a_acc & wrong[None, :], r_acc & ref_wrong[None, :]),
            ):
                c = p[kind]
                for key, hit in (
                    ("both", a & r),
                    ("only_arm", a & ~r),
                    ("only_ref", r & ~a),
                ):
                    c[key] = (np.asarray(c[key]) + hit.sum(1)).tolist()
    return t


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


def finish(t: dict[str, Any], reads: list[int]) -> dict[str, Any]:
    """Turn counts into a row: the shares, the tests and the intervals."""
    n = t["shots"]
    row: dict[str, Any] = {"blocks": t["blocks"], "shots": n, "arms": {}, "against": {}}
    for x, s in t["arms"].items():
        by = np.asarray(s["by_read"])
        row["arms"][x] = {
            "accepted_by_read": (np.cumsum(by[:-1]) / n).tolist(),
            "unaccepted": int(by[-1]),
            "wrong_by_read": np.cumsum(s["wrong_at"]).tolist(),
            "wrong": int(np.sum(s["wrong_at"])),
        }
    for x, p in t["pairs"].items():
        out: dict[str, list[dict[str, Any]]] = {"accepted": [], "wrong": []}
        for kind in out:
            c = p[kind]
            for i, read in enumerate(reads):
                k = (c["both"][i], c["only_arm"][i], c["only_ref"][i])
                item: dict[str, Any] = {
                    "read": read,
                    "both": k[0],
                    "only_arm": k[1],
                    "only_ref": k[2],
                    "p": exact_p(k[1], k[2]),
                }
                if kind == "accepted":
                    d = paired_diff(*k, n)
                    item["diff"] = {"value": d[0], "low": d[1], "high": d[2]}
                else:
                    r = paired_ratio(*k, n)
                    item["ratio"] = (
                        None
                        if r is None
                        else {"value": r[0], "low": r[1], "high": r[2]}
                    )
                out[kind].append(item)
        row["against"][x] = out
    return row


def score(
    shots_dir: Path,
    records: Path,
    per: list[float],
    basis: list[str],
    first: int | None = None,
    tag: str = "fig2",
    arms: list[str] | None = None,
) -> dict[str, Any]:
    """
    Score the arms on the blocks asked for.

    Args:
        shots_dir: the prior-mismatch study's run directory.
        records: the records' directory.
        per: the stored rates.
        basis: the memories.
        first: each point's first this many blocks; None: every block.
        tag: the blocks' tag.
        arms: the arms scored, by letter or name, `variant.REF` among them;
            None: every arm.

    Returns:
        The tables (the JSON `order_score` writes).

    Raises:
        ValueError: what `check_records` refuses, or arms without `variant.REF`.

    """
    from alg_decoder import config

    chosen = {variant.arm(x).letter for x in arms} if arms else set(variant.ARMS)
    letters = [x for x in variant.ARMS if x in chosen]
    if variant.REF not in letters:
        raise ValueError(f"the arms scored must include {variant.REF}, the reference")
    cfgs = {x: variant.cascade(x) for x in letters}
    digests = {x: config.digest(c.decoder) for x, c in cfgs.items()}
    if len({tuple(variant.labels(c)) for c in cfgs.values()}) != 1:
        raise ValueError("the arms' reads differ")
    labels = variant.labels(cfgs[variant.REF])
    reads = variant.reads(cfgs[variant.REF])
    points = {(p, b): shots.point_dir(shots_dir, b, p, tag) for p in per for b in basis}
    made_by = check_records(records, list(points.values()), first, digests)
    rows: dict[str, Any] = {}
    total = None
    for p in per:
        pooled = None
        for b in basis:
            t = point_counts(records, points[(p, b)], letters, labels, first)
            rows[f"{p:g} {b}"] = finish(t, reads)
            pooled = add(pooled, t)
        if pooled is not None:
            rows[f"{p:g}"] = finish(pooled, reads)
            total = add(total, pooled)
    if total is not None:
        rows["all"] = finish(total, reads)
    where = f"stored p {', '.join(f'{p:g}' for p in per)}; {' and '.join(basis)} memory"
    return {
        "config": variant.CONFIG,
        "ref": variant.REF,
        "labels": labels,
        "reads": reads,
        "key_reads": list(variant.KEY_READS),
        "per": per,
        "paper_p": [shots.paper_p(p) for p in per],
        "basis": basis,
        "first_blocks": first,
        "blocks": (
            f"every block of each point ({where})"
            if first is None
            else f"each point's first {first} blocks only ({where})"
        ),
        "confidence": CONFIDENCE,
        "arms": {
            x: {
                "name": variant.ARMS[x].name,
                "what": variant.ARMS[x].what,
                **variant.describe(x, cfgs[x]),
                "made_by": made_by[x],
            }
            for x in letters
        },
        "rows": rows,
    }


def main() -> None:
    """Print the tables and write them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shots", type=Path, required=True, help="runs/prior_mismatch")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--tag", default="fig2")
    ap.add_argument("--per", type=float, nargs="*", default=list(shots.RATES))
    ap.add_argument("--basis", nargs="*", default=list(shots.BASES))
    ap.add_argument("--first", type=int, help="score each point's first N blocks")
    ap.add_argument("--arms", nargs="*", help="arms scored (default all; with A)")
    ap.add_argument("--out", type=Path, help="write the JSON, and beside it the .md")
    a = ap.parse_args()
    try:
        result = score(a.shots, a.records, a.per, a.basis, a.first, a.tag, a.arms)
    except ValueError as e:
        raise SystemExit(f"score refused: {e}") from None
    text = tables.markdown(result)
    print(text, end="")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        a.out.with_suffix(".md").write_text(text, encoding="utf-8")
        print(f"\nwrote {a.out} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
