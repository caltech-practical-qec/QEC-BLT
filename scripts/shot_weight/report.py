"""
The study's tables: the two records of every shard reduced per weight bin.

A bin counts the rounds both decoders recorded, in round order: those the
stopping rule gives on the ML's failures (`weight.stop_rounds`), or exactly a
design's `target_rounds` (with atom loss). On those shots, at cut k:

- `ml`: the ML decoder alone (the ML-only decoder).
- `alone`: the cascade's first k stages with nothing behind them. A shot one of
  them accepts with the wrong answer is a wrong accept; a shot none accepts is
  unaccepted and counts as a failure.
- `then_ml` (BP+ML): the shots the first k stages do not accept take the ML's
  answer.
- `ml_first` (BLT): the ML answers the shots it is sure of, then as `then_ml`.

Every cut is read off the one record of the whole cascade (`decode`). The
functions take the design module, `weight` (default) or `loss_design`, and the
name of the cascade's records. `atom_cost` fits what one lost atom costs in
Pauli mechanisms; `combined` regroups bins by the combined weight. Intervals are
95%: the stopping rule's own for the ML (`weight.interval`), Clopper-Pearson
otherwise.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.shot_weight import store, weight
from scripts.shot_weight.store import NONE

#: The cascade's record name, and the ML's (`decode_shards`).
BP, ML = "bp", "ml"

Bits = npt.NDArray[np.bool_]


@dataclasses.dataclass
class Bin:
    """
    One bin's counted shots under both decoders.

    Attributes:
        lo: the bin's lowest weight.
        p: its physical error rate.
        stop: how the rule stopped on the ML's failures ("shots", "failures",
            or None while the bin is open).
        ml_wrong: bool `[shots]` the ML alone is wrong.
        ml_sure: bool `[shots]` the ML's answer clears its margin.
        bp_wrong: bool `[shots]` the cascade's prediction is wrong (read with
            `stage`: meaningless where no stage accepted).
        stage: int `[shots]` the accepting stage's index, -1 where none did.
        num_stages: the cascade's stages.
        atoms: int `[shots]` the atoms each shot lost, each lost atom counted
            once (`store.shard_atoms`); None for loss-free shots.

    """

    lo: int
    p: float
    stop: str | None
    ml_wrong: Bits
    ml_sure: Bits
    bp_wrong: Bits
    stage: npt.NDArray[np.int64]
    num_stages: int
    atoms: npt.NDArray[np.int64] | None = None

    @property
    def shots(self) -> int:
        """The counted shots."""
        return int(self.ml_wrong.size)

    def accepted(self, k: int) -> Bits:
        """Give the shots one of the first `k` stages accepted."""
        return (self.stage >= 0) & (self.stage < k)

    def alone(self, k: int) -> Bits:
        """Give the failures of the first `k` stages with nothing behind them."""
        took = self.accepted(k)
        return (took & self.bp_wrong) | ~took

    def then_ml(self, k: int) -> Bits:
        """Give the failures of the first `k` stages with the ML behind them."""
        took = self.accepted(k)
        return (took & self.bp_wrong) | (~took & self.ml_wrong)

    def ml_first(self, k: int) -> Bits:
        """
        Give the failures of the ML where it is sure, then the first `k`
        stages, then the ML.
        """
        return np.where(self.ml_sure, self.ml_wrong, self.then_ml(k))


def load_bin(
    root: Path,
    basis: str,
    lo: int,
    labels: list[str],
    design: Any = weight,
    bp: str | None = None,
    partial: bool = False,
) -> Bin | None:
    """
    Load a bin's counted shots.

    Args:
        root: the study's root.
        basis: the memory.
        lo: the bin's lowest weight.
        labels: the label each stage's accepts carry, in cascade order
            (`decode.stage_labels`).
        design: the design the bin belongs to.
        bp: the name of the cascade's records (default `BP`).
        partial: with a design's `target_rounds`, count the rounds recorded
            so far when they fall short of it (an interim table; `stop` None).

    Returns:
        The bin, or None when no shard of it is recorded by both decoders.

    Raises:
        ValueError: If a record names an unknown stage; with `target_rounds`,
            also if the shards are inconsistent, the records come from more
            than one decoder, or (unless `partial`) fall short of the target.

    """
    bp = BP if bp is None else bp
    target = design.target_rounds(lo) if hasattr(design, "target_rounds") else None
    ml_wrong, ml_sure, bp_wrong, tiers, atoms, at = [], [], [], [], [], 0
    sources: dict[str, set[Any]] = {"bp": set(), "tree": set(), "ml": set()}
    for path in store.bin_shards(root, basis, lo, design):
        start, end = store.shard_rounds(path)
        if target is not None and start >= target:
            break  # past the design's rounds
        recs = [root / "records" / name / path.name for name in (ML, bp)]
        if target is None and (start != at or not all(r.exists() for r in recs)):
            break
        if start != at:
            raise ValueError(
                f"bin {lo} {basis}: {path.name} starts at round {start}, not {at}: "
                "shards overlap or one is missing"
            )
        if not all(r.exists() for r in recs):
            break
        ml_rec, bp_rec = (store.Record.load(r) for r in recs)
        if target is not None:
            for rec in (ml_rec, bp_rec):
                if (
                    rec.meta.get("shard") != path.stem
                    or rec.wrong.size != (end - start) * design.BIN
                ):
                    raise ValueError(
                        f"bin {lo} {basis}: a {rec.decoder} record is not "
                        f"of {path.name}"
                    )
            sources["bp"].add(
                (
                    bp_rec.meta.get("config"),
                    bp_rec.meta.get("decoder_digest"),
                    tuple(bp_rec.meta.get("rates") or ()),
                )
            )
            sources["tree"].add(bp_rec.meta.get("decoder_tree") or None)
            sources["ml"].add(
                (
                    ml_rec.meta.get("config"),
                    ml_rec.meta.get("checkpoint"),
                    ml_rec.meta.get("margin"),
                )
            )
        ml_wrong.append(ml_rec.wrong.astype(bool))
        ml_sure.append(ml_rec.sure.astype(bool))
        bp_wrong.append(bp_rec.wrong.astype(bool))
        tiers.append(bp_rec.tier)
        atoms.append(store.shard_atoms(path))
        at = end
    if not ml_wrong:
        return None
    wrong = np.concatenate(ml_wrong)
    if target is None:
        rounds, stop = design.stop_rounds(wrong)
    else:
        # a record may lack rates or tree: one of each, or unknown
        bp_ids = {(c, d) for c, d, _ in sources["bp"]}
        rates = {r for _, _, r in sources["bp"] if r}
        trees = sources["tree"] - {None}
        if (
            len(bp_ids) > 1
            or len(rates) > 1
            or len(trees) > 1
            or len(sources["ml"]) > 1
        ):
            raise ValueError(
                f"bin {lo} {basis}: records from more than one decoder: {sources}"
            )
        if at < target and not partial:
            raise ValueError(
                f"bin {lo} {basis}: {at} of {target} rounds recorded by both decoders"
            )
        rounds, stop = min(at, target), ("shots" if at >= target else None)
    n = rounds * design.BIN
    tier = np.concatenate(tiers)[:n]
    index = {label: i for i, label in enumerate(labels)}
    index[NONE] = -1
    unknown = sorted(set(tier.tolist()) - set(index))
    if unknown:
        raise ValueError(f"bin {lo}: records name stages {unknown}, not {labels}")
    stage = np.array([index[t] for t in tier.tolist()], dtype=np.int64)
    have = [a for a in atoms if a is not None]
    lost = np.concatenate(have)[:n] if len(have) == len(atoms) else None
    return Bin(
        lo, design.rate(lo), stop, wrong[:n], np.concatenate(ml_sure)[:n],
        np.concatenate(bp_wrong)[:n], stage, len(labels), lost,
    )  # fmt: skip


def table(
    root: Path,
    basis: str,
    labels: list[str],
    design: Any = weight,
    bp: str | None = None,
    partial: bool = False,
) -> list[Bin]:
    """Load every bin of a memory both decoders recorded (`partial`: `load_bin`)."""
    bins = (
        load_bin(root, basis, lo, labels, design, bp, partial) for lo in design.bins()
    )
    return [b for b in bins if b is not None]


def pooled(tables: list[list[Bin]]) -> list[Bin]:
    """
    Pool memories bin by bin: the bins every memory has, their shots added.

    Args:
        tables: per memory its bins (`table` or `combined`).

    Returns:
        The pooled bins; `stop` is kept where the memories agree on it, and
        `p` is the mean rate of the pooled shots (the bin's own rate where
        the memories share it).

    """
    out = []
    for lo in sorted({b.lo for t in tables for b in t}):
        parts = [b for t in tables for b in t if b.lo == lo]
        if len(parts) != len(tables):
            continue
        stops = {b.stop for b in parts}
        rates = {b.p for b in parts}
        shots = sum(b.shots for b in parts)
        out.append(
            Bin(
                lo,
                rates.pop()
                if len(rates) == 1
                else sum(b.p * b.shots for b in parts) / shots,
                stops.pop() if len(stops) == 1 else None,
                np.concatenate([b.ml_wrong for b in parts]),
                np.concatenate([b.ml_sure for b in parts]),
                np.concatenate([b.bp_wrong for b in parts]),
                np.concatenate([b.stage for b in parts]),
                parts[0].num_stages,
                None
                if any(b.atoms is None for b in parts)
                else np.concatenate([b.atoms for b in parts]),
            )
        )
    return out


def shot_weights(b: Bin, design: Any = weight) -> npt.NDArray[np.int64]:
    """Give each shot's weight: a bin's shots are round-major, weight-minor."""
    width = int(design.BIN)
    return b.lo + np.arange(b.shots, dtype=np.int64) % width


def combined(
    bins: list[Bin],
    share: float,
    design: Any = weight,
    min_shots: int = weight.MIN_SHOTS // 10,
) -> list[Bin]:
    """
    Regroup a memory's bins with atom loss by the combined weight
    w + `share` * (atoms lost), in bins of `design.BIN`.

    Every bin that feeds a combined bin gives it the same number of rounds, so
    that a bin drawn longer does not outweigh its neighbors (`_regroup`). A
    shot keeps the rate it was drawn and decoded at; a combined bin carries
    the mean rate of its shots and `stop` None.

    Args:
        bins: the memory's bins (`table`), every one with its atoms lost.
        share: what one lost atom counts for, in Pauli mechanisms.
        design: the design the bins belong to.
        min_shots: a combined bin with fewer shots is left out.

    Returns:
        The combined bins by their lowest combined weight, a multiple of
        `design.BIN`.

    Raises:
        ValueError: If a bin has no atoms lost (loss-free shots).

    """
    keys = _combined_keys(bins, share, design)
    return _regroup(bins, keys, int(design.BIN), min_shots)


def combined_sources(
    bins: list[Bin],
    share: float,
    design: Any = weight,
    min_shots: int = weight.MIN_SHOTS // 10,
) -> dict[int, dict[int, int]]:
    """
    Give where the shots of each combined bin of `combined` come from.

    The same arguments and selection as `combined`. A bin of `bins` is drawn at
    one rate, so these are a combined bin's shots by the rate drawn.

    Returns:
        `{combined bin's lowest weight: {bin's lowest weight: shots}}`, every
        bin that feeds it, each with at least one shot, in the order of `bins`.

    Raises:
        ValueError: If a bin has no atoms lost (loss-free shots).

    """
    keys = _combined_keys(bins, share, design)
    return {
        k: {bins[i].lo: int(rows.sum()) for i, rows in parts}
        for k, _, parts in _groups(bins, keys, int(design.BIN), min_shots)
    }


def pooled_sources(
    sources: list[dict[int, dict[int, int]]],
) -> dict[int, dict[int, int]]:
    """
    Pool memories' `combined_sources` as `pooled` pools their bins: the combined
    bins every memory has, their shots from each bin added.
    """
    out: dict[int, dict[int, int]] = {}
    if not sources:
        return out
    for k in sorted(set.intersection(*(set(s) for s in sources))):
        add: dict[int, int] = {}
        for s in sources:
            for lo, n in s[k].items():
                add[lo] = add.get(lo, 0) + n
        out[k] = dict(sorted(add.items()))
    return out


def _combined_keys(
    bins: list[Bin], share: float, design: Any
) -> list[npt.NDArray[np.int64]]:
    """Give each shot's combined bin, per bin (`combined`)."""
    lost = [b.atoms for b in bins if b.atoms is not None]
    if len(lost) != len(bins):
        raise ValueError("the combined weight needs every bin's atoms lost")
    width = int(design.BIN)
    return [
        (np.floor((shot_weights(b, design) + share * atoms) / width) * width).astype(
            np.int64
        )
        for b, atoms in zip(bins, lost, strict=True)
    ]


def _groups(
    bins: list[Bin], keys: list[npt.NDArray[np.int64]], width: int, min_shots: int
) -> list[tuple[int, int, list[tuple[int, Bits]]]]:
    """
    Give the groups of `_regroup`, by key: per group with at least `min_shots`
    shots, its key, the leading shots it reads of every bin that feeds it
    (`take`), and per feeding bin its index and which of those shots are the
    group's.
    """
    if not bins:
        return []
    rounds = [b.shots // width for b in bins]
    first = min(rounds) * width
    feeds: dict[int, list[int]] = {}
    for i, key in enumerate(keys):
        for k in np.unique(key[:first]).tolist():
            feeds.setdefault(int(k), []).append(i)
    out = []
    for k in sorted(feeds):
        take = min(rounds[i] for i in feeds[k]) * width
        parts = [(i, keys[i][:take] == k) for i in feeds[k]]
        if sum(int(rows.sum()) for _, rows in parts) >= min_shots:
            out.append((k, take, parts))
    return out


def _regroup(
    bins: list[Bin],
    keys: list[npt.NDArray[np.int64]],
    width: int,
    min_shots: int,
    lo_of: Any = None,
) -> list[Bin]:
    """
    Regroup bins' shots by a key per shot, a group taking the same rounds from
    every bin that feeds it.

    A group takes shots from the bins with a shot of its key among their first R
    rounds (R the fewest rounds any bin holds), and from each of them its first
    M rounds (M the fewest those bins hold).

    Args:
        bins: the bins, one memory's.
        keys: per bin, int `[shots]` each shot's group.
        width: shots a round.
        min_shots: a group with fewer shots is left out.
        lo_of: the new bin's `lo` from its key (default the key).

    Returns:
        The groups as bins, by key; a group's `p` is the mean rate of its shots.

    """
    out = []
    for k, take, picks in _groups(bins, keys, width, min_shots):
        parts = [(bins[i], rows) for i, rows in picks]
        shots = sum(int(rows.sum()) for _, rows in parts)

        def cat(
            name: str, parts: list[tuple[Bin, Any]] = parts, take: int = take
        ) -> npt.NDArray[Any]:
            col: npt.NDArray[Any] = np.concatenate(
                [getattr(b, name)[:take][rows] for b, rows in parts]
            )
            return col

        rate = sum(b.p * int(rows.sum()) for b, rows in parts) / shots
        out.append(
            Bin(
                k if lo_of is None else lo_of(k), float(rate), None,
                cat("ml_wrong"), cat("ml_sure"),
                cat("bp_wrong"), cat("stage"), bins[0].num_stages, cat("atoms"),
            )
        )  # fmt: skip
    return out


def _logistic(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Fit logit P(y) = x @ beta by Newton's method: beta and its covariance."""
    beta: npt.NDArray[np.float64] = np.zeros(x.shape[1])
    hessian: npt.NDArray[np.float64] = np.eye(x.shape[1])
    for _ in range(100):
        mu = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -30.0, 30.0)))
        hessian = (x * (mu * (1.0 - mu))[:, None]).T @ x
        step = np.linalg.solve(hessian, x.T @ (y - mu))
        beta += step
        if float(np.abs(step).max()) < 1e-10:
            break
    return beta, np.linalg.inv(hessian).astype(np.float64)


def atom_cost(
    memory: str, bins: list[Bin], design: Any = weight, min_failures: int = 30
) -> list[dict[str, Any]]:
    """
    Fit what one lost atom costs each decoder, in Pauli mechanisms.

    A logistic fit of a decoder's failures on the shot's weight and its atoms
    lost, with a constant per bin (one rate per bin), so only the spread inside
    bins enters. The cost is the ratio of the two slopes.

    Args:
        memory: the rows' memory.
        bins: its bins with atom loss (`table` or `pooled`).
        design: the design the bins belong to.
        min_failures: a bin enters a decoder's fit from this many failures
            and non-failures of that decoder.

    Returns:
        One row per decoder (`ml`, `bp`: the cascade alone, `bp_ml`,
        `ml_bp_ml`) with enough bins: `memory`, `decoder`, `bins` (their
        lowest weights), `shots`, `failures`, `odds_per_mechanism` and
        `odds_per_atom` (the factor one more of each multiplies the odds of
        failure by), `atom_cost` (their log ratio: mechanisms per atom) and
        its standard error `atom_cost_se`.

    """
    rows = []
    for key in ("ml", "bp", "bp_ml", "ml_bp_ml"):
        used, xs, ys = [], [], []
        for b in bins:
            if b.atoms is None:
                continue
            k = b.num_stages
            fail = {
                "ml": b.ml_wrong, "bp": b.alone(k), "bp_ml": b.then_ml(k),
                "ml_bp_ml": b.ml_first(k),
            }[key]  # fmt: skip
            n = int(fail.sum())
            if min(n, b.shots - n) < min_failures:
                continue
            used.append((b, fail, b.atoms))
        for i, (b, fail, atoms) in enumerate(used):
            own = np.zeros((b.shots, len(used)))
            own[:, i] = 1.0
            xs.append(np.column_stack([own, shot_weights(b, design), atoms]))
            ys.append(fail.astype(np.float64))
        if not used:
            continue
        beta, cov = _logistic(np.concatenate(xs), np.concatenate(ys))
        per_w, per_atom = float(beta[-2]), float(beta[-1])
        grad = np.zeros(beta.size)
        grad[-2], grad[-1] = -per_atom / per_w**2, 1.0 / per_w
        rows.append(
            {
                "memory": memory,
                "decoder": key,
                "bins": [b.lo for b, _, _ in used],
                "shots": sum(b.shots for b, _, _ in used),
                "failures": int(sum(f.sum() for _, f, _ in used)),
                "odds_per_mechanism": float(np.exp(per_w)),
                "odds_per_atom": float(np.exp(per_atom)),
                "atom_cost": per_atom / per_w,
                "atom_cost_se": float(np.sqrt(grad @ cov @ grad)),
            }
        )
    return rows


def _rate(
    key: str, failures: int, shots: int, stop: str | None = None
) -> dict[str, Any]:
    """A decoder's failures as flat cells: `<key>_n`, `_rate`, `_lo`, `_hi`."""
    low, high = weight.interval(failures, shots, stop)
    return {
        f"{key}_n": failures,
        f"{key}_rate": failures / shots,
        f"{key}_lo": low,
        f"{key}_hi": high,
    }


def bin_rows(memory: str, bins: list[Bin]) -> list[dict[str, Any]]:
    """
    Give one row per bin: the ML alone against the whole cascade.

    Args:
        memory: the rows' memory ("Z", "X" or "X+Z").
        bins: its bins.

    Returns:
        Rows of: `memory`, `bin` (its lowest weight), `p`, `shots`, `stop`;
        for `ml`, `bp` (the cascade alone), `bp_ml` (the cascade, then the
        ML) and `ml_bp_ml` (the ML where it is sure, then the cascade, then
        the ML) the failures `<key>_n`, their share of the shots `<key>_rate`
        and its 95% interval `<key>_lo`, `<key>_hi`; the cascade's
        `wrong_accepts` and `unaccepted`; the shots the ML is sure of
        (`ml_sure`) and those of them it gets wrong (`ml_sure_wrong`); and,
        between the ML and the cascade alone, the shots only one fails on
        (`only_ml`, `only_bp`) with the exact two-sided `p_paired`.

    """
    from scipy.stats import binomtest

    rows = []
    for b in bins:
        k = b.num_stages
        ml, bp = b.ml_wrong, b.alone(k)
        only_ml, only_bp = int((ml & ~bp).sum()), int((bp & ~ml).sum())
        paired = (
            1.0
            if only_ml + only_bp == 0
            else float(binomtest(only_ml, only_ml + only_bp, 0.5).pvalue)
        )
        rows.append(
            {
                "memory": memory,
                "bin": b.lo,
                "p": b.p,
                "shots": b.shots,
                "stop": b.stop,
                **_rate("ml", int(ml.sum()), b.shots, b.stop),
                **_rate("bp", int(bp.sum()), b.shots),
                **_rate("bp_ml", int(b.then_ml(k).sum()), b.shots),
                **_rate("ml_bp_ml", int(b.ml_first(k).sum()), b.shots),
                "wrong_accepts": int((b.accepted(k) & b.bp_wrong).sum()),
                "unaccepted": int((~b.accepted(k)).sum()),
                "ml_sure": int(b.ml_sure.sum()),
                "ml_sure_wrong": int((b.ml_sure & b.ml_wrong).sum()),
                "only_ml": only_ml,
                "only_bp": only_bp,
                "p_paired": paired,
            }
        )
    return rows


def stage_rows(memory: str, bins: list[Bin], names: list[str]) -> list[dict[str, Any]]:
    """
    Give one row per bin and cut: the cascade cut after each stage.

    Args:
        memory: the rows' memory.
        bins: its bins.
        names: the stages' names, in cascade order.

    Returns:
        Rows of: `memory`, `bin`, `shots`, `k` (the stages kept, 0 to all of
        them), `stage` (stage k's name; "" at k = 0); for `alone`, `then_ml`
        and `ml_first` (the first k stages alone, with the ML behind them,
        and with the ML also ahead of them where it is sure) the failures
        `<key>_n`, `<key>_rate` and the interval `<key>_lo`, `<key>_hi`;
        stage k's own `accepts` and `wrong_accepts`; and the same two counts
        among the shots the ML is not sure of (`accepts_after_ml`,
        `wrong_accepts_after_ml`), what the stage accepts behind the ML.

    """
    rows = []
    for b in bins:
        for k in range(b.num_stages + 1):
            # stage k's own accepts (none at k = 0, where -1 marks the unaccepted)
            own = (b.stage == k - 1) & (k > 0)
            after = own & ~b.ml_sure
            rows.append(
                {
                    "memory": memory,
                    "bin": b.lo,
                    "shots": b.shots,
                    "k": k,
                    "stage": names[k - 1] if k else "",
                    **_rate("alone", int(b.alone(k).sum()), b.shots),
                    **_rate("then_ml", int(b.then_ml(k).sum()), b.shots),
                    **_rate("ml_first", int(b.ml_first(k).sum()), b.shots),
                    "accepts": int(own.sum()),
                    "wrong_accepts": int((own & b.bp_wrong).sum()),
                    "accepts_after_ml": int(after.sum()),
                    "wrong_accepts_after_ml": int((after & b.bp_wrong).sum()),
                }
            )
    return rows


def atom_rows(memory: str, bins: list[Bin]) -> list[dict[str, Any]]:
    """
    Give two rows per bin with atom loss: its shots split by the atoms lost.

    A bin is drawn at one rate, where a shot's weight and its lost atoms are
    independent, so the two halves differ in the atoms lost and not in weight.

    Args:
        memory: the rows' memory.
        bins: its bins; a bin of loss-free shots gives no rows.

    Returns:
        Rows of: `memory`, `bin`, `half` ("fewer": the shots at or below the
        bin's median of atoms lost, "more": those above), `median`, `shots`,
        `atoms` (the half's mean atoms lost), for `ml`, `bp_ml` and
        `ml_bp_ml` the failures `<key>_n`, `<key>_rate` and the interval
        `<key>_lo`, `<key>_hi`, and the cascade's `wrong_accepts` and
        `unaccepted`.

    """
    rows = []
    for b in bins:
        if b.atoms is None:
            continue
        k = b.num_stages
        median = float(np.median(b.atoms))
        for half, take in (("fewer", b.atoms <= median), ("more", b.atoms > median)):
            n = int(take.sum())
            if n == 0:
                continue
            rows.append(
                {
                    "memory": memory,
                    "bin": b.lo,
                    "half": half,
                    "median": median,
                    "shots": n,
                    "atoms": float(b.atoms[take].mean()),
                    **_rate("ml", int((b.ml_wrong & take).sum()), n),
                    **_rate("bp_ml", int((b.then_ml(k) & take).sum()), n),
                    **_rate("ml_bp_ml", int((b.ml_first(k) & take).sum()), n),
                    "wrong_accepts": int((b.accepted(k) & b.bp_wrong & take).sum()),
                    "unaccepted": int((~b.accepted(k) & take).sum()),
                }
            )
    return rows


def rate_rows(
    memory: str,
    bins: list[Bin],
    sources: dict[int, dict[int, int]],
    design: Any = weight,
) -> list[dict[str, Any]]:
    """
    Give one row per combined bin: its shots by the rate they were drawn at.

    Args:
        memory: the rows' memory.
        bins: its combined bins (`combined`, or `pooled` of them).
        sources: where their shots come from (`combined_sources`, or
            `pooled_sources` of them).
        design: the design of the bins the shots were drawn in.

    Returns:
        Rows of: `memory`, `bin` (the combined bin's lowest weight), `shots`,
        and `rates`: per bin it takes shots from, by weight, that bin's lowest
        weight `bin`, its rate `p` and the `shots` it gives.

    Raises:
        ValueError: If a combined bin's shots by rate do not add up to its
            shots.

    """
    rows = []
    for b in bins:
        given = sources.get(b.lo, {})
        if sum(given.values()) != b.shots:
            raise ValueError(
                f"{memory} combined bin {b.lo}: {sum(given.values())} shots by "
                f"rate, not its {b.shots}"
            )
        rates = [
            {"bin": lo, "p": design.rate(lo), "shots": n}
            for lo, n in sorted(given.items())
        ]
        rows.append({"memory": memory, "bin": b.lo, "shots": b.shots, "rates": rates})
    return rows
