"""
Scoring a run of the oracle arms: every arm on the same shots.

A run is one point's prepared blocks, decoded under several arms by one
cascade (`<point>/<cascade>/arm_<arm>/block_*.npz`) and, once, by the ML
fallback (`<point>/ml/block_*.npz`: it reads no priors). A shot the cascade
accepted with the wrong logical flip is a WRONG ACCEPT; a shot no stage
accepted is UNACCEPTED. Two scorings of a shot's failure:

  bp        a wrong accept, or unaccepted: the cascade alone.
  fallback  a wrong accept, or unaccepted and answered wrongly by the ML
            fallback: the whole decoder.

`table` gives per arm the counts, each scoring's rate with its 95% interval,
and the arm paired against a reference arm. A run scores the blocks a
`Selection` takes and refuses blocks of two seedings (`points.SEEDINGS`)
unless told to mix them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import points, stats
from scripts.prior_mismatch.decode import NONE

Mask = npt.NDArray[np.bool_]
SCORINGS = ("bp", "fallback")


def block_number(path: Path) -> int:
    """The number of a block's file (`block_00012.npz`: 12)."""
    return int(Path(path).stem.split("_")[1])


def ranges_text(numbers: Iterable[int]) -> str:
    """Block numbers as inclusive ranges: `0-399`, `0-15,400-415`."""
    out: list[str] = []
    run: list[int] = []
    for n in sorted(numbers):
        if run and n != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else f"{run[0]}")
            run = []
        run.append(n)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else f"{run[0]}")
    return ",".join(out)


@dataclasses.dataclass(frozen=True)
class Selection:
    """
    Which of a point's prepared blocks a run scores.

    Attributes:
        ranges: the block numbers scored, inclusive `(first, last)` ranges
            (`last` None: no end); None: every number.
        seeding: only the blocks of this seeding; None: any.
        mix_seeding: let the blocks scored mix two seedings.

    """

    ranges: tuple[tuple[int, int | None], ...] | None = None
    seeding: str | None = None
    mix_seeding: bool = False

    @classmethod
    def of(
        cls,
        spec: Sequence[str] | None,
        seeding: str | None = None,
        mix_seeding: bool = False,
    ) -> Selection:
        """
        Build a selection from ranges written as `0-399`, `400-` or `12`.

        Raises:
            ValueError: If a range is not of that form, or the seeding is
                not one of `points.SEEDINGS`.

        """
        if seeding is not None and seeding not in points.SEEDINGS:
            raise ValueError(f"seeding {seeding!r}: one of {points.SEEDINGS}")
        if not spec:
            return cls(None, seeding, mix_seeding)
        ranges: list[tuple[int, int | None]] = []
        for text in spec:
            first, dash, last = text.partition("-")
            if not first.isdigit() or (last and not last.isdigit()):
                raise ValueError(f"block range {text!r}: 0-399, 400- or 12")
            ranges.append(
                (int(first), (int(last) if last else None) if dash else int(first))
            )
        return cls(tuple(ranges), seeding, mix_seeding)

    def takes(self, number: int) -> bool:
        """Whether the selection's ranges hold block `number`."""
        return self.ranges is None or any(
            lo <= number and (hi is None or number <= hi) for lo, hi in self.ranges
        )

    def record(self) -> dict[str, Any]:
        """The selection, for a table's record of its run."""
        return {
            "blocks": "all"
            if self.ranges is None
            else [f"{lo}-{'' if hi is None else hi}" for lo, hi in self.ranges],
            "seeding": self.seeding or "any",
            "mix_seeding": self.mix_seeding,
        }


def chosen_blocks(
    point_dir: Path, select: Selection | None = None
) -> list[tuple[Path, str]]:
    """
    Give the point's prepared blocks a selection takes, with their seedings.

    Args:
        point_dir: the point's directory (its `block_*.npz`).
        select: the selection (None: every block).

    Returns:
        `(path, seeding)` per block, in block order.

    """
    select = select or Selection()
    out = []
    for p in sorted(Path(point_dir).glob("block_*.npz")):
        if not select.takes(block_number(p)):
            continue
        seeding = points.seeding_of(np.load(p))
        if select.seeding in (None, seeding):
            out.append((p, seeding))
    return out


@dataclasses.dataclass(frozen=True)
class Run:
    """
    One point's shots under every decoded arm.

    Attributes:
        shots: the number of shots (those of the blocks every arm decoded).
        block_numbers: the numbers of those blocks.
        seedings: their seedings (`points.SEEDINGS`), each once.
        wrong: per arm, bool `[shots]` its wrong accepts.
        unaccepted: per arm, bool `[shots]` the shots no stage accepted.
        ml_wrong: bool `[shots]` where the ML fallback's answer is wrong, or
            None when it has not decoded every block.
        ml_blocks: the blocks of the run the ML fallback has decoded.
        ml_partial: whether it decoded only the shots some arms left
            unaccepted (then `ml_wrong` holds for those shots only, and the ML
            decoder alone is not scored).

    """

    shots: int
    block_numbers: tuple[int, ...]
    seedings: tuple[str, ...]
    wrong: dict[str, Mask]
    unaccepted: dict[str, Mask]
    ml_wrong: Mask | None
    ml_blocks: int
    ml_partial: bool = False

    @property
    def blocks(self) -> int:
        """The number of blocks."""
        return len(self.block_numbers)

    @classmethod
    def load(
        cls,
        point_dir: Path,
        cascade: str,
        accepted: Collection[str] | None = None,
        select: Selection | None = None,
        arms: Collection[str] | None = None,
    ) -> Run:
        """
        Load a run.

        Args:
            point_dir: the point's directory (its `block_*.npz`).
            cascade: the cascade's name (the arms' directory).
            accepted: the accept labels that count (`decode.accept_labels` of
                a cut), any other accept read as unaccepted (None: every
                accept counts).
            select: the blocks scored (None: every block).
            arms: the arms scored, the only ones that decide which blocks
                count (None: all the cascade's folder holds).

        Returns:
            The run, over the selected blocks every arm scored has decoded.

        Raises:
            ValueError: If they mix two seedings the selection does not allow.

        """
        select = select or Selection()
        arms_dir = Path(point_dir) / cascade
        found = sorted(p.name[4:] for p in arms_dir.glob("arm_*") if p.is_dir())
        names = found if arms is None else [a for a in found if a in set(arms)]
        chosen = [
            (p, s)
            for p, s in chosen_blocks(Path(point_dir), select)
            if all((arms_dir / f"arm_{a}" / p.name).exists() for a in names)
        ]
        if not chosen:
            return cls(0, (), (), {}, {}, None, 0)
        seedings = tuple(sorted({s for _, s in chosen}))
        if len(seedings) > 1 and not select.mix_seeding:
            count = {s: sum(t == s for _, t in chosen) for s in seedings}
            raise ValueError(
                f"{Path(point_dir).name}: the blocks scored mix two seedings "
                f"(blocks of each: {count}). Score one (a seeding, or a range "
                "of blocks) or let them mix (`mix_seeding`, --mix-seeding)"
            )
        done = [p.name for p, _ in chosen]
        obs = np.concatenate([np.load(Path(point_dir) / b)["obs"] for b in done])
        wrong, unaccepted = {}, {}
        for a in names:
            recs = [np.load(arms_dir / f"arm_{a}" / b) for b in done]
            tier = np.concatenate([r["tier"] for r in recs])
            none = tier == NONE
            if accepted is not None:
                none |= ~np.isin(tier, list(accepted))
            pred = np.concatenate([r["pred"] for r in recs])
            wrong[a] = (pred != obs).any(axis=1) & ~none
            unaccepted[a] = none
        ml = Path(point_dir) / "ml"
        ml_wrong = None
        ml_blocks = sum((ml / b).exists() for b in done)
        partial = False
        if ml_blocks == len(done):
            files = [np.load(ml / b) for b in done]
            pred = np.concatenate([f["pred"] for f in files])
            ml_wrong = (pred != obs).any(axis=1)
            # `--ml-unaccepted` answers only the shots some arms left
            # unaccepted; every shot an arm here needs must have one
            decoded = np.concatenate(
                [
                    f["decoded"] if "decoded" in f else np.ones(len(f["pred"]), bool)
                    for f in files
                ]
            )
            partial = not decoded.all()
            for a in names:
                missing = int((unaccepted[a] & ~decoded).sum())
                if missing:
                    raise ValueError(
                        f"{Path(point_dir).name}: arm {a} leaves {missing} shots "
                        "unaccepted that the ML fallback did not decode (its files "
                        "hold the unaccepted shots of other arms or another cut only)"
                    )
        numbers = tuple(block_number(Path(b)) for b in done)
        return cls(
            len(obs), numbers, seedings, wrong, unaccepted, ml_wrong, ml_blocks, partial
        )

    @property
    def arms(self) -> list[str]:
        """The decoded arms."""
        return sorted(self.wrong)

    def failures(self, arm: str, scoring: str) -> Mask:
        """
        Give an arm's failed shots under a scoring.

        Args:
            arm: the arm.
            scoring: "bp" or "fallback" (the module's note).

        Returns:
            bool `[shots]`.

        Raises:
            ValueError: If the scoring is "fallback" and the ML fallback has
                not decoded the run.

        """
        if scoring == "bp":
            return self.wrong[arm] | self.unaccepted[arm]
        if self.ml_wrong is None:
            raise ValueError("the ML fallback has not decoded every block")
        return self.wrong[arm] | (self.unaccepted[arm] & self.ml_wrong)

    def scorings(self) -> tuple[str, ...]:
        """The scorings the run can be scored under."""
        return SCORINGS if self.ml_wrong is not None else SCORINGS[:1]


def table(run: Run, reference: str | None) -> dict[str, Any]:
    """
    Score every arm of a run and pair it against the reference arm.

    Args:
        run: the run.
        reference: the reference arm, or None for no pairing.

    Returns:
        `shots`, `blocks`, `block_numbers` (the blocks scored, as ranges),
        `seedings`, `ml_failures` (None without the fallback) and per arm:
        `wrong_accepts`, `unaccepted`, and per scoring its `failures`, their
        `rate_95` (Wilson) and, against the reference, `only_arm`, `only_ref`
        and `p_two_sided`.

    """
    out: dict[str, Any] = {
        "shots": run.shots,
        "blocks": run.blocks,
        "block_numbers": ranges_text(run.block_numbers),
        "seedings": list(run.seedings),
        "reference": reference,
        "ml_failures": None
        if run.ml_wrong is None or run.ml_partial
        else int(run.ml_wrong.sum()),
        "arms": {},
    }
    for a in run.arms:
        row: dict[str, Any] = {
            "wrong_accepts": int(run.wrong[a].sum()),
            "unaccepted": int(run.unaccepted[a].sum()),
        }
        for scoring in run.scorings():
            fail = run.failures(a, scoring)
            cell: dict[str, Any] = {
                "failures": int(fail.sum()),
                "rate_95": stats.wilson(int(fail.sum()), run.shots),
            }
            if reference in run.wrong and a != reference:
                only_a, only_ref = stats.discordant(
                    fail, run.failures(reference, scoring)
                )
                cell.update(
                    only_arm=only_a,
                    only_ref=only_ref,
                    p_two_sided=stats.mcnemar(only_a, only_ref),
                )
            row[scoring] = cell
        out["arms"][a] = row
    return out


def ratio(
    fail: Mask, ref: Mask, confidence: float = 0.95, draws: int = 40_000
) -> tuple[float, float, float] | None:
    """
    Give an arm's failures over the reference's on the same shots.

    A paired shot has four outcomes (both fail, only the arm, only the
    reference, neither); their probabilities get the Jeffreys posterior
    (a Dirichlet at the counts plus one half), and the interval is the
    central one of the ratio's posterior. Two arms that fail on the same
    shots get a narrow interval about 1.

    Args:
        fail: bool `[shots]` the arm's failures.
        ref: bool `[shots]` the reference's.
        confidence: the interval's level.
        draws: posterior draws (a fixed seed: same counts, same interval).

    Returns:
        `(ratio, low, high)`, or None when the reference has no failure.

    """
    fail, ref = np.asarray(fail, bool), np.asarray(ref, bool)
    both, only_arm = int((fail & ref).sum()), int((fail & ~ref).sum())
    only_ref = int((~fail & ref).sum())
    return ratio_of_counts(both, only_arm, only_ref, len(fail), confidence, draws)


def ratio_of_counts(
    both: int,
    only_arm: int,
    only_ref: int,
    shots: int,
    confidence: float = 0.95,
    draws: int = 40_000,
) -> tuple[float, float, float] | None:
    """
    Give `ratio` from the counts of the paired outcomes.

    Counts add over points, so the ratio over several points is this of
    their summed counts.

    Args:
        both: the shots both arms fail on.
        only_arm: the shots only the arm fails on.
        only_ref: the shots only the reference fails on.
        shots: the shots.
        confidence: the interval's level.
        draws: posterior draws (a fixed seed).

    Returns:
        `(ratio, low, high)`, or None when the reference has no failure.

    """
    if both + only_ref == 0:
        return None
    counts = np.array([both, only_arm, only_ref, shots - both - only_arm - only_ref])
    p = np.random.default_rng(0).dirichlet(counts + 0.5, size=draws)
    r = (p[:, 0] + p[:, 1]) / (p[:, 0] + p[:, 2])
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(r, [tail, 1.0 - tail])
    return (both + only_arm) / (both + only_ref), float(low), float(high)


def ratio_of_mean_rates(
    memories: Sequence[tuple[int, int, int, int]],
    confidence: float = 0.95,
    draws: int = 40_000,
) -> tuple[float, float, float] | None:
    """
    Give `ratio` of two failure rates that are each a mean over memories.

    Each rate is the mean of the memories' rates, so a memory weighs the same
    whatever its number of shots. Each memory's paired outcomes get
    `ratio_of_counts`'s posterior independently, and the interval is the
    central one of the ratio of the two means.

    Args:
        memories: per memory `(both, only_arm, only_ref, shots)`, the counts
            of `ratio_of_counts`.
        confidence: the interval's level.
        draws: posterior draws (a fixed seed).

    Returns:
        `(ratio, low, high)`, or None when the reference fails in no memory.

    """
    if all(both + only_ref == 0 for both, _, only_ref, _ in memories):
        return None
    rng = np.random.default_rng(0)
    arm = ref = 0.0
    arm_draws, ref_draws = np.zeros(draws), np.zeros(draws)
    for both, only_arm, only_ref, shots in memories:
        neither = shots - both - only_arm - only_ref
        counts = np.array([both, only_arm, only_ref, neither])
        p = rng.dirichlet(counts + 0.5, size=draws)
        arm_draws += p[:, 0] + p[:, 1]
        ref_draws += p[:, 0] + p[:, 2]
        arm += (both + only_arm) / shots
        ref += (both + only_ref) / shots
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(arm_draws / ref_draws, [tail, 1.0 - tail])
    return arm / ref, float(low), float(high)


def mean_of_ratios(
    memories: Sequence[tuple[int, int, int, int]],
    confidence: float = 0.95,
    draws: int = 40_000,
) -> tuple[float, float, float] | None:
    """
    Give the mean over memories of `ratio_of_counts`'s ratio.

    For counts summed over several points, where a memory's summed failures
    over its shots is not the rate of one circuit. Each memory's paired
    outcomes get `ratio_of_counts`'s posterior independently, and the interval
    is the central one of the mean of the memories' ratios.

    Args:
        memories: per memory `(both, only_arm, only_ref, shots)`, the counts
            of `ratio_of_counts`.
        confidence: the interval's level.
        draws: posterior draws (a fixed seed).

    Returns:
        `(ratio, low, high)`, or None when in some memory the reference never fails.

    """
    if any(both + only_ref == 0 for both, _, only_ref, _ in memories):
        return None
    rng = np.random.default_rng(0)
    mean = 0.0
    mean_draws = np.zeros(draws)
    for both, only_arm, only_ref, shots in memories:
        neither = shots - both - only_arm - only_ref
        counts = np.array([both, only_arm, only_ref, neither])
        p = rng.dirichlet(counts + 0.5, size=draws)
        mean_draws += (p[:, 0] + p[:, 1]) / (p[:, 0] + p[:, 2]) / len(memories)
        mean += (both + only_arm) / (both + only_ref) / len(memories)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(mean_draws, [tail, 1.0 - tail])
    return mean, float(low), float(high)


def lines(tab: dict[str, Any]) -> list[str]:
    """Format `table`'s result, one line per arm."""
    ref = tab["reference"]
    ml = tab["ml_failures"]
    out = [
        f"{tab['shots']} shots ({tab['blocks']} blocks: {tab['block_numbers']}, "
        f"seeded {'+'.join(tab['seedings'])}), reference {ref}"
        + ("" if ml is None else f"; the ML fallback alone fails {ml}")
    ]
    for a, row in tab["arms"].items():
        text = (
            f"  {a:11s} wrong accepts {row['wrong_accepts']:5d}  "
            f"unaccepted {row['unaccepted']:5d}"
        )
        for scoring in SCORINGS:
            cell = row.get(scoring)
            if cell is None:
                continue
            text += f"  | {scoring}: fails {cell['failures']:5d}"
            if "only_arm" in cell:
                text += (
                    f" (only here {cell['only_arm']}, only {ref} {cell['only_ref']},"
                    f" p {cell['p_two_sided']:.2g})"
                )
        out.append(text)
    return out
