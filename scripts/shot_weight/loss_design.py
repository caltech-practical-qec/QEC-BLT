"""
The design of the study with atom loss, on the weight w(d | losses).

`weight`'s design on the memory with atom loss (`loss_model`): bins of `BIN`
weights from `W_LOW` to `W_HIGH - 1`, each drawn at the rate whose mean weight
is its center, decoded in rounds of one shot per weight. A bin's rate sets
every Pauli and loss rate, so a heavier bin also loses more atoms. The module
has `weight`'s names for what `store` and `report` read of a design, so either
module can be passed to them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.shot_weight import loss_model, loss_weight, weight

BASES = weight.BASES
BIN = weight.BIN
#: Weights `W_LOW..W_HIGH - 1` in bins of `BIN`.
W_LOW, W_HIGH = 15, 65
#: Shots per sampler call (it sets which shots a seed gives), and the sampler
#: calls allowed per bin.
CHUNK_SHOTS = 10_000
MAX_DRAWS = 400
#: A bin's sampler is seeded `SEED + lo`.
SEED = 20261127
#: Mean greedy w(d | losses) of 1e5 shots of the Z memory at each p: `rate`'s fit.
MEAN_WEIGHT = {1e-3: 17.59, 2e-3: 34.52, 3e-3: 50.67, 4e-3: 66.10, 5e-3: 80.77}
#: The run data with atom loss, relative to the repository root.
ROOT = Path("runs/shot_weight_loss")
#: The rounds a bin counts per memory (one shot per weight a round). The light
#: bins hold more so that their rare failures show. A combined bin takes the
#: same rounds from every bin that feeds it (`report.combined`), so bins 15, 40
#: and 45 hold as many as bins 20 to 35.
TARGET_ROUNDS = {lo: 100_000 for lo in (15, 20, 25, 30, 35, 40, 45)}
DEFAULT_ROUNDS = 20_000

stop_rounds = weight.stop_rounds
interval = weight.interval
round_ranges = weight.round_ranges

Ints = npt.NDArray[np.int64]


def bins() -> list[int]:
    """Give the bins' lowest weights."""
    return list(range(W_LOW, W_HIGH, BIN))


#: The linear fit of p against the mean weight (`np.polyfit` of MEAN_WEIGHT,
#: degree 1), written out: the fit's last bit depends on the BLAS, and the rate
#: sets the circuit, so every machine must use the same values.
SLOPE, INTERCEPT = 6.326543708309561e-05, -0.00015884327355896458


def rate(lo: int) -> float:
    """Give the physical error rate of the bin starting at weight `lo`."""
    return float(SLOPE * (lo + (BIN - 1) / 2) + INTERCEPT)


def tag(basis: str, lo: int) -> str:
    """Name the bin starting at weight `lo` of memory `basis`: its rate's point."""
    return loss_model.tag(basis, rate(lo))


def experiment(basis: str, lo: int) -> Any:
    """Give the memory the bin starting at weight `lo` is drawn and decoded on."""
    return loss_model.experiment(basis, rate(lo))


def loss_rate(lo: int) -> float:
    """Give the loss rate of the bin at weight `lo`: its rate (the target noise)."""
    return rate(lo)


def seed(basis: str, lo: int) -> int:
    """Give a bin's sampler seed: `SEED + lo`, the same for both memories."""
    del basis
    return SEED + lo


def target_rounds(lo: int) -> int:
    """Give the rounds the bin starting at weight `lo` counts, a memory."""
    return TARGET_ROUNDS.get(lo, DEFAULT_ROUNDS)


@dataclasses.dataclass
class LossRounds:
    """
    A bin's first rounds, round-major and weight-minor.

    Attributes:
        shots: the shots with their labels.
        weight: int `[rounds * BIN]` each shot's greedy w(d | losses).
        absorbed: int `[rounds * BIN]` its drawn Pauli mechanisms inside its
            gauge.
        in_class: bool `[rounds * BIN]` the search's pattern has the true
            error's observables up to the gauge.
        draws: sampler calls made.
        dropped: shots drawn (of all `draws`) whose losses turn an observable
            into a coin, left out (`draw_rounds(drop_free=True)`; else none).

    """

    shots: loss_model.LossBatch
    weight: Ints
    absorbed: Ints
    in_class: npt.NDArray[np.bool_]
    draws: int
    dropped: int = 0


def draw_rounds(
    model: loss_model.LossDem,
    move_set: loss_weight.QuotientMoveSet,
    lo: int,
    seed: int,
    rounds: int,
    drop_free: bool = False,
) -> LossRounds:
    """
    Draw the first `rounds` rounds of the bin starting at weight `lo`: the
    r-th round holds the r-th drawn shot of each of the bin's weights.

    Args:
        model: the bin's model (`loss_model.LossDem` at its rate).
        move_set: its weight search's tables.
        lo: the bin's lowest weight.
        seed: the sampler's seed (`SEED + lo` for the study's shots).
        rounds: rounds to return.
        drop_free: leave out, and count in `dropped`, a shot whose losses turn
            an observable into a coin (it has no weight) in place of raising.

    Raises:
        RuntimeError: If `MAX_DRAWS` sampler calls do not fill the rounds, or
            (unless `drop_free`) a shot's losses turn an observable into a coin.

    """
    sampler = loss_model.LossSampler(model, seed)
    weights = list(range(lo, lo + BIN))
    kept: dict[int, list[tuple[loss_model.LossBatch, Any, Any]]] = {
        w: [] for w in weights
    }
    have = dict.fromkeys(weights, 0)
    draws = dropped = 0
    while min(have.values()) < rounds:
        if draws == MAX_DRAWS:
            raise RuntimeError(
                f"bin {lo}: {min(have.values())} of {rounds} rounds after {draws} draws"
            )
        batch = sampler.sample(CHUNK_SHOTS)
        draws += 1
        found = loss_weight.greedy_weight(move_set, batch.pauli, batch.gauge)
        free = found.free > 0
        if free.any() and not drop_free:
            raise RuntimeError(f"bin {lo}: {int(free.sum())} shots lose an observable")
        dropped += int(free.sum())
        for w in weights:
            keep = (found.weight == w) & ~free
            kept[w].append(
                (batch.take(keep), found.absorbed[keep], found.in_class[keep])
            )
            have[w] += int(keep.sum())
    order = weight.round_order(rounds, BIN)
    rows = np.arange(rounds)
    shots = loss_model.LossBatch.stack(
        [
            loss_model.LossBatch.stack([b for b, _, _ in kept[w]]).take(rows)
            for w in weights
        ]
    ).take(order)
    absorbed = np.concatenate(
        [np.concatenate([a for _, a, _ in kept[w]])[:rounds] for w in weights]
    )[order]
    in_class = np.concatenate(
        [np.concatenate([c for _, _, c in kept[w]])[:rounds] for w in weights]
    )[order]
    return LossRounds(
        shots=shots,
        weight=np.tile(np.asarray(weights, dtype=np.int64), rounds),
        absorbed=absorbed.astype(np.int64),
        in_class=in_class.astype(bool),
        draws=draws,
        dropped=dropped,
    )
