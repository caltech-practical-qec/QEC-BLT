"""DeviceOsdCs: the OSD-CS in torch returns the flips of a sequential column scan."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_decoder.models.common.window.imprint_osd_device import (  # noqa: E402
    DeviceOsdCs,
)
from ml_decoder.models.common.window.metacheck import (  # noqa: E402
    imprint_metacheck_basis,
)


def _reduce(vector: int, basis: dict[int, tuple[int, int]]) -> tuple[int, int]:
    """Reduce a packed column over the pivots: its residue and the pivots used."""
    used = 0
    for bit in sorted(basis, reverse=True):
        if vector >> bit & 1:
            vector ^= basis[bit][0]
            used ^= basis[bit][1]
    return vector, used


def _scan_one_row(
    columns: list[int], syndrome: int, p: list[float], osd_order: int
) -> list[int]:
    """
    OSD-CS as a sequential column scan, one row at a time: the reference.

    Columns are scanned in decreasing `p`, earlier index first among equals; a
    column independent of the earlier ones is a pivot, and the first `osd_order`
    others are free. Candidates: the pivots alone, each free column, each pair of
    free columns, each completed by the pivots that reach the syndrome. The cost
    adds the pivots in scan order, then the free columns; the first minimum wins.
    """
    cost = [math.log((1.0 - q) / q) for q in p]
    basis: dict[int, tuple[int, int]] = {}
    pivots: list[int] = []
    free: list[int] = []
    for j in sorted(range(len(columns)), key=lambda j: -p[j]):
        residue, used = _reduce(columns[j], basis)
        if residue:
            basis[residue.bit_length() - 1] = (residue, used ^ (1 << len(pivots)))
            pivots.append(j)
        elif len(free) < osd_order:
            free.append(j)
    candidates = [(), *((a,) for a in free), *itertools.combinations(free, 2)]
    best: list[int] = []
    best_cost = math.inf
    for flipped in candidates:
        target = syndrome
        for j in flipped:
            target ^= columns[j]
        residue, used = _reduce(target, basis)
        assert residue == 0
        chosen = [j for i, j in enumerate(pivots) if used >> i & 1]
        total = 0.0
        for j in (*chosen, *flipped):
            total += cost[j]
        if total < best_cost:
            best, best_cost = [*chosen, *flipped], total
    return best


def _flip_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """The OSD's prior: sigmoid(-|logit|) in float64, clipped to [1e-9, 0.5 - 1e-9]."""
    return torch.sigmoid(-logits.double().abs()).clamp(1e-9, 0.5 - 1e-9)


def _scan_flips(check: np.ndarray, syndrome, logits, osd_order: int) -> np.ndarray:
    weights = 1 << np.arange(check.shape[0])
    columns = (check.astype(np.int64) * weights[:, None]).sum(axis=0).tolist()
    targets = (syndrome.numpy().astype(np.int64) * weights).sum(axis=1).tolist()
    flips = np.zeros(logits.shape, dtype=np.bool_)
    for row, p in enumerate(_flip_probabilities(logits).tolist()):
        flips[row, _scan_one_row(columns, targets[row], p, osd_order)] = True
    return flips


def _check(seed: int, rows: int, columns: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    check = imprint_metacheck_basis(rng.random((rows, columns)) < 0.3)
    check[:, rng.random(columns) < 0.1] = False
    return imprint_metacheck_basis(check)


def _random_logits(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return rng.normal(0.0, 4.0, shape).astype(np.float32)


def _tied_logits(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    # What a bfloat16 head gives: few distinct values, so equal costs everywhere,
    # some beyond the probability clip on either side, and dead slots.
    logits = np.round(rng.normal(0.0, 6.0, shape) * 2.0) / 2.0
    logits[rng.random(shape) < 0.1] = 0.0
    logits[rng.random(shape) < 0.1] = 30.0
    logits[rng.random(shape) < 0.1] = -1.0e4
    return logits.astype(np.float32)


@pytest.mark.parametrize("make_logits", [_random_logits, _tied_logits])
@pytest.mark.parametrize("osd_order", [0, 1, 3, 10])
@pytest.mark.parametrize(("rows", "columns"), [(1, 5), (5, 12), (12, 48), (16, 96)])
def test_the_flips_are_the_scans(rows, columns, osd_order, make_logits):
    check = _check(rows, rows, columns)
    rng = np.random.default_rng([rows, columns, osd_order])
    logits = torch.from_numpy(make_logits(rng, (64, columns)))
    syndrome = torch.from_numpy(rng.random((64, check.shape[0])) < 0.5)

    flips = DeviceOsdCs(check, osd_order)(syndrome, logits).numpy()

    assert flips.dtype == np.bool_
    assert np.array_equal(flips, _scan_flips(check, syndrome, logits, osd_order))


def test_the_flips_reach_the_syndrome_and_are_none_for_a_zero_syndrome():
    check = _check(0, 6, 30)
    rng = np.random.default_rng(1)
    logits = torch.from_numpy(_tied_logits(rng, (64, 30)))
    syndrome = torch.from_numpy(rng.random((64, check.shape[0])) < 0.5)
    syndrome[::2] = False

    flips = DeviceOsdCs(check, 4)(syndrome, logits).numpy()

    reached = (flips.astype(np.int64) @ check.T.astype(np.int64)) % 2 == 1
    assert np.array_equal(reached, syndrome.numpy())
    assert not flips[::2].any() and flips[1::2].any()


def test_dependent_rows_are_refused():
    check = _check(0, 4, 12)

    with pytest.raises(ValueError, match="independent"):
        DeviceOsdCs(np.concatenate([check, check[:1] ^ check[1:2]]), 3)


def test_more_rows_than_the_packing_holds_are_refused():
    with pytest.raises(ValueError, match="16"):
        DeviceOsdCs(np.eye(17, dtype=bool), 3)


def test_a_negative_osd_order_is_refused():
    with pytest.raises(ValueError, match="osd_order"):
        DeviceOsdCs(_check(0, 4, 12), -1)
