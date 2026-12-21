"""
Cost accounting (`alg_decoder.flops`): the work actually done, by resolving tier.

Iterations are billed as run, not as configured, and the escalated shots' cost
is reported apart from the mean over all shots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

from alg_decoder.flops import (
    FLOPS_PER_NNZ_ITER,
    FLOPS_PER_RUNG_SWEEP,
    CostRecord,
    CostTotals,
)

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.cpu.strategies import P0Sweep


def test_flops_are_linear_in_the_things_they_should_be() -> None:
    c = CostRecord(legs=3, iters=100, sweeps=10, nnz_iters=100 * 1000)
    assert c.flops() == pytest.approx(100 * 1000 * FLOPS_PER_NNZ_ITER)
    # The ladder term adds on top and scales with live rungs.
    with_lad = CostRecord(
        legs=3, iters=100, sweeps=10, nnz_iters=100 * 1000, rung_sweeps=10 * 50
    )
    assert with_lad.flops() - c.flops() == pytest.approx(10 * 50 * FLOPS_PER_RUNG_SWEEP)
    # legs alone cost nothing: iterations are the unit of work
    assert CostRecord(legs=99, iters=0).flops() == 0.0


def test_summary_separates_the_tail_from_the_mean() -> None:
    t = CostTotals()
    # 99 cheap shots, 1 expensive one
    for _ in range(99):
        t.record("bp_p0", CostRecord(legs=1, iters=10, nnz_iters=10 * 100))
    t.record("relay_bp", CostRecord(legs=40, iters=8000, nnz_iters=8000 * 100))
    s = t.summary(nnz=100)

    assert s["escalation_rate"] == pytest.approx(0.01)
    assert s["cascaded_shots"]["shots"] == 100
    assert s["escalated_shots"]["shots"] == 1
    # the mean hides the tail by about 9x here
    assert s["escalated_shots"]["iters_per_shot"] == 8000
    assert s["cascaded_shots"]["iters_per_shot"] == pytest.approx(
        (99 * 10 + 8000) / 100
    )
    assert (
        s["escalated_shots"]["flops_per_shot"]
        > 8 * s["cascaded_shots"]["flops_per_shot"]
    )


def test_empty_escalation_does_not_divide_by_zero() -> None:
    t = CostTotals()
    t.record("bp_p0", CostRecord(legs=1, iters=5))
    s = t.summary(nnz=10)
    assert s["escalated_shots"] == {"shots": 0}
    assert s["escalation_rate"] == 0.0


def _tiny_decoder(**tiers: Any) -> CpuEngine:
    """A small real cascade: repetition-code-like H, so BP converges fast."""
    n = 24
    rows: list[int]
    cols: list[int]
    rows, cols = [], []
    for i in range(n - 1):
        rows += [i, i]
        cols += [i, i + 1]
    H = sp.csr_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(n - 1, n))
    dec: CpuEngine = engine(H, np.full(n, 1e-2), tiers or None)
    return dec


def test_a_real_decode_bills_fewer_iterations_than_it_requested() -> None:
    """
    On a real kernel call, tier 0 bills the few iterations easy detector values
    take, not its configured budget (the kernel's `out_iters`).
    """
    dec = _tiny_decoder()
    err = np.zeros(dec.num_mech, dtype=np.uint8)
    err[3] = 1
    det_values = np.asarray((dec._H_csr @ err.astype(np.int32)) % 2, dtype=np.uint8)

    s = decode_batch(dec, det_values.reshape(1, -1), n_threads=1).cost.summary(
        nnz=dec.nnz
    )
    billed = s["cascaded_shots"]["iters_per_shot"]
    assert billed > 0, "nothing was billed: the tally is not being collected"
    p0 = cast("P0Sweep", dec._stack[0])
    budget = p0.iters * max(1, len(p0.variants))
    assert billed < budget, (
        f"billed {billed} iterations against a configured budget of {budget}: "
        f"the kernel's actual iteration count is being ignored"
    )


def test_all_zero_detector_values_cost_nothing() -> None:
    """The all-zero detector values short circuit returns before any BP leg."""
    dec = _tiny_decoder()
    r = decode_batch(dec, np.zeros((4, dec.num_detectors), dtype=np.uint8), n_threads=1)
    s = r.cost.summary(nnz=dec.nnz)
    assert s["cascaded_shots"]["shots"] == 4
    assert s["cascaded_shots"]["iters_per_shot"] == 0
    assert s["cascaded_shots"]["flops_per_shot"] == 0.0


def test_each_call_reports_its_own_work() -> None:
    """
    Each call through one decoder returns that call's work, so a driver summing
    the returns counts every batch once.
    """
    dec = _tiny_decoder()
    err = np.zeros(dec.num_mech, dtype=np.uint8)
    err[5] = 1
    det_values = np.asarray(
        (dec._H_csr @ err.astype(np.int32)) % 2, dtype=np.uint8
    ).reshape(1, -1)
    assert decode_batch(dec, det_values, n_threads=1).cost.shots == 1
    assert decode_batch(dec, det_values, n_threads=1).cost.shots == 1


def test_threaded_decode_bills_every_shot_exactly_once() -> None:
    """Per-shot tallies are thread-local; a shared counter would race here."""
    dec = _tiny_decoder()
    rng = np.random.default_rng(0)
    errs = np.zeros((32, dec.num_mech), dtype=np.uint8)
    for i in range(32):
        errs[i, rng.integers(0, dec.num_mech)] = 1
    det_values = np.ascontiguousarray(
        (errs.astype(np.int32) @ dec._H_csr.toarray().T.astype(np.int32)) % 2,
        dtype=np.uint8,
    )
    assert decode_batch(dec, det_values, n_threads=8).cost.shots == 32


def test_rung_sweeps_price_each_leg_at_its_own_live_rungs() -> None:
    """
    Two shots sweep ladders of 10 and 1000 live rungs: the rung term is
    their sum, not every sweep at the largest shot's count (a lifetime max).
    """
    from alg_decoder.flops import FLOPS_PER_RUNG_SWEEP, CostRecord

    c = CostRecord(sweeps=2, rung_sweeps=1 * 10 + 1 * 1000)
    assert c.flops() == 1010 * FLOPS_PER_RUNG_SWEEP
    # a sweep over no live rung is free: 0 rung_sweeps is a count, not "unrecorded"
    assert CostRecord(sweeps=2, rung_sweeps=0).flops() == 0.0
    assert CostRecord(iters=50, nnz_iters=0).flops() == 0.0
