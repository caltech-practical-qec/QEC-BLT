"""
A shot decodes the same whatever batch it is in.

Every leg's seed derives from the shot's own detector values (`engine.shot_key`),
not its position in the call. The wall budget (off by default) is the one
exception, and it counts only the shot's own time, not its wait at stage
barriers. Checked with real BP on a starved stack and on the shipped boundary
fallback's sweep.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

from alg_decoder.cpu.engine import shot_key
from alg_decoder.cpu.stage import ShotCarry

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

#: Starved blocks, so shots escalate through the stack.
TIERS: dict[str, Any] = {
    "phase0_variants": [("std", 1.0, 0.0, 0), ("hot", 1.3, 0.1, 1000)],
    "phase0_iters": 4,
    "phase1_priors": [1.0, 0.7],
    "phase1_runs": 2,
    "phase1_iters": 5,
    "phase2_variants": [(1.0, 0.0), (0.8, 0.3)],
    "phase2_runs": 2,
    "phase2_iters": 5,
    "phase2_quorum": 2,
    "phase2_stop_nconv": 3,
    "phase3_single_variants": [("a", 0.9, 8, 0.3, 0.99), ("b", 1.1, 8, 0.0, 0.9)],
    "phase3_n_seeds": 2,
    "phase3_relay": [("r", 1.0, 0.2, 8, 60, 0.99)],
}


def _problem(
    n_shots: int = 48, n_det: int = 30, n_mech: int = 60
) -> tuple[Any, Any, npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """
    A random 3-regular DEM: `(H, L, priors, det_values)`, H and L CSR, on
    `n_shots` shots of 1 to 6 random mechanisms.
    """
    rng = np.random.default_rng(2026)
    cols = np.zeros((n_det, n_mech), dtype=np.uint8)
    for v in range(n_mech):
        cols[rng.choice(n_det, size=3, replace=False), v] = 1
    L = sp.csr_matrix((rng.random((2, n_mech)) < 0.3).astype(np.uint8))
    errs = np.zeros((n_shots, n_mech), dtype=np.uint8)
    for i in range(n_shots):
        errs[i, rng.choice(n_mech, size=1 + (i % 6), replace=False)] = 1
    return sp.csr_matrix(cols), L, np.full(n_mech, 0.01), (errs @ cols.T % 2)


def _decode(
    dec: CpuEngine,
    det_values: npt.NDArray[np.uint8],
    rows: npt.NDArray[np.int64],
    n_threads: int = 1,
) -> tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.bool_],
    npt.NDArray[np.str_],
    list[npt.NDArray[np.float32] | None],
]:
    """
    `(preds, converged, methods, hints)` of the shots `rows`, in that order;
    `hints[j]` is shot j's IP warm start (`best_llr`), or None.
    """
    r = decode_batch(dec, det_values[rows], n_threads=n_threads)
    methods = np.array([str(m) for m in r.methods])
    hints = [r.best_llr.get(j) for j in range(len(rows))]
    return r.preds, r.converged, methods, hints


def _assert_same_hints(
    a: list[npt.NDArray[np.float32] | None], b: list[npt.NDArray[np.float32] | None]
) -> None:
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        assert (x is None) == (y is None), i
        if x is not None:
            assert y is not None
            assert x.tobytes() == y.tobytes(), i


def test_a_shot_decodes_the_same_in_any_batch() -> None:
    H, L, priors, det_values = _problem()
    det_values = det_values.astype(np.uint8)
    dec = engine(H, priors, TIERS, L=L)
    n = det_values.shape[0]
    whole = _decode(dec, det_values, np.arange(n))
    assert len(set(whole[2])) >= 4, "the stack should reach several blocks"
    assert sum(h is not None for h in whole[3]) >= 2, "no failed shot has a hint"
    # shuffled, threaded, and in halves of a different layout
    perm = np.random.default_rng(1).permutation(n)
    inv = np.argsort(perm)
    shuffled = _decode(dec, det_values, perm, n_threads=4)
    halves = [
        _decode(dec, det_values, part) for part in np.array_split(np.arange(n), 3)
    ]
    for k in range(3):
        np.testing.assert_array_equal(whole[k], shuffled[k][inv])
        np.testing.assert_array_equal(whole[k], np.concatenate([h[k] for h in halves]))
    # the failed shots' IP warm starts too
    _assert_same_hints(whole[3], [shuffled[3][j] for j in inv])
    _assert_same_hints(whole[3], [x for h in halves for x in h[3]])


def test_the_key_is_the_detector_values() -> None:
    a = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1], dtype=np.uint8)
    assert shot_key(a) == shot_key(a.copy().astype(bool))
    assert shot_key(a) != shot_key(np.roll(a, 1))
    assert 0 <= shot_key(a) < 2**32


def test_the_wall_budget_counts_a_shots_own_time_not_its_wait() -> None:
    """
    The budget is the time the CPU strategies spent on the shot
    (`ShotCarry.elapsed`), excluding its wait for the rest of the batch.
    """
    H, L, priors, det_values = _problem()
    det_values = det_values.astype(np.uint8)
    budget = 0.5
    dec = engine(H, priors, TIERS, L=L, bp_wall_budget_s=budget)
    first, rest = dec._stack[0], dec._stack[1:]
    # a shot the first strategy fails, so the budget decides whether it goes on
    whole = decode_batch(dec, det_values, n_threads=1)
    (i,) = np.flatnonzero(np.asarray(whole.methods) != first.method)[:1]
    llr = dec.test_channel_llr.astype(np.float32)

    carry = ShotCarry(key=shot_key(det_values[i]), best_res=dec.num_detectors + 1)
    assert dec.run_block(first, det_values[i], llr, carry) is None
    time.sleep(budget * 1.5)  # the rest of the batch finishes the first stage
    assert not carry.over and carry.elapsed < budget
    for block in rest:
        if dec.run_block(block, det_values[i], llr, carry) is not None:
            break
    assert carry.elapsed < budget


def test_the_fallbacks_sweep_decodes_a_shot_the_same_in_any_batch() -> None:
    """
    The shipped boundary fallback's BP_P0 (ladder at blend 1) on lossy r04
    shots: correction, accept label and IP warm start are the same on 8
    threads, reversed on 1, and in three batches.
    """
    from decode_contexts import r04_dem

    from alg_decoder import config
    from alg_decoder.decoder import Decoder
    from alg_decoder.loss.masking import loss_masks

    cfg = config.cut(config.named("loss_fallback_cpu_ip_2026_11"), ["BP_P0"])
    assert cfg.decoder.blend_alpha == 1.0
    dem = r04_dem()
    by_threads = {
        t: Decoder(config.with_execution(cfg, cpu_threads=t), dem) for t in (1, 8)
    }
    g = by_threads[8].graph
    assert g is not None
    # shots that lose 2% of the measurements, errors at 1.5 times their priors
    n = 48
    rng = np.random.default_rng(11)
    meas_lost = rng.random((n, g.num_measurements)) < 0.02
    llr = np.asarray(loss_masks(g, meas_lost, blend_alpha=1.0)[0], np.float64)
    p = np.where(llr >= 18.0, 0.0, 1.0 / (1.0 + np.exp(np.clip(llr, -50, 50))))
    err = (rng.random(p.shape) < np.minimum(1.5 * p, 0.5)).astype(np.uint8)
    det = (np.asarray((g.H_csr @ err.T).T) % 2).astype(np.uint8)

    def run(threads: int, rows: npt.NDArray[np.int64]) -> list[tuple[Any, ...]]:
        r = by_threads[threads].decode(det[rows], meas_lost[rows]).result
        return [
            (
                r.corrections[i].tobytes(),
                str(r.accept_tier[i]),
                bool(r.failed[i]),
                None if i not in r.hints else r.hints[i][1],
            )
            for i in range(len(rows))
        ]

    whole = run(8, np.arange(n))
    failed = [s for s in whole if s[2]]
    assert len(failed) >= 3 and len(failed) <= n - 10, len(failed)
    assert all(s[3] is not None for s in failed), "a failed shot has no hint"
    reversed_rows = np.arange(n)[::-1]
    assert run(1, reversed_rows)[::-1] == whole
    split = [s for part in np.array_split(np.arange(n), 3) for s in run(8, part)]
    assert split == whole
