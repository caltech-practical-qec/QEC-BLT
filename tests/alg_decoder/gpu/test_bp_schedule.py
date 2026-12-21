"""
T1's iteration schedule (`bp_schedule`), without a card: which iterations a
segment replays, where an early-exit bundle cuts its graphs, what each iteration
launches, and that its check-update ramp is the CPU strategies'.
"""

from __future__ import annotations

import numpy as np

from alg_decoder.gpu.bp_schedule import (
    IterStep,
    SegmentPlan,
    alpha_ramp,
    captured_iters,
    exit_pieces,
    iter_steps,
    segment_plan,
    segment_runs,
)


def _steps(
    n_iters: int,
    *,
    tau: float = 4.0,
    latch: int = 1,
    ladder_every: int = 1,
    algorithm: str = "hybrid",
) -> list[IterStep]:
    return iter_steps(
        alpha_ramp(n_iters, 0.95, tau),
        algorithm=algorithm,
        hybrid_sp_iters=5,
        ladder_every=ladder_every,
        latch_every=latch,
    )


def _plan(steps: list[IterStep], S: int) -> SegmentPlan:
    """
    `segment_plan(steps, S)`, which these settings expect to exist.
    """
    plan = segment_plan(steps, S)
    assert plan is not None
    return plan


def _replays_exactly(steps: list[IterStep], plan: SegmentPlan) -> bool:
    t0, S, R = plan
    return all(steps[it] == steps[t0 + (it - t0) % S] for it in range(t0, t0 + R * S))


def test_the_plan_replays_only_identical_iterations() -> None:
    steps = _steps(2000)
    t0, S, R = _plan(steps, 50)
    assert S == 50 and R >= 30 and t0 + R * S < 2000
    assert _replays_exactly(steps, (t0, S, R))
    # the alpha ramp is still moving just before t0 (t0 is not needlessly late)
    assert steps[t0 - 1].alpha != steps[t0].alpha
    # a slower ramp starts the replay later
    assert _plan(_steps(2000, tau=8.0), 50)[0] > t0


def test_the_plan_respects_the_latch_and_ladder_cadence() -> None:
    # a segment that is not a multiple of the latch cadence never repeats
    assert segment_plan(_steps(2000, latch=3), 50) is None
    s = _steps(2000, latch=3)
    assert _replays_exactly(s, _plan(s, 51))
    # nor of the ladder's, when the ladder runs (ladder_every 0: it does not)
    assert segment_plan(_steps(2000, ladder_every=4), 50) is None
    s = _steps(2000, ladder_every=4)
    assert _replays_exactly(s, _plan(s, 52))
    assert segment_plan(_steps(2000, ladder_every=0), 50) is not None


def test_no_plan_when_off_or_too_short() -> None:
    assert segment_plan(_steps(2000), 0) is None
    assert segment_plan(_steps(150), 50) is None  # fewer than two replays
    assert segment_plan(_steps(10), 2) is None  # the ramp never saturates in 10


def test_the_steps_pick_the_kernels_the_sweep_and_the_latch() -> None:
    steps = _steps(12, latch=4, ladder_every=3)
    assert [s.sum_product for s in steps] == [True] * 5 + [False] * 7
    assert [it for it, s in enumerate(steps) if s.sweep] == [0, 3, 6, 9]
    # the last iteration's check is the graph's own, never a latch
    assert [it for it, s in enumerate(steps) if s.latch] == [3, 7]
    assert all(s.sum_product for s in _steps(6, algorithm="sum_product"))
    assert not any(s.sum_product for s in _steps(6, algorithm="min_sum"))
    assert not any(s.latch for s in _steps(6, latch=0))


def test_a_replayed_bundle_captures_the_segment_once() -> None:
    plan = _plan(_steps(2000), 50)
    t0, S, R = plan
    assert captured_iters(2000, plan) == 2000 - (R - 1) * S
    assert captured_iters(2000, None) == 2000
    runs = segment_runs(2000, plan)
    assert [r for _, r in runs] == [1, R, 1]
    assert sum(len(its) * r for its, r in runs) == 2000
    assert segment_runs(30, None) == [(range(30), 1)]


def test_the_exit_pieces_cut_at_the_cadence_and_keep_the_segment_whole() -> None:
    pieces = exit_pieces(25, None, 10)
    assert pieces == [(range(0, 10), 1), (range(10, 20), 1), (range(20, 25), 1)]
    # a cadence that divides n_iters leaves no empty tail piece
    assert exit_pieces(20, None, 10) == [(range(0, 10), 1), (range(10, 20), 1)]
    plan = _plan(_steps(2000), 50)
    t0, S, R = plan
    pieces = exit_pieces(2000, plan, 10)
    assert (range(t0, t0 + S), R) in pieces
    assert pieces[0][0].start == 0
    covered = [it for its, r in pieces for _ in range(r) for it in its]
    assert len(covered) == 2000
    # every once-run piece but the last ends at a multiple of the cadence
    for its, r in pieces[:-1]:
        assert r > 1 or its.stop % 10 == 0 or its.stop == t0


def test_the_ramp_is_the_cpu_strategies_ramp() -> None:
    """
    The GPU ramp `alpha_max * (1 - exp(-(t + 1) / tau))` equals the CPU one.

    Both `alpha_ramp` (and through it a non-constant relay scale) and
    `cpu.kernels.checkserial_bp.alpha_schedule` implement it.
    """
    from alg_decoder.cpu.kernels.checkserial_bp import alpha_schedule
    from alg_decoder.gpu.relay import _alpha_schedule

    for n, alpha_max, tau in ((1, 0.99, 5.0), (100, 0.99, 5.0), (60, 0.8, 1.5)):
        cpu = alpha_schedule(n, alpha_max, tau)
        assert cpu.dtype == alpha_ramp(n, alpha_max, tau).dtype == np.float32
        np.testing.assert_array_equal(alpha_ramp(n, alpha_max, tau), cpu)
        np.testing.assert_array_equal(_alpha_schedule(n, alpha_max, tau, False), cpu)


def test_a_constant_relay_scale_is_alpha_at_every_iteration() -> None:
    """
    A relay with `alpha_const` (every relay stage: the stage builder refuses
    the ramp) scales every iteration's check update by `alpha` itself.
    """
    from alg_decoder.gpu.relay import _alpha_schedule

    for n, alpha in ((1, 1.0), (100, 1.0), (60, 0.8)):
        scale = _alpha_schedule(n, alpha, 5.0, True)
        assert scale.dtype == np.float32 and scale.shape == (n,)
        np.testing.assert_array_equal(scale, np.full(n, np.float32(alpha)))
