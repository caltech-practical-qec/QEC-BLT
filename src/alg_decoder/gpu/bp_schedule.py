"""
The BP stage's iteration schedule as pure arithmetic, no GPU: what each
iteration launches, which iterations a bundle may capture once and replay, and
where an early-exit bundle cuts its graphs. `GpuBP` captures what these plan.

An iteration's `IterStep` is everything its launches depend on, so two
iterations with equal steps record identical launches, which makes a segment
replay exact.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

#: A segment plan, `(t0, S, R)`: iterations `[t0, t0 + R * S)` are R replays of
#: the S-iteration segment captured at t0 (`segment_plan`).
SegmentPlan = tuple[int, int, int]


class IterStep(NamedTuple):
    """
    What iteration `it` launches (`GpuBP._emit_one_bp_solve`).

    Attributes:
        alpha: the check update's scale, `alpha_ramp`'s float32 value as a
            float.
        sum_product: True for the sum-product check kernel, False for min-sum.
        sweep: True where the ladder sweeps before the layers (and its loss
            mechanisms re-sync).
        latch: True where the latch checks the detector values after the
            layers (`latch_every`).

    """

    alpha: float
    sum_product: bool
    sweep: bool
    latch: bool


def alpha_ramp(
    n_iters: int, alpha_max: float, alpha_tau: float
) -> npt.NDArray[np.float32]:
    """
    Return the check update's scale per iteration,
    `alpha_max * (1 - exp(-(t + 1) / alpha_tau))` for t in `[0, n_iters)`.

    Args:
        n_iters: number of iterations.
        alpha_max: the scale the ramp approaches.
        alpha_tau: the ramp's time constant, in iterations.

    Returns:
        float32 `[n_iters]`.

    """
    return np.array(
        [alpha_max * (1.0 - np.exp(-(t + 1) / alpha_tau)) for t in range(n_iters)],
        dtype=np.float32,
    )


def iter_steps(
    alpha: npt.NDArray[np.float32],
    *,
    algorithm: str,
    hybrid_sp_iters: int,
    ladder_every: int,
    latch_every: int,
) -> list[IterStep]:
    """
    Plan every iteration's `IterStep`, one per entry of `alpha`.

    Args:
        alpha: float32 `[n_iters]`, the check update's scale per iteration
            (`alpha_ramp`).
        algorithm: "min_sum", "sum_product" or "hybrid" (sum-product for the
            first `hybrid_sp_iters` iterations).
        hybrid_sp_iters: the hybrid's sum-product iterations.
        ladder_every: 0 for no sweep (blend_alpha 0), else the ladder sweeps
            every `ladder_every`-th iteration.
        latch_every: 0 for no latch, else it checks after every
            `latch_every`-th iteration but the last, whose check is the graph's
            own.

    Returns:
        The steps, in iteration order.

    """
    n_iters = len(alpha)
    steps = []
    for it in range(n_iters):
        if algorithm == "hybrid":
            sum_product = it < hybrid_sp_iters
        else:
            sum_product = algorithm == "sum_product"
        steps.append(
            IterStep(
                alpha=float(alpha[it]),
                sum_product=bool(sum_product),
                sweep=bool(ladder_every and it % ladder_every == 0),
                latch=bool(
                    latch_every and (it + 1) % latch_every == 0 and it + 1 < n_iters
                ),
            )
        )
    return steps


def segment_plan(steps: list[IterStep], S: int) -> SegmentPlan | None:
    """
    Plan a segment replay (`graph_segment`).

    Captured kernel nodes cost device memory, so a long run captures one
    S-iteration segment once and replays it R times. A replay is exact where
    every replayed iteration's step equals the one S iterations before it, so
    t0 is past the last iteration that differs from its predecessor S back.
    The last iteration is never replayed.

    Args:
        steps: every iteration's step (`iter_steps`).
        S: segment length; 0 for no replay.

    Returns:
        `(t0, S, R)`; None for one graph (also where R < 2).

    """
    if not S:
        return None
    end = len(steps) - 1
    bad = [it for it in range(S, end) if steps[it] != steps[it - S]]
    t0 = max(0, bad[-1] - S + 1) if bad else 0
    R = (end - t0) // S
    return (t0, S, R) if R >= 2 else None


def captured_iters(n_iters: int, plan: SegmentPlan | None) -> int:
    """
    Count the iterations a bundle's graphs hold: the segment once.

    Args:
        n_iters: number of iterations run.
        plan: the segment plan (`segment_plan`); None for one graph.

    Returns:
        The captured iterations.

    """
    if plan is None:
        return n_iters
    _, S, R = plan
    return n_iters - (R - 1) * S


def segment_runs(n_iters: int, plan: SegmentPlan | None) -> list[tuple[range, int]]:
    """
    List the runs of iterations a bundle launches, in launch order.

    Args:
        n_iters: number of iterations run.
        plan: the segment plan (`segment_plan`); None for one graph.

    Returns:
        `[(iterations, replays)]`: the iterations before the segment, the
        segment (replayed R times) and the tail; with no plan, every iteration
        once.

    """
    if plan is None:
        return [(range(n_iters), 1)]
    t0, S, R = plan
    return [(range(t0), 1), (range(t0, t0 + S), R), (range(t0 + R * S, n_iters), 1)]


def exit_pieces(
    n_iters: int, plan: SegmentPlan | None, cadence: int
) -> list[tuple[range, int]]:
    """
    List the graphs an early-exit bundle (`exit_every`) captures, in launch order.

    A replayed segment stays whole; every other run is cut after each
    iteration `it` with `(it + 1) % cadence == 0`.

    Args:
        n_iters: number of iterations run.
        plan: the segment plan (`segment_plan`); None for one graph.
        cadence: the exit's cadence, `exit_every`.

    Returns:
        `[(iterations, replays)]`. The first piece starts at iteration 0 (it
        may hold none: the capture's start).

    """
    pieces = []
    for its, replays in segment_runs(n_iters, plan):
        if replays > 1:
            pieces.append((its, replays))
            continue
        cut = [it for it in its if (it + 1) % cadence == 0]
        bounds = [its.start, *(it + 1 for it in cut if it + 1 < its.stop)]
        for lo, hi in zip(bounds, [*bounds[1:], its.stop], strict=True):
            pieces.append((range(lo, hi), 1))
    return pieces


__all__ = [
    "IterStep",
    "SegmentPlan",
    "alpha_ramp",
    "captured_iters",
    "exit_pieces",
    "iter_steps",
    "segment_plan",
    "segment_runs",
]
