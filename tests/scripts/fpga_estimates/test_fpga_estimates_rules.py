"""
The counting rules of `scripts/fpga_estimates`, on cases small enough to
count by hand from `cpu/kernels/ladder_rules.h` and `patch.h`.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.fpga_estimates import area, engines, read_times
from scripts.fpga_estimates.sweep_units import (
    leave_one_out,
    location_units,
    on_grid,
    one_rung_exclusion,
    rung_exclusion,
)


@pytest.mark.parametrize(
    ("n", "shared", "direct"), [(1, 0, 0), (2, 0, 0), (3, 3, 3), (4, 6, 8), (5, 9, 15)]
)
def test_leave_one_out_counts_the_sums_of_the_other_terms(
    n: int, shared: int, direct: int
) -> None:
    """
    Each of n outputs is the log-sum of n - 1 terms: n - 2 units each, or
    one chain from each end (n - 2 each) and one unit an inner output.
    """
    assert leave_one_out(n, shared=True) == shared
    assert leave_one_out(n, shared=False) == direct


def test_an_exclusion_under_a_rung() -> None:
    """
    `excl_messages` with a rung variable, n members: the sum of all terms
    (n - 1), the leave-one-out sums, one unit a member; two tables (the empty
    share to the rung, the rung's message with the empty share).
    """
    assert rung_exclusion(0, shared=True) == (0, 0)
    assert rung_exclusion(1, shared=True) == (0, 2)
    assert rung_exclusion(2, shared=True) == (3, 2)
    assert rung_exclusion(3, shared=True) == (7, 2)
    assert rung_exclusion(5, shared=True) == (15, 2)
    assert rung_exclusion(5, shared=False) == (24, 2)


def test_an_exclusion_of_a_one_rung_ladder() -> None:
    """
    Without a rung variable: the leave-one-out sums, then one step a member
    with the empty share, a table when that share is a constant.
    """
    assert one_rung_exclusion(1, patched=False, shared=True) == (0, 0)
    assert one_rung_exclusion(5, patched=False, shared=True) == (9, 5)
    assert one_rung_exclusion(5, patched=True, shared=True) == (14, 0)
    assert one_rung_exclusion(5, patched=True, shared=False) == (20, 0)


def test_the_location_model_of_a_one_rung_ladder() -> None:
    """
    Four locations, the first two on member 0, the last without a member,
    patch ends at locations 1 and 2. In: member 0 sums two locations (1), the
    empty weight sums four (3). Out: three locations have a member (3
    tables); the ends' "before" sums need one chain to location 1 (1 unit)
    and their "after" sums one from location 3 back to 2 (1 unit).
    """
    member = np.array([0, 0, 1, -1])
    assert location_units(member, [1, 2], shared=True) == (1 + 3 + 1 + 1, 3)
    # direct: end 1 has one location before (0) and two after (1 unit); end 2
    # has two before (1 unit) and one after (0)
    assert location_units(member, [1, 2], shared=False) == (1 + 3 + 1 + 1, 3)
    assert location_units(np.array([], dtype=np.int64), [], shared=True) == (0, 0)


def test_constants_meet_on_the_sweeps_grid() -> None:
    """
    Log-probabilities are words of step 0.5: two constants within a
    quarter of a log unit are one table.
    """
    assert on_grid(0.01) == on_grid(0.0105)
    assert on_grid(0.01) != on_grid(0.02)
    assert on_grid(0.0) == (-31,)


def test_more_than_is_the_tail_of_independent_events() -> None:
    """Three events at 1/2: more than one of them is 4 of 8 outcomes."""
    half = np.full(3, 0.5)
    assert engines.more_than(half, 1) == pytest.approx(0.5)
    assert engines.more_than(half, 3) == 0.0
    assert engines.short(np.full(48, 0.5), 24) == 0.0


def test_the_iteration_of_the_paper() -> None:
    """24 sub-layers of 6 cycles and a sweep of 27 positions and one more."""
    assert read_times.iteration_cycles(24, 27) == 172
    assert read_times.iteration_cycles(24, 27, 8) == 220


def test_a_selector_among_24_is_seven_luts_a_bit() -> None:
    """G / 4 + 1."""
    assert area.selector_luts(24) == 7
    assert area.selector_luts(9) == 3.25
