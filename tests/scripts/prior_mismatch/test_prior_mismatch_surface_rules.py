"""
The pieces of the lost-readout rules' surface-code comparison
(`scripts.prior_mismatch.surface_rules`) on hand-made matrices: the min-weight
solve with the observable forced, a free gauge column, ties, the readout flips
and the paired ratio.
"""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy.optimize")

from scripts.prior_mismatch import surface_rules as sr

#: Two detectors (bits 0, 1), the observable at bit 2. Mechanism a flips
#: detector 0 and the observable, b flips both detectors, c flips detector 1.
A, B, C = 0b101, 0b011, 0b010
N_DET = 2


def test_mle_forces_each_observable_value():
    w = np.array([1.0, 2.0, 2.5])
    o0, o1 = sr.mle(w, [A, B, C], [], 0b01, N_DET)
    # detector 0 alone: a (observable 1) or b + c (observable 0)
    assert o1 == pytest.approx(1.0)
    assert o0 == pytest.approx(4.5)
    assert sr.failure((o0, o1), obs=1) == 0.0
    assert sr.failure((o0, o1), obs=0) == 1.0


def test_infeasible_value_is_infinite():
    o0, o1 = sr.mle(np.array([1.0]), [B], [], 0b11, N_DET)
    assert o0 == pytest.approx(1.0)
    assert math.isinf(o1)


def test_free_column_that_flips_the_observable_makes_a_tie():
    # a gauge direction that flips only the observable: both values cost the same
    o0, o1 = sr.mle(np.array([1.0, 2.0, 2.5]), [A, B, C], [0b100], 0b01, N_DET)
    assert o0 == pytest.approx(o1)
    assert sr.failure((o0, o1), obs=0) == 0.5


def test_free_column_costs_nothing():
    # with c's pattern free, detector 1 alone costs 0
    o0, _ = sr.mle(np.array([1.0, 2.0]), [A, B], [C], 0b10, N_DET)
    assert o0 == pytest.approx(0.0)


def test_flips_collect_the_detectors_and_observables_of_a_readout():
    det = SimpleNamespace(num_measurements=3, records=((0, 1), (1, 2), (2,)))
    assert sr.flips(det) == [0b001, 0b011, 0b110]


def test_ratio_interval_holds_the_ratio():
    pairs = Counter({(0.0, 0.0): 900, (1.0, 1.0): 80, (0.0, 1.0): 15, (1.0, 0.0): 5})
    ratio, lo, hi = sr.ratio_interval(pairs, draws=20_000)
    assert ratio == pytest.approx(95 / 85)
    assert lo < ratio < hi
    assert lo > 1.0  # 15 against 5 discordant shots


def test_ratio_interval_gives_an_unseen_outcome_its_pseudo_count():
    # one shot only the random outcome fails, none only erase-determined: the
    # posterior must still let erase-determined fail alone, so the interval holds 1
    pairs = Counter({(0.0, 0.0): 4596, (1.0, 1.0): 3, (0.0, 1.0): 1})
    ratio, lo, hi = sr.ratio_interval(pairs, draws=20_000)
    assert ratio == pytest.approx(4 / 3)
    assert lo < 1.0 < hi
    # an outcome seen with count 0 and one not seen give the same interval
    seen = sr.ratio_interval(pairs + Counter(), draws=20_000)
    zero = Counter(pairs)
    zero[(1.0, 0.0)] = 0
    assert sr.ratio_interval(zero, draws=20_000) == seen
