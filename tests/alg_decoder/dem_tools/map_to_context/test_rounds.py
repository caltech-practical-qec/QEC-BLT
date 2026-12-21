"""
`map_to_context.rounds`: the rounds' and cells' priors are the location priors
summed, and P(round | wire lost) is a distribution over each wire.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from synthetic import wire_context

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


ALL, COM, U1, U2 = range(4)


def test_hand_numbers() -> None:
    pi = np.array([1e-3, 2e-3, 3e-3, 4e-3])
    _, c = wire_context([[ALL, COM], [ALL, COM, U1], [ALL, U2], [ALL]], prior=pi)
    p = pi.astype(np.float32).astype(np.float64)
    assert c.round_lo.tolist() == [0, 2] and c.loc_slot.tolist() == [-1, 0, 0, 1]
    assert c.wire_pre_prior.tolist() == [p[0]]  # position 0: no r error
    np.testing.assert_array_equal(c.round_prior, [p[1], p[2] + p[3]])
    np.testing.assert_array_equal(c.cell_ptr, [0, 1, 3])
    np.testing.assert_array_equal(c.cell_prior, [p[1], p[2], p[3]])
    np.testing.assert_allclose(
        c.round_P, [(p[0] + p[1]) / p.sum(), p[2:].sum() / p.sum()]
    )


def test_on_a_circuit(steane_map: DemMap) -> None:
    c = steane_map.context()
    w = np.repeat(np.arange(len(c.wire_meas)), np.diff(c.round_ptr))
    np.testing.assert_allclose(np.bincount(w, c.round_P), 1.0, rtol=1e-12)
    cr = np.repeat(np.arange(len(c.round_lo)), np.diff(c.cell_ptr))
    np.testing.assert_allclose(
        np.bincount(cr, c.cell_prior, minlength=len(c.round_lo)), c.round_prior
    )
    mass = np.bincount(w, c.round_prior) + c.wire_pre_prior
    on = np.isin(c.loc_meas, c.wire_meas)
    tot = np.bincount(np.searchsorted(c.wire_meas, c.loc_meas[on]), c.loc_prior[on])
    np.testing.assert_allclose(mass, tot, rtol=1e-6)


def test_a_ladder_that_cannot_be_lost_has_zero_round_priors_not_nan() -> None:
    """
    With a wire's p_I at zero, its ladder's round priors are 0, not 0 / 0.
    """
    from small_loss_circuits import steane_memory

    from alg_decoder.dem_tools import build_map

    m = build_map(steane_memory(rounds=3), n_workers=1)  # memory-structured
    rounds_of_wire = np.diff(m.ladder.round_ptr)
    w = int(np.flatnonzero(rounds_of_wire >= 2)[0])  # a ladder
    locs = np.flatnonzero(m.locations.loc_meas == m.ladder.wire_meas[w])
    p_I = m.noise.p_I.copy()
    p_I[np.isin(m.locations.target_loc, locs)] = 0.0
    c = m.context(p_I=p_I)
    lo, hi = m.ladder.round_ptr[w], m.ladder.round_ptr[w + 1]
    assert np.isfinite(c.round_P).all() and (c.round_P[lo:hi] == 0).all()
