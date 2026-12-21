"""
`map_to_context.pairs`: one factor per II_ERROR pair, on its atoms' locations
and wires; a ladder end's cell share summed in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def test_correlated(steane_map: DemMap) -> None:
    m, c = steane_map, steane_map.context()
    assert len(c.corr_loc) == len(m.corr_loc) > 0
    np.testing.assert_array_equal(c.corr_loc, m.corr_loc)
    on = c.corr_wire >= 0
    assert (c.wire_meas[c.corr_wire[on]] == c.loc_meas[c.corr_loc[on]]).all()
    assert ((c.corr_frac > 0) & (c.corr_frac <= 1)).all()
    assert np.isfinite(c.corr_logF).all() and np.isfinite(c.corr_logF_cell).all()
    whole = (c.corr_frac == 1).all(axis=1)  # every end its location: F~ = F
    np.testing.assert_allclose(c.corr_logF_cell[whole], c.corr_logF[whole], atol=1e-12)
    assert (c.corr_frac < 1).any()


def test_zero_hazard() -> None:
    """
    p3 = 0 gives the factor 1 whatever the hazards; p3 > 0 on a location of
    zero hazard is refused (the table divides by the hazard).
    """
    import pytest

    from alg_decoder.dem_tools.map_to_context.pairs import _logF

    assert (_logF(0.0, 0.0, 0.0) == 0).all() and (_logF(0.1, 0.0, 0.0) == 0).all()
    with pytest.raises(ValueError, match="zero hazard"):
        _logF(0.0, 0.1, 1e-3)


def test_a_switched_off_location_with_its_pair_switched_off(steane_map: DemMap) -> None:
    m = steane_map
    k = int(m.corr_loc[0, 0])
    p_I = m.noise.p_I.copy()
    p_I[m.locations.target_loc == k] = 0.0
    import pytest

    with pytest.raises(ValueError, match="zero hazard"):
        m.context(p_I=p_I)
    on_k = (m.corr_loc == k).any(axis=1)
    p_II = m.noise.p_II.copy()
    p_II[on_k] = 0.0
    c = m.context(p_I=p_I, p_II=p_II)
    assert np.isfinite(c.corr_logF).all() and np.isfinite(c.corr_logF_cell).all()
    assert (c.corr_logF[on_k] == 0).all() and (c.corr_logF_cell[on_k] == 0).all()


def test_a_ladder_end_takes_its_share_of_its_cell() -> None:
    """
    A chain-wire end's `corr_frac` is its prior over its cell's, by hand.

    F~ puts that share on AT and the rest on AFTER; ends in a one-location cell
    or the pre cell have share 1.
    """
    from synthetic import wire_context

    from alg_decoder.dem_tools.map_to_context.pairs import AFTER, AT

    ALL, COM, G, U = range(4)
    pi = np.array([0.05, 0.1, 0.2, 0.3, 0.15])
    # pos 0 the pre cell, pos 1 round 0's one cell; round 1: G over 2 and 4
    # (one cell of two locations), U at 3
    per = [
        [(ALL, 0.5), (COM, 0.3)],
        [(ALL, 0.5), (COM, 0.4)],
        [(ALL, 0.5), (G, 0.3)],
        [(ALL, 0.5), (U, 0.7)],
        [(ALL, 0.5), (G, 0.4)],
    ]
    _, c = wire_context(per, prior=pi, corr=[(4, 1, 0.02), (2, 0, 0.01)])
    assert c.loc_slot.tolist() == [-1, 0, 0, 1, 0]
    p = pi.astype(np.float32).astype(np.float64)
    cell = p[2] + p[4]
    np.testing.assert_allclose(
        c.corr_frac, [[p[4] / cell, 1.0], [p[2] / cell, 1.0]], rtol=1e-6
    )
    for g in range(2):
        F, f = c.corr_logF[g], p[[4, 2][g]] / cell
        want = F.copy()
        want[AT] = np.log(f * np.exp(F[AT]) + (1 - f) * np.exp(F[AFTER]))
        np.testing.assert_allclose(c.corr_logF_cell[g], want, rtol=1e-6, atol=1e-12)
    assert not np.allclose(c.corr_logF_cell[:, AT], c.corr_logF[:, AT])


def test_every_ladder_end_on_a_circuit_takes_its_cells_share(
    steane_map: DemMap,
) -> None:
    """
    On a chain wire an end's share is its prior over its cell's; elsewhere 1.
    """
    from dem_tables import cell_shares

    c = steane_map.context()
    shares = cell_shares(c)
    np.testing.assert_allclose(c.corr_frac, shares[c.corr_loc], rtol=1e-6)
    assert (shares[c.corr_loc] < 1).any()
