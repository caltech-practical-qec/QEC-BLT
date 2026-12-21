"""
The correlated-loss table is exact only against the independent DEM it divides,
whose hazard at a gate is the `I_ERROR` rate alone; both read one
`LocationPriors.hazard`. Pinned on the Steane correlated-loss memory, and every
table entry against the enumerated joint (`dem_tables.exact_pair_factor`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from dem_tables import exact_pair_factor

from alg_decoder.dem_tools.circuit_to_map.circuit import read, read_noise
from alg_decoder.dem_tools.map_to_context.pairs import AFTER, AT, BEFORE, _logF

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def _i_error_hazard(m: DemMap, p_I: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Per location, `1 - prod(1 - p_I)` over its `I_ERROR` slots."""
    h = np.zeros(len(m.locations.loc_meas))
    for t, loc in enumerate(m.locations.target_loc):
        if loc >= 0:
            h[loc] = 1.0 - (1.0 - h[loc]) * (1.0 - p_I[t])
    return h


def test_the_ladder_and_the_pair_table_read_one_hazard(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    m = steane_map
    c = m.context(steane_corr)
    noise = read_noise(read(steane_corr))
    assert len(c.corr_loc) > 0 and (c.corr_p3 > 0).all()

    # the ladder's hazard: the I_ERROR rates alone (II_ERROR in its own vector)
    h = _i_error_hazard(m, noise.p_I)
    np.testing.assert_allclose(c.loc_hazard, h, rtol=1e-12)
    # and its location priors: first-loss probabilities of that hazard
    survive, prior = 1.0, np.zeros_like(h)
    for k in range(len(h)):
        if k == 0 or c.loc_meas[k] != c.loc_meas[k - 1]:
            survive = 1.0
        prior[k] = survive * h[k]
        survive *= 1.0 - h[k]
    np.testing.assert_allclose(c.loc_prior, prior, rtol=1e-6)

    # the table, read back: F[at, before] = log((pa + (1 - pa) p3) / pa)
    p3, F = c.corr_p3, c.corr_logF
    ha, hc = h[c.corr_loc[:, 0]], h[c.corr_loc[:, 1]]
    for got_from, want in (
        (np.exp(F[:, AT, BEFORE]), ha),
        (np.exp(F[:, BEFORE, AT]), hc),
    ):
        np.testing.assert_allclose(p3 / (got_from - 1.0 + p3), want, rtol=1e-9)
    both = ha * hc
    np.testing.assert_allclose(
        F[:, AT, AT], np.log((both + (1 - both) * p3) / both), rtol=1e-12
    )
    np.testing.assert_allclose(F[:, AFTER, AFTER], np.log1p(-p3), rtol=1e-12)
    assert (F[:, BEFORE, BEFORE] == 0).all()

    # a table built on the marginal hazard would read back otherwise
    marginal = 1.0 - (1.0 - ha) * (1.0 - p3)
    assert (np.abs(marginal - ha) > 1e-2 * ha).all()


def test_only_the_linear_model_merges_the_pair_into_its_hazard(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    """
    The linear model's hazards carry the pairs and it has no pair table.
    """
    from alg_decoder.dem_tools.map_to_context.linear import independent_p_I

    m = steane_map
    noise = read_noise(read(steane_corr))
    lin = m.context(steane_corr, model="linear")
    assert len(lin.corr_loc) == 0
    merged = _i_error_hazard(
        m, independent_p_I(m.locations, m.corr_loc, noise.p_I, noise.p_II)
    )
    np.testing.assert_allclose(lin.loc_hazard, merged, rtol=1e-12)
    ends = np.unique(m.corr_loc)
    lad = m.context(steane_corr)
    assert (lad.loc_hazard[ends] < merged[ends]).all()


@pytest.mark.parametrize(
    ("pa", "pc", "p3"),
    [(1e-3, 2e-3, 5e-4), (0.1, 0.2, 0.3), (0.5, 0.05, 0.9), (2e-4, 2e-4, 1e-2)],
)
def test_every_entry_of_the_table_is_the_exact_joint(
    pa: float, pc: float, p3: float
) -> None:
    """
    All nine entries match the enumerated joint; the 'after' row and column are
    log(1 - p3), independent of the atoms' prior loss.
    """
    F = _logF(pa, pc, p3)
    np.testing.assert_allclose(F, exact_pair_factor(pa, pc, p3), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        exact_pair_factor(pa, pc, p3, qa=0.05, qc=0.6), F, rtol=1e-12, atol=1e-15
    )
    after = np.concatenate([F[AFTER, :], F[:, AFTER]])
    np.testing.assert_allclose(after, np.log1p(-p3), rtol=1e-12)


def test_every_pairs_table_on_a_circuit_is_the_exact_joint(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    """
    Each pair's table is the joint at its two ends' hazards, side 0 in rows.
    """
    c = steane_map.context(steane_corr)
    assert len(c.corr_loc) > 0
    for g, (a, b) in enumerate(c.corr_loc):
        want = exact_pair_factor(c.loc_hazard[a], c.loc_hazard[b], c.corr_p3[g])
        np.testing.assert_allclose(
            c.corr_logF[g], want, rtol=1e-9, atol=1e-15, err_msg=f"pair {g}"
        )


def test_each_pair_s_table_reads_its_own_p3_and_its_ends_in_order(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    """
    With distinct rates per `I_ERROR` target and per pair, each table is right.

    The Steane circuit's uniform rates would hide a swap of ends or of p3s.
    """
    import stim

    m = steane_map
    noise = read_noise(read(steane_corr))
    rng = np.random.default_rng(7)
    p_I = noise.p_I * rng.uniform(0.5, 2.0, noise.p_I.size)
    p_II = noise.p_II * rng.uniform(0.5, 2.0, noise.p_II.size)
    c = m.context(p_I=p_I, p_II=p_II)
    h = _i_error_hazard(m, p_I)
    ends = np.asarray(c.corr_loc)
    np.testing.assert_array_equal(ends, np.asarray(m.corr_loc))
    assert (h[ends[:, 0]] != h[ends[:, 1]]).all()
    np.testing.assert_array_equal(c.corr_p3, p_II)
    for g, (a, b) in enumerate(ends):
        want = exact_pair_factor(h[a], h[b], p_II[g])
        np.testing.assert_allclose(
            c.corr_logF[g], want, rtol=1e-9, atol=1e-15, err_msg=f"pair {g}"
        )

    # the circuit's own rates: II_ERROR instruction k at (k + 1) * 1e-4
    rates, want_p3, k = stim.Circuit(), [], 0
    for ins in steane_corr:
        if ins.name == "II_ERROR":
            k += 1
            p3 = k * 1e-4
            want_p3 += [p3] * (len(ins.targets_copy()) // 2)
            ins = stim.CircuitInstruction(ins.name, ins.targets_copy(), [p3])
        rates.append(ins)
    assert len(set(want_p3)) > 1
    np.testing.assert_allclose(m.context(rates).corr_p3, want_p3, rtol=1e-12)
