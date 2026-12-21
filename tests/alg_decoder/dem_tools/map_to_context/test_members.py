"""
`map_to_context.members`: members, dummy edges, commons and all-round errors,
by hand and on a circuit (each round's members and empty share sum to one).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from synthetic import wire_context

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


ALL, COM, U1, U2, V = range(5)


def test_a_set_hangs_off_a_dummy() -> None:
    pi = np.array([1e-3, 2e-3, 3e-3, 4e-3])
    _, c = wire_context([[ALL, COM], [ALL, COM], [ALL, U1, V], [ALL, U2]], prior=pi)
    p = pi.astype(np.float32).astype(np.float64)
    assert c.member_mech_ptr.tolist() == [0, 2, 3]  # {U1, V}: a dummy; U2
    d = p[2] + p[3]
    np.testing.assert_allclose(c.member_p, [p[2] / d, p[3] / d * 0.5])
    np.testing.assert_allclose(c.member_mech_p, [0.5, 0.5, 1.0])
    np.testing.assert_allclose(c.round_p_empty[1], 1 - c.member_p.sum())
    assert not c.memory_structured


def test_common_and_all_round_probabilities() -> None:
    pi = np.array([1e-3, 3e-3, 2e-3])
    per: list[list[Any]] = [
        [(ALL, 0.5), (COM, 0.2)],
        [(ALL, 0.5), (COM, 0.6)],
        [(ALL, 0.5), U1],
    ]
    _, c = wire_context(per, prior=pi)
    s = pi.astype(np.float32).astype(np.float64)
    s = s / s.sum()
    np.testing.assert_allclose(c.common_p, [(0.2 * s[0] + 0.6 * s[1]) / s[:2].sum()])
    np.testing.assert_allclose(c.all_p, [0.5])


def test_on_a_circuit(steane_map: DemMap) -> None:
    c = steane_map.context()
    mr = np.repeat(np.arange(len(c.round_lo)), np.diff(c.member_ptr))
    tot = np.bincount(mr, c.member_p, minlength=len(c.round_lo)) + c.round_p_empty
    np.testing.assert_allclose(tot, 1.0, rtol=1e-6)
    assert (c.member_mech_p == 1).all() and c.memory_structured
    np.testing.assert_allclose(c.common_p, 0.5)
    np.testing.assert_allclose(c.all_p, 0.5)


def test_a_first_round_member_counts_the_pre_cell_in_its_round() -> None:
    """
    A first-round member is its cell over the round's mass, pre cell included,
    times its firing probability.
    """
    pi = np.array([1e-3, 2e-3, 3e-3, 4e-3])
    _, c = wire_context([[ALL, COM], [ALL, COM, (U1, 0.3)], [ALL, U2], [ALL]], prior=pi)
    p = pi.astype(np.float32).astype(np.float64)
    assert c.loc_slot.tolist() == [-1, 0, 0, 1] and c.member_ptr.tolist() == [0, 1, 2]
    first = p[1] / (p[0] + p[1]) * 0.3
    np.testing.assert_allclose(c.member_p[0], first, rtol=1e-6)
    np.testing.assert_allclose(c.round_p_empty[0], 1.0 - first, rtol=1e-6)
    # the second round has no pre cell: its member (U2 at position 2) is its
    # cell over the round, position 3's member-less cell included
    np.testing.assert_allclose(c.member_p[1], p[2] / (p[2] + p[3]) * 0.5, rtol=1e-6)


def test_every_member_on_a_circuit_is_its_definition(steane_map: DemMap) -> None:
    """
    Every member's probability matches `dem_tables.member_probabilities`.
    """
    from dem_tables import member_probabilities

    c = steane_map.context()
    np.testing.assert_allclose(c.member_p, member_probabilities(c), rtol=1e-6)
    first = c.member_ptr[c.round_ptr[:-1]] < c.member_ptr[c.round_ptr[:-1] + 1]
    chains = np.diff(c.round_ptr) >= 2
    assert (first & chains & (c.wire_pre_prior > 0)).any(), (
        "no first round with a pre cell"
    )
