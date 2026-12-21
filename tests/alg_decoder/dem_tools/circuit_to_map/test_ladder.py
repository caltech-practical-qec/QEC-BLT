"""
`circuit_to_map.ladder`: the procedural ladder, on hand-made wires (every
general case) and on circuits (a check of weight 6, an ancilla with > 16
locations).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from small_loss_circuits import css_memory

from alg_decoder.dem_tools import build_map
from alg_decoder.dem_tools.circuit_to_map.ladder import _Wire, _wire, ladder
from alg_decoder.dem_tools.cross_check import cross_check_stim, predicted

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


ALL, COM, U1, U2, G, V, X = range(7)


def _run(per_pos: list[list[int]], anti_commons: bool = False) -> _Wire:
    edges = [(k, c) for k, cs in enumerate(per_pos) for c in cs]
    return _wire(0, len(per_pos), edges, anti_commons)


def _six(w: _Wire) -> tuple[object, ...]:
    """The fields the tests below unpack: all but `antis`."""
    return tuple(w)[:6]


def test_assignment_fusion_and_slots() -> None:
    # pos:  0      1          2          3       4       5
    w = [[ALL, COM], [ALL, COM, U1], [ALL, COM], [ALL, G], [ALL, U2], [ALL, G]]
    rounds, common, members, alls, ok, slot = _six(_run(w))
    assert alls == [ALL] and common == [(1, COM)]  # prefix {0,1,2}: t before 3
    assert rounds == [(0, 3), (3, 6)]  # an empty t (before 1, 2, 4, 5) fuses
    assert members[0] == [([1], (U1,))]
    assert members[1] == [
        ([3, 5], (G,)),
        ([4], (U2,)),
    ]  # gapped in one round: one member
    assert ok
    # the pre cell has no slot; a member's positions share one; a dead run is one
    assert slot == [-1, 0, 1, 0, 1, 0]
    # two dead runs of one round, a member between them, are two dead slots
    assert _run([[ALL], [ALL], [ALL, U1], [ALL]]).slots == [-1, 0, 1, 2]


def test_a_set_and_a_column_on_two_rounds_are_not_memory_structured() -> None:
    base = [[ALL, COM], [ALL, COM, U1], [ALL, COM], [ALL, U2], [ALL]]
    *_, ok, _ = _six(_run(base))
    assert ok
    a_set = [list(p) for p in base]
    a_set[3] += [V]  # two errors firing independently given position 3
    _, _, members, _, ok, _ = _six(_run(a_set))
    assert members[1] == [([3], (U2, V))] and not ok  # a dummy member
    gapped = [list(p) for p in base]
    gapped[1] += [X]
    gapped[3] += [X]  # on rounds 0 and 1
    *_, ok, _ = _six(_run(gapped))
    assert not ok


def test_two_commons_on_one_t_node_are_not_memory_structured() -> None:
    w = [[ALL, COM, X], [ALL, COM, X], [ALL, U1]]
    rounds, common, *_, ok, _ = _six(_run(w))
    assert common == [(1, COM), (1, X)] and not ok


def test_no_common_error_is_one_round() -> None:
    rounds, common, members, *_ = _six(_run([[ALL], [ALL, U1], [ALL, U2]]))
    assert rounds == [(0, 3)] and common == [] and len(members[0]) == 2


def test_a_memberless_round_between_two_commons_is_kept() -> None:
    w = [[ALL, COM, X]] * 2 + [[ALL, X]] * 2 + [[ALL, U1]]
    rounds, common, members, *_ = _six(_run(w))
    assert rounds == [(0, 2), (2, 4), (4, 5)] and members[1] == []


def test_the_description_is_csr_over_wires(steane_map: DemMap) -> None:
    m = steane_map
    assert len(m.ladder.round_ptr) == len(m.ladder.wire_meas) + 1
    assert (
        m.ladder.round_ptr[-1] == len(m.ladder.round_lo) == len(m.ladder.member_ptr) - 1
    )
    redo = ladder(
        m.locations, m.loss_mechanisms
    )  # structure only: same from the map's parts
    assert all(
        np.array_equal(v, getattr(m.ladder, k)) for k, v in redo._asdict().items()
    )


def _chain(n: int) -> list[list[int]]:
    """Z checks Z_i Z_i+1: each tells where along the X check a loss struck."""
    return [[int(k in (i, i + 1)) for k in range(n)] for i in range(n - 1)]


@pytest.mark.parametrize("weight", [6, 20])
def test_high_weight_checks(weight: int) -> None:
    """
    X checks of weight 6 and 20 (ancilla with > 16 locations) build exactly.

    Every location's firing set is its own loss DEM, and every slot's is stim's.
    """
    c = css_memory([[1] * weight], rounds=2, Hz=_chain(weight))
    m = build_map(c, n_workers=1)
    ctx = m.context()
    assert m.ladder.wire_structured.all() and ctx.memory_structured
    for li in range(len(m.locations.loc_meas)):
        a, b = m.loss_mechanisms.loc_mech_start[li], m.loss_mechanisms.loc_mech_end[li]
        assert sorted(predicted(m, li)) == sorted(
            m.loss_mechanisms.mech_of_edge[a:b].tolist()
        )
    assert cross_check_stim(m, ctx, c, slots=range(len(m.locations.target_loc))) == 0
    if weight == 20:  # one exclusion group over > 16 members
        assert np.diff(ctx.member_ptr).max() > 16


#: Positions of a wire with a suffix error A (enabled at 3, 4, 5 of 6) and a
#: common C (prefix {0, 1}): the two-ancilla readout's shape.
SUFFIX = [[ALL, COM], [ALL, COM], [ALL], [ALL, V], [ALL, V], [ALL, V]]


def test_without_anti_commons_a_suffix_error_is_a_member_per_round() -> None:
    """
    The suffix {3, 4, 5} is no prefix: an exact-round error at each position,
    one member, in one round here (no t node cuts it), and `antis` empty.
    """
    w = _run(SUFFIX)
    assert w.antis == [] and w.commons == [(1, COM)]
    assert w.rounds == [(0, 2), (2, 6)]
    assert w.members[1] == [([3, 4, 5], (V,))]


def test_a_suffix_in_one_round_stays_a_member_with_anti_commons() -> None:
    """
    No round cut falls inside the suffix {3, 4, 5}: the option changes nothing.
    """
    assert _run(SUFFIX, anti_commons=True) == _run(SUFFIX)


def test_a_suffix_over_several_rounds_is_one_anti_common() -> None:
    """
    A common (prefix {0, 1, 2}) cuts V's suffix {2, 3, 4} into two rounds.

    Without the option V is a member in each; with it, one anti-common on the t
    node before position 2.
    """
    per_pos = [[ALL, COM], [ALL, COM], [ALL, COM, V], [ALL, V], [ALL, V]]
    off = _run(per_pos)
    holding = [r for r, ms in enumerate(off.members) if any(V in m for _, m in ms)]
    assert holding == [0, 1]
    on = _run(per_pos, anti_commons=True)
    assert on.antis == [(1, V)] and on.rounds == [(0, 2), (2, 3), (3, 5)]
    assert all(V not in mechs for ms in on.members for _, mechs in ms)
