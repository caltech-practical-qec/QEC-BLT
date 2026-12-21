"""
The correlation split with anti-commons (`loss.correlation`): a SUFFIX member
the split would cut into copies is put on an anti-common instead, and only
when the DEM was built with `anti_commons`.

Member n holds only the wire's last two locations; a correlated pair ends on
n's second location, so the split cuts n's cell there.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from ladder_dems import Cell, LocRound, LocWire, location_dem

#: wire 0: m (0), a dead cell (1); round 1: n (2, 3). Wire 1: a one-round
#: wire the pair's other end sits on.
WIRES = [
    LocWire(
        [
            LocRound([Cell([0.10], [("m", 0.5)]), Cell([0.05])]),
            LocRound([Cell([0.10, 0.08], [("n", 0.4)])], commons=[("c", 0.5)]),
        ]
    ),
    LocWire([LocRound([Cell([0.20, 0.10], [("x", 0.5)]), Cell([0.15])])]),
]
#: n's second location (wire 0, location 3) and x's first (wire 1, location 0)
PAIRS = [(0, 3, 1, 0, (0.3, 0.25, 0.4))]


def _graph(anti_commons: bool) -> tuple[Any, Any, list[str]]:
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    names: list[str] = []
    dem = location_dem(WIRES, PAIRS, names=names)
    dem = dataclasses.replace(dem, anti_commons=anti_commons)
    return dem, factor_graph(dem, LossModel(correlation_patches=True)), names


def test_without_anti_commons_the_cut_suffix_member_is_copied() -> None:
    dem, g, names = _graph(False)
    n = dem.num_mech_pauli + names.index("n")
    assert g.num_anti == 0 and g.num_shared_mechs == 1
    assert n in g.copy_of.tolist()


def test_with_anti_commons_it_is_one_anti_common() -> None:
    """
    Member n is an anti-common on the t node before its first location (the
    round the split starts there), at its share-weighted q; no member holds it,
    nothing is copied. The pair's end keeps its own piece.
    """
    dem, g, names = _graph(True)
    n = dem.num_mech_pauli + names.index("n")
    assert g.num_anti == 1 and g.anti_mech.tolist() == [n]
    assert g.num_shared_mechs == 0 and n not in g.member_mechs.tolist()
    assert g.anti_p[0] == pytest.approx(0.4)
    # its t node opens a round of wire 0 after its first; the pair's end is
    # in a later one
    r = int(g.anti_round[0])
    assert g.round_ptr[0] < r < g.round_ptr[1]
    assert g.corr.round[0, 0] > r - g.round_ptr[0]


def test_engines_refuse_the_graph() -> None:
    from alg_decoder.loss.graph import graph_of

    _, g, _ = _graph(True)
    with pytest.raises(ValueError, match="anti-common nodes"):
        graph_of(g)
