"""
Where a ladder factor graph is not exact (`loss.diagnostics`): girth of the
patches' wire graph, degenerate mechanisms, inexact averages and shared gate
cells, on hand-built graphs and on the r04 memory DEM.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import numpy as np
import pytest
from decode_contexts import r04_dem
from ladder_dems import Round, general_dem, plain


def _diagnose(dem: Any) -> Any:
    from alg_decoder.loss.correlation import correlate
    from alg_decoder.loss.diagnostics import diagnose

    return diagnose(dem, *correlate(dem))


@pytest.mark.parametrize(
    ("n", "edges", "girth"),
    [
        (4, [(0, 1), (1, 2), (1, 3)], None),  # a tree
        (4, [(0, 1), (2, 3)], None),  # a forest
        (3, [(0, 1), (1, 2), (0, 1)], 2),  # two pairs between wires 0 and 1
        (4, [(0, 1), (1, 2), (2, 0), (2, 3)], 3),
        (5, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)], 4),
        # a pentagon and a disjoint triangle: the triangle
        (8, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 5)], 3),
    ],
)
def test_girth(n: int, edges: list[tuple[int, int]], girth: int | None) -> None:
    from alg_decoder.loss.diagnostics import _girth

    assert _girth(n, edges) == girth


def test_a_mechanism_on_two_nodes_of_its_wire_is_degenerate() -> None:
    """
    Mechanism x on two rounds' members and y on a member and a dummy edge
    (wire 0), p once (wire 1, one round): only x and y are degenerate.
    """
    from alg_decoder.loss.diagnostics import Degenerate, diagnose

    names: list[str] = []
    wires = [
        [
            Round(0.5, [plain(0.4, "x"), plain(0.3, "y")]),
            Round(0.5, [plain(0.5, "x"), (0.3, [("v", 0.5), ("y", 0.4)])]),
        ],
        [Round(1.0, [plain(0.3, "p")])],
    ]
    dem = general_dem(wires, names=names)
    col = {n: i for i, n in enumerate(names)}
    got = diagnose(dem, dem, None)
    assert got.degenerate == [
        Degenerate(0, col["x"], 2),
        Degenerate(0, col["y"], 2),
    ]
    assert got.girth is None and not got.multi_patch and not got.shared_cells


def test_r04_memory_is_exact_but_for_its_patch_cycles(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    The memory circuit's every averaged prior is exact, no location holds
    two pairs, no mechanism is degenerate (the graph's D8 count agrees), and
    the patches' wire graph has 4-cycles, but no two wires share two pairs:
    no warning (the girth is not warned about).
    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    dem = r04_dem()
    with caplog.at_level(logging.WARNING):
        g = factor_graph(dem, LossModel(correlation_patches=True))
    got = _diagnose(dem)
    assert len(got.degenerate) == g.num_shared_mechs == 0
    assert sum(got.num_averages.values()) > 0 and got.inexact == []
    assert got.shared_cells == [] and got.multi_patch == []
    assert got.girth == 4
    assert not caplog.records


def test_unequal_edge_probabilities_are_an_inexact_average(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    One common's edges given two values: that common, and only it, with
    their difference, warned about as a common.
    """
    from alg_decoder.loss.diagnostics import warn

    dem = r04_dem()
    c = int(dem.common_mech[0])
    probs = np.array(dem.edge_probs, dtype=np.float64)
    edges = np.flatnonzero(np.asarray(dem.mech_of_edge) == c)
    assert edges.size >= 2
    probs[edges[0]] = probs[edges[1]] + 0.125
    got = _diagnose(dataclasses.replace(dem, edge_probs=probs))
    assert [(a.kind, a.mech, a.num_locs) for a in got.inexact] == [
        ("common", c, edges.size)
    ]
    assert got.inexact[0].max_diff == pytest.approx(0.125)
    with caplog.at_level(logging.WARNING):
        warn(got)
    assert len(caplog.records) == 1
    assert f"1 of {got.num_averages['common']} common nodes" in caplog.text


def test_two_pairs_on_one_location_are_a_shared_gate_cell() -> None:
    """
    Two pairs with an end on one chain wire, the second moved onto the
    first's location: that location, with two ends.
    """
    dem = r04_dem()
    wire = np.asarray(dem.corr_wire).reshape(-1, 2)
    loc = np.asarray(dem.corr_loc).reshape(-1, 2).copy()
    chains = np.flatnonzero(np.diff(np.asarray(dem.round_ptr)) >= 2)
    w = int(next(w for w in wire[:, 0] if w in chains and (wire[:, 0] == w).sum() >= 2))
    p0, p1 = np.flatnonzero(wire[:, 0] == w)[:2]
    loc[p1, 0] = loc[p0, 0]
    got = _diagnose(dataclasses.replace(dem, corr_loc=loc.reshape(dem.corr_loc.shape)))
    assert got.shared_cells == [(int(loc[p0, 0]), 2)]


def test_two_pairs_between_two_wires_are_a_multi_patch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Pair 1 moved onto pair 0's two locations: its two wires share two
    patches (girth 2, and both locations shared), and both are warned about.
    """
    from alg_decoder.loss.diagnostics import warn

    dem = r04_dem()
    wire = np.asarray(dem.corr_wire).reshape(-1, 2).copy()
    loc = np.asarray(dem.corr_loc).reshape(-1, 2).copy()
    wire[1], loc[1] = wire[0], loc[0]
    moved = dataclasses.replace(
        dem,
        corr_wire=wire.reshape(dem.corr_wire.shape),
        corr_loc=loc.reshape(dem.corr_loc.shape),
    )
    got = _diagnose(moved)
    a, b = sorted(wire[0].tolist())
    assert got.multi_patch == [(a, b, 2)] and got.girth == 2
    assert got.shared_cells == sorted((int(k), 2) for k in loc[0])
    with caplog.at_level(logging.WARNING):
        warn(got)
    assert "share two or more correlation patches" in caplog.text
    assert "two or more correlated pairs" in caplog.text


def test_the_graph_build_does_not_search_for_the_girth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `factor_graph` warns of every finding but the girth (`warn`), so it
    leaves the search out (`diagnose`'s `girth`): the build runs with the
    search made to raise, and `diagnose` alone still finds r04's 4-cycles.
    """
    from alg_decoder.loss import diagnostics
    from alg_decoder.loss.correlation import correlate
    from alg_decoder.loss.graph import LossModel, factor_graph

    dem = r04_dem()
    lad, corr = correlate(dem)
    assert diagnostics.diagnose(dem, lad, corr).girth == 4
    assert diagnostics.diagnose(dem, lad, corr, girth=False).girth is None

    def searched(*args: Any) -> None:
        raise AssertionError("the graph build searched for the girth")

    monkeypatch.setattr(diagnostics, "_girth", searched)
    factor_graph(dem, LossModel(correlation_patches=True))
    with pytest.raises(AssertionError, match="searched for the girth"):
        diagnostics.diagnose(dem, lad, corr)


def test_an_all_round_mechanism_off_the_graphs_wires_is_wire_minus_one() -> None:
    """
    A window keeps the whole DEM's measurement indices but only its own
    wires: an all-round mechanism whose heralding measurement is no wire of
    the graph is still checked, with wire -1, rather than raising.
    """
    from alg_decoder.loss.diagnostics import diagnose

    dem = r04_dem()
    probs = np.array(dem.edge_probs, dtype=np.float64)
    c = int(dem.all_mech[0])
    edges = np.flatnonzero(np.asarray(dem.mech_of_edge) == c)
    probs[edges[0]] = probs[edges[1]] + 0.125  # so it is reported
    off = np.asarray(dem.all_meas).copy()
    off[0] = int(np.max(dem.wire_meas)) + 1  # no wire is heralded there
    got = diagnose(dataclasses.replace(dem, edge_probs=probs, all_meas=off), dem, None)
    assert [(a.kind, a.wire, a.mech) for a in got.inexact] == [("all", -1, c)]
