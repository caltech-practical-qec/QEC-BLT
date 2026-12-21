"""
The soft merge on the factor graph (`loss.soft_merge`): each twin maps to a
graph edge (a common, a member or a dummy's edge) or
to none (a plain variable, merged by prior XOR); a twin with degenerate copies
merges at its own column's node; the node check runs on the graph; the prior
XOR is exact and, at the gauge 1/2, a gauge freeze.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
from ladder_dems import Round, general_dem, plain

N_P = 6

#: a: a plain member of rounds 0 and 1 (one copy); b, c: a dummy's edges; d:
#: a common; e: a one-round wire's member; all0, all1: the all-round ones.
WIRES = [
    [
        Round(0.5, [plain(0.5, "a"), (0.4, [("b", 0.5), ("c", 0.5)])]),
        Round(0.5, [plain(0.5, "a")], [("d", 0.5)]),
    ],
    [Round(1.0, [plain(0.6, "e")])],
]
#: Pauli j -> the loss mechanism it is a twin of (Pauli 5 has none)
TWIN_OF = {0: "all0", 1: "d", 2: "a", 3: "c", 4: "e"}


def _dem(**kw: Any) -> tuple[Any, dict[str, int]]:
    """`WIRES` with H and L such that Pauli j is the twin of `TWIN_OF[j]`."""
    names: list[str] = []
    probe = general_dem(WIRES, n_P=N_P, names=names)
    col = {n: N_P + i for i, n in enumerate(names)}
    combos = list(itertools.combinations(range(10), 3))
    H = np.zeros((10, probe.num_mech), np.uint8)
    for j in range(probe.num_mech):  # every column its own detectors
        H[list(combos[j]), j] = 1
    for j, name in TWIN_OF.items():
        H[:, j] = H[:, col[name]]
    L = np.zeros((1, probe.num_mech), np.uint8)
    return general_dem(WIRES, n_P=N_P, H=H, L=L, **kw), col


def test_each_twin_maps_to_its_edge_on_the_graph() -> None:
    from alg_decoder.dem_tools.context import derive_twin_pairs
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.soft_merge import (
        COMMON,
        EXCL,
        GAUGE,
        twin_edges,
        twin_pairs_of,
    )

    dem, col = _dem()
    assert dem.twin_pairs is None  # hand-built: derived, as the DEM tools do
    pairs = twin_pairs_of(dem)
    assert np.array_equal(pairs, derive_twin_pairs(dem))
    assert pairs.tolist() == [[j, col[n]] for j, n in sorted(TWIN_OF.items())]

    g = factor_graph(dem)
    assert g.copy_of.tolist() == [col["a"]]
    e = twin_edges(g, pairs)
    assert e.kind.tolist() == [GAUGE, COMMON, EXCL, EXCL, EXCL]
    assert e.edge[0] == -1
    assert g.common_mech[e.edge[1]] == col["d"]
    # a merges at its first node, round 0's member: its own column, not the copy
    assert g.member_mechs[e.edge[2]] == col["a"] and e.edge[2] == 0
    assert g.member_mechs[e.edge[3]] == col["c"]  # the dummy's second edge
    assert g.member_mechs[e.edge[4]] == col["e"]


def test_the_node_check_runs_on_the_graph() -> None:
    """
    A ladder DEM's twin on no node that is not all-round is refused when the
    DEM holds its wire; a window's whose wire lies outside it is not (its node
    is there); the linear model's twins are all plain, so nothing is.
    """
    import dataclasses

    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.soft_merge import check_twins_on_nodes, twin_pairs_of

    dem, col = _dem()
    check_twins_on_nodes(factor_graph(dem), twin_pairs_of(dem))
    # all0, Pauli 0's twin, no longer all-round: a loss mechanism on no node
    orphan = dataclasses.replace(
        dem, all_mech=dem.all_mech[1:], all_meas=dem.all_meas[1:], all_p=dem.all_p[1:]
    )
    with pytest.raises(ValueError, match=f"{col['all0']} is a twin on no ladder"):
        check_twins_on_nodes(factor_graph(orphan), twin_pairs_of(orphan))
    outside = orphan.mech_meas.copy()
    outside[col["all0"] - orphan.num_mech_pauli] = orphan.num_measurements
    window_like = dataclasses.replace(orphan, mech_meas=outside)
    check_twins_on_nodes(factor_graph(window_like), twin_pairs_of(window_like))
    lin = _linear(dem)
    check_twins_on_nodes(factor_graph(lin), twin_pairs_of(lin))


def _linear(dem: Any) -> Any:
    """`dem` as a linear context: no wire, every loss mechanism plain."""
    import dataclasses

    i32 = np.int32
    return dataclasses.replace(
        dem,
        model="linear",
        wire_meas=np.zeros(0, np.int64),
        round_ptr=np.zeros(1, i32),
        round_lo=np.zeros(0, i32),
        round_hi=np.zeros(0, i32),
        wire_pre_prior=np.zeros(0),
        round_prior=np.zeros(0),
        round_P=np.zeros(0),
        cell_ptr=np.zeros(1, i32),
        round_p_empty=np.zeros(0),
        common_round=np.zeros(0, i32),
        common_mech=np.zeros(0, i32),
        common_p=np.zeros(0),
        member_ptr=np.zeros(1, i32),
        member_mech_ptr=np.zeros(1, i32),
        member_mechs=np.zeros(0, i32),
        member_p=np.zeros(0),
        member_mech_p=np.zeros(0),
        member_loc_ptr=np.zeros(1, i32),
        member_locs=np.zeros(0, i32),
        all_mech=np.zeros(0, i32),
        all_meas=np.zeros(0, np.int64),
        all_p=np.zeros(0),
    )


def test_the_prior_xor_is_exact_and_the_gauge_freeze_at_one_half() -> None:
    """
    On the linear model every twin is plain: the Pauli freezes and its twin
    takes P(exactly one fires). At the gauge 1/2 (an all-round twin at blend
    1) the XOR is 1/2: the twin keeps LLR 0, as a gauge freeze leaves it.
    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import BIG_LLR, loss_masks
    from alg_decoder.loss.soft_merge import PriorXorMerge, twin_pairs_of

    dem, col = _dem()
    lin = _linear(dem)
    g = factor_graph(lin)
    merge = PriorXorMerge.of(g, twin_pairs_of(lin))
    assert merge.pauli.tolist() == [0, 1, 2, 3, 4]
    meas_lost = np.array([[True, False], [False, False]])
    llr, _ = loss_masks(g, meas_lost, blend_alpha=1.0)
    out, merges = merge.apply(llr)
    assert merges.tolist() == [4, 0]  # wire 0's twins live on shot 0 only
    assert np.array_equal(out[1], llr[1])
    for j in range(4):
        p1, p2 = 1 / (1 + np.exp(llr[0, j])), 1 / (1 + np.exp(llr[0, col[TWIN_OF[j]]]))
        p = p1 * (1 - p2) + p2 * (1 - p1)
        assert out[0, j] == BIG_LLR
        assert out[0, col[TWIN_OF[j]]] == pytest.approx(np.log((1 - p) / p), abs=1e-5)

    ladder = factor_graph(dem)
    gauge = PriorXorMerge.of(ladder, twin_pairs_of(dem))
    assert gauge.pauli.tolist() == [0]  # all0 alone is plain on the ladder
    llr, _ = loss_masks(ladder, meas_lost, blend_alpha=1.0)
    out, merges = gauge.apply(llr)
    assert merges.tolist() == [1, 0]
    assert out[0, 0] == BIG_LLR and out[0, col["all0"]] == 0.0
    assert np.array_equal(np.delete(out, 0, axis=1), np.delete(llr, 0, axis=1))
