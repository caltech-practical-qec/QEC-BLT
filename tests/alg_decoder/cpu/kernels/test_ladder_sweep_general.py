"""
One plain ladder sweep on the general ladder against exact enumeration of
each wire's factor graph.

With the check-side inputs `lam_chk` fixed, a wire's subgraph is a tree, so one
sweep's message to each mechanism is exactly log Z(e=0)/Z(e=1) of the wire's
distribution without that mechanism's own `lam_chk`. The float64 reference
enumerates every configuration from the ladder's factors and shares no code
with the sweep. The wires add dummies, soft commons, memberless rounds and
mechanisms on two nodes (split into degenerate copies, so the ladder stays a
tree).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from ladder_dems import Round, general_dem, plain

#: float32 logs under -ffast-math against float64
TOL = 1e-5
#: the sweep's message clip (`ladder_rules.h` LLR_MAX)
LLR_MAX = 20.0

#: Five wires (comments: what each exercises).
WIRES: list[list[Round]] = [
    # a plain member and a dummy of two; two soft commons on one t node; a
    # single-mechanism dummy at member_mech_p < 1
    [
        Round(0.3, [plain(0.3, "a"), (0.4, [("b", 0.6), ("c", 0.3)])]),
        Round(0.4, [plain(0.5, "f")], [("d", 0.5), ("e", 0.2)]),
        Round(0.3, [(0.2, [("h", 0.5)]), plain(0.3, "i")], [("g", 0.7)]),
    ],
    # x on members of rounds 0 and 2 (a gapped support); y on a member of
    # round 0 and on a dummy's edge in round 2; a round without members
    [
        Round(0.25, [plain(0.4, "x"), plain(0.3, "y")]),
        Round(0.25, [], [("z", 0.5)]),
        Round(0.25, [plain(0.5, "x"), (0.3, [("v", 0.5), ("y", 0.4)])], [("u", 0.3)]),
        Round(0.25, [plain(0.6, "s")], [("w", 0.5)]),
    ],
    # one round: p on a plain member and on a dummy's edge of the same round
    [Round(1.0, [plain(0.3, "p"), (0.4, [("q", 0.5), ("p", 0.6)]), plain(0.2, "t")])],
    # two commons on the last t node, which has no exclusion
    [Round(0.6, [plain(0.5, "m")]), Round(0.4, [], [("c1", 0.5), ("c2", 0.35)])],
    # one round, no members
    [Round(1.0)],
]


def _exact(
    rounds: list[Round],
    common_cols: list[list[int]],
    edge_cols: list[list[list[int]]],
    lam: npt.NDArray[np.float64],
) -> dict[int, float]:
    """
    Enumerate one wire: column -> the ladder's exact message to it.

    Args:
        rounds: the wire's rounds.
        common_cols: per round, its commons' columns.
        edge_cols: per round, per member, its mechanisms' columns.
        lam: the check-side evidence per column.

    """
    # the binary variables: each member node, then each mechanism node
    members = [(i, m) for i, rd in enumerate(rounds) for m in range(len(rd.members))]
    nodes = [
        ("c", i, k, col) for i, cs in enumerate(common_cols) for k, col in enumerate(cs)
    ]
    nodes += [
        ("e", i, (m, j), col)
        for i, ms in enumerate(edge_cols)
        for m, cols in enumerate(ms)
        for j, col in enumerate(cols)
    ]
    if not nodes:  # a wire without a mechanism sends no message
        return {}
    n_m = len(members)
    bits = np.array(list(itertools.product([0, 1], repeat=n_m + len(nodes))), bool)
    d = {mem: bits[:, k] for k, mem in enumerate(members)}
    e = bits[:, n_m:]
    R = len(rounds)

    evidence = np.exp(-(e * np.array([lam[n[3]] for n in nodes])).sum(axis=1))
    Z = np.zeros(bits.shape[0])
    for k in range(R):  # the round the wire is lost in
        w = np.full(bits.shape[0], rounds[k].P if R >= 2 else 1.0)
        for i, rd in enumerate(rounds):
            on = R == 1 or i == k  # r_i: lost at exactly this round
            fired = [d[(i, m)] for m in range(len(rd.members))]
            n_fired = np.sum(fired, axis=0) if fired else np.zeros_like(w)
            excl = np.where(n_fired == 0, 1.0 - sum(p for p, _ in rd.members), 0.0)
            for m, (p, _) in enumerate(rd.members):
                excl = np.where((n_fired == 1) & fired[m], p, excl)
            w *= excl if on else (n_fired == 0)
        for col_k, (kind, i, idx, _) in enumerate(nodes):
            x = e[:, col_k]
            if kind == "c":  # on t_i: lost before round i
                p = rounds[i].commons[idx][1]
                w *= np.where(x, p, 1.0 - p) if k < i else ~x
            else:
                m, j = idx
                a = rounds[i].members[m][1][j][1]
                w *= np.where(d[(i, m)], np.where(x, a, 1.0 - a), ~x)
        Z += w
    Z *= evidence
    out = {}
    for col_k, node in enumerate(nodes):
        z1, z0 = Z[e[:, col_k]].sum(), Z[~e[:, col_k]].sum()
        out[node[3]] = float(np.log(z0 / z1) - lam[node[3]])
    return out


def _reference(g: Any, lam: npt.NDArray[np.float64]) -> dict[int, float]:
    """Every wire of `WIRES` enumerated, in the factor graph `g`'s columns."""
    out: dict[int, float] = {}
    for w, rounds in enumerate(WIRES):
        r0 = int(g.round_ptr[w])
        common_cols, edge_cols = [], []
        for i in range(len(rounds)):
            r = r0 + i
            common_cols.append(
                g.common_mech[g.common_ptr[r] : g.common_ptr[r + 1]].tolist()
            )
            edge_cols.append(
                [
                    g.member_mechs[
                        g.member_mech_ptr[m] : g.member_mech_ptr[m + 1]
                    ].tolist()
                    for m in range(g.member_ptr[r], g.member_ptr[r + 1])
                ]
            )
        out.update(_exact(rounds, common_cols, edge_cols, lam))
    return {c: float(np.clip(v, -LLR_MAX, LLR_MAX)) for c, v in out.items()}


def _sweep(g: Any, lam_chk: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """One kernel sweep of the whole graph `g`, every column live."""
    from alg_decoder.cpu.kernels.checkserial_bp import ladder_sweep
    from alg_decoder.cpu.kernels.ladder_graph import (
        GRAPH_ARRAYS,
        ladder_graph,
        sweep_scratch,
    )

    widths = (g.max_rounds, g.max_members, g.max_dummy)
    graph = ladder_graph({name: getattr(g, name) for name in GRAPH_ARRAYS}, *widths)
    lam_lad = np.full(g.num_mech, 123.0, np.float32)  # a column not written keeps it
    return ladder_sweep(graph, lam_chk, lam_lad, sweep_scratch(*widths))


def _graph() -> Any:
    from alg_decoder.loss.graph import factor_graph

    return factor_graph(general_dem(WIRES))


@pytest.mark.parametrize("seed", range(8))
def test_one_sweep_is_the_exact_marginal_of_each_wire(seed: int) -> None:
    g = _graph()
    rng = np.random.default_rng(seed)
    lam_chk = np.zeros(g.num_mech, np.float32)
    lam_chk[g.num_mech_pauli :] = rng.uniform(-6.0, 6.0, g.num_mech - g.num_mech_pauli)
    got = _sweep(g, lam_chk)
    want = _reference(g, lam_chk.astype(np.float64))
    # every common and member column (the copies included), and nothing else
    written = sorted(set(g.common_mech.tolist()) | set(g.member_mechs.tolist()))
    assert sorted(want) == written
    np.testing.assert_allclose(
        got[written], [want[c] for c in written], rtol=TOL, atol=TOL
    )
    untouched = np.setdiff1d(np.arange(g.num_mech), written)
    assert (got[untouched] == 123.0).all()


def test_a_mechanism_on_several_nodes_gets_a_copy_per_further_node(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    x, y and p sit on two nodes each, so each gets one appended column, a
    copy of its own in H and L, on the second node in node order; every node
    has its own column. The count is logged once, as a warning.
    """
    from alg_decoder.loss.graph import factor_graph

    names: list[str] = []
    rng = np.random.default_rng(0)
    probe = general_dem(WIRES, names=names)
    H = rng.integers(0, 2, (6, probe.num_mech), dtype=np.uint8)
    L = rng.integers(0, 2, (2, probe.num_mech), dtype=np.uint8)
    dem = general_dem(WIRES, H=H, L=L)
    with caplog.at_level(logging.WARNING, logger="alg_decoder.loss.graph"):
        g = factor_graph(dem)
    assert len(caplog.records) == 1 and "3 loss mechanisms" in caplog.text

    n_P = dem.num_mech_pauli
    col = {n: n_P + i for i, n in enumerate(names)}
    assert g.num_shared_mechs == 3
    assert g.copy_of.tolist() == [col["x"], col["y"], col["p"]]
    assert g.num_mech == dem.num_mech + 3 and g.num_mech_dem == dem.num_mech
    nodes = np.concatenate([g.common_mech, g.member_mechs])
    assert np.unique(nodes).size == nodes.size, "a column on two nodes"
    # the copies: on the later node (round 2's member x, round 2's dummy edge
    # y, the dummy's edge p), the DEM's own column on the first
    copies = np.arange(dem.num_mech, g.num_mech)
    assert set(copies.tolist()) <= set(g.member_mechs.tolist())
    assert (g.H_csr[:, copies] != g.H_csr[:, g.copy_of]).nnz == 0
    assert (g.L_csr[:, copies] != g.L_csr[:, g.copy_of]).nnz == 0
    assert (g.H_csr[:, : dem.num_mech] != dem.H_csr).nnz == 0
    loss = g.copy_of - n_P
    assert np.array_equal(g.mech_meas[dem.num_mech_loss :], dem.mech_meas[loss])
    assert np.array_equal(g.cond_llr[dem.num_mech_loss :], dem.cond_llr[loss])
    # each copy carries its own node's probabilities: x's second member is 0.5
    m = int(np.flatnonzero(g.member_mechs == dem.num_mech)[0])
    assert g.member_p[np.searchsorted(g.member_mech_ptr, m, side="right") - 1] == 0.5


def test_corrections_fold_by_xor_and_priors_expand_to_the_copies() -> None:
    g = _graph()
    n = g.num_mech_dem
    corr = np.zeros((2, g.num_mech), np.int32)
    corr[0, g.copy_of[0]] = 1  # x on its first node only
    corr[1, n] = 1  # x on its second node only
    corr[1, n + 1] = corr[1, g.copy_of[1]] = 1  # y on both: cancels
    folded = g.fold(corr)
    assert folded.shape == (2, n)
    assert folded[0, g.copy_of[0]] == 1 and folded[1, g.copy_of[0]] == 1
    assert folded[1, g.copy_of[1]] == 0
    llr = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    wide = g.expand(llr)
    assert np.array_equal(wide[:, :n], llr)
    assert np.array_equal(wide[:, n:], llr[:, g.copy_of])
    assert g.expand(wide) is not None and g.expand(wide).shape == wide.shape
    with pytest.raises(ValueError, match="priors over"):
        g.expand(llr[:, :-1])


@pytest.mark.gpu
def test_priors_on_the_card_expand_to_the_copies_as_on_the_host(cupy: Any) -> None:
    g = _graph()
    n = g.num_mech_dem
    assert g.copy_of.size
    llr = np.random.default_rng(4).random((3, n)).astype(np.float32)
    host = g.expand(llr)
    for given in (llr, host):
        card = g.expand(cupy.asarray(given))
        assert isinstance(card, cupy.ndarray) and card.flags.c_contiguous
        assert card.dtype == cupy.float32
        assert cupy.asnumpy(card).tobytes() == host.tobytes()
    with pytest.raises(ValueError, match="priors over"):
        g.expand(cupy.asarray(llr[:, :-1]))


def test_a_memory_structured_dem_has_no_shared_mechanism(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from decode_contexts import steane_dem

    from alg_decoder.loss.graph import factor_graph

    dem = steane_dem()
    assert dem.memory_structured
    with caplog.at_level(logging.WARNING, logger="alg_decoder.loss.graph"):
        g = factor_graph(dem)
    assert g.num_shared_mechs == 0 and g.copy_of.size == 0 and not caplog.records
    assert g.num_mech == dem.num_mech and g.H_csr.shape == dem.H_csr.shape


def test_soft_all_p_opens_at_its_log_odds_and_copies_open_with_their_original() -> None:
    """
    An all-round mechanism opens at log((1 - all_p) / all_p) (0 at the
    gauge 1/2); a copy opens with its original's measurement and prior.
    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import BIG_LLR, loss_masks

    p = 0.3
    g = factor_graph(general_dem(WIRES, all_p=p))
    assert np.allclose(g.all_llr, np.log((1 - p) / p))
    meas_lost = np.array([[True, True, False, False, False]])
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    chains, groups = wa[g.chain_wires], wa[g.group_wires]
    n_P = g.num_mech_pauli
    on = g.mech_meas[g.all_mech - n_P] <= 1
    assert np.allclose(llr[0, g.all_mech[on]], np.log((1 - p) / p))
    assert (llr[0, g.all_mech[~on]] == BIG_LLR).all()
    copies = np.arange(g.num_mech_dem, g.num_mech)
    assert np.array_equal(llr[0, copies] < BIG_LLR, g.mech_meas[copies - n_P] <= 1)
    assert chains[:, 0].tolist() == [True, True, False] and groups[:, 0].tolist() == [
        False
    ]


def test_the_shots_view_keeps_dummies_and_drops_frozen_edges() -> None:
    """
    `cpu.views.ladder_view` re-indexes dummies: a live wire keeps every
    member with a mechanism left, and a member's frozen mechanisms leave its
    edge list; a sweep of the view is the sweep of the full graph on those
    columns when nothing is frozen.
    """
    from alg_decoder.cpu import views
    from alg_decoder.cpu.kernels.checkserial_bp import ladder_sweep
    from alg_decoder.loss.masking import BIG_LLR, loss_masks

    g = _graph()
    lc = views.pack_ladder(g)
    meas_lost = np.ones((1, 5), bool)
    llr = loss_masks(g, meas_lost, blend_alpha=1.0)[0][0]
    v = views.ladder_view(g.H_csr.tocsc(), lc, llr)
    assert v["wire_live"].tolist() == [0, 1, 2, 3]  # wire 4 has no member
    rng = np.random.default_rng(3)
    lam = rng.uniform(-6, 6, g.num_mech).astype(np.float32)
    lam[: g.num_mech_pauli] = 0.0
    full = _sweep(g, lam)
    zero = np.zeros(v["n_mech"], np.float32)
    sub = ladder_sweep(v["graph"], views.trim(v, lam), zero, views.sweep_scratch(v))
    keep = v["keep"]
    written = sorted(set(g.common_mech.tolist()) | set(g.member_mechs.tolist()))
    pos = np.searchsorted(keep, written)
    assert np.array_equal(sub[pos], full[written])

    # freeze the dummy edge c of wire 0: the dummy keeps b alone
    frozen = llr.copy()
    c_col = int(g.member_mechs[g.member_mech_ptr[1] + 1])
    frozen[c_col] = BIG_LLR
    v2 = views.ladder_view(g.H_csr.tocsc(), lc, frozen)
    arrays = v2["graph"][1]
    assert np.diff(arrays["member_mech_ptr"])[:2].tolist() == [1, 1]
    assert arrays["member_mech_p"][1] == np.float32(0.6)
