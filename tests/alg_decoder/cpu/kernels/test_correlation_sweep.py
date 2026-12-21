"""
The patched ladder sweep on correlation on locations: flooding sweeps of a
small DEM built from its locations (`ladder_dems.location_dem`), against
exact enumeration in float64.

With the check-side inputs fixed, every wire's subgraph is a tree and the
pairs join the wires without a loop in every case below, so a few flooding
steps reach each column's exact message.

The reference shares no code with the decoder: it enumerates where each wire
was lost (its location, at its share of the wire's loss) and, given that, fires
every mechanism independently: a common at `common_p` when the loss precedes
its round, a member's mechanisms at their q when the loss is in its cell. A pair
weighs the two locations by `corr_logF` on each end's position relative to the
gate (before, at, after). A member cell cut by a gate is in pieces, each its
own copy of the mechanism and its own variable here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from graph_sweeps import GraphSweeps
from ladder_dems import Cell, LocRound, LocWire, Pair, location_dem

#: float32 messages over the flooding sweeps against float64
TOL = 1e-5
#: the sweep's message clip (`ladder_rules.h` LLR_MAX)
LLR_MAX = 20.0
#: flooding steps: more than any case's diameter
STEPS = 6

#: The wires (locations by their place in each wire, `LocWire.locations`):
#: 0 a chain with a pre cell (0, 1), a member a (2, 3), a dead cell (4, 5);
#:   round 1: b (6, 7) and the dummy d of e and f (8, 9); round 2: h (10, 11)
#: 1 a one-round wire: x on two locations (0, 1), a dead one (2), y (3)
#: 2 a one-round wire with no member (0 .. 3)
#: 3 a chain with no pre cell: m (0), a dead cell (1); round 1: n (2, 3)
WIRES = [
    LocWire(
        pre=[0.04, 0.03],
        rounds=[
            LocRound([Cell([0.10, 0.05], [("a", 0.5)]), Cell([0.08, 0.06])]),
            LocRound(
                [
                    Cell([0.10, 0.07], [("b", 0.5)]),
                    Cell([0.06, 0.05], [("e", 0.6), ("f", 0.3)]),
                ],
                commons=[("c1", 0.5)],
            ),
            LocRound([Cell([0.09, 0.04], [("h", 0.5)])], commons=[("c2", 0.3)]),
        ],
    ),
    LocWire(
        [
            LocRound(
                [
                    Cell([0.20, 0.10], [("x", 0.5)]),
                    Cell([0.15]),
                    Cell([0.10], [("y", 0.4)]),
                ]
            )
        ]
    ),
    LocWire([LocRound([Cell([0.10, 0.20, 0.15, 0.05])])]),
    LocWire(
        [
            LocRound([Cell([0.10], [("m", 0.5)]), Cell([0.05])]),
            LocRound([Cell([0.10, 0.10], [("n", 0.5)])], commons=[("c3", 0.5)]),
        ]
    ),
]

#: hazards and pair probabilities: strong pairs, so a missed one shows
_H = (0.3, 0.25, 0.4)
CASES: dict[str, list[Pair]] = {
    # an end in a chain's cell (b's first location), the other on x's second
    "chain_cell": [(0, 6, 1, 1, _H)],
    # the pre cell: its first location, and its second (cut there)
    "pre_cell": [(0, 0, 1, 0, _H)],
    "pre_cell_cut": [(0, 1, 1, 3, _H)],
    # a one-round wire with no member: its location variable, two pairs on it
    "memberless": [(0, 10, 2, 1, _H), (1, 0, 2, 3, (0.2, 0.3, 0.5))],
    # a gate past a member's first location: a in two pieces, two copies
    "member_split": [(0, 3, 1, 0, _H)],
    # the same in a dummy's cell: e and f in two pieces
    "dummy_split": [(0, 9, 1, 1, _H)],
    # a gate past a dead cell's first location, the partner on a chain
    "dead_cut": [(0, 5, 3, 2, _H)],
    # an end on a chain's first round, which has no pre cell
    "first_round": [(3, 0, 1, 2, _H)],
    # two pairs on one location
    "shared_location": [(0, 6, 1, 0, _H), (0, 6, 3, 2, (0.2, 0.3, 0.5))],
}


def _mechanisms(
    w: int, gates: set[int], shared: set[int]
) -> list[tuple[str, int, Any]]:
    """
    Wire w's mechanism variables, given where it was lost: `(name, piece,
    P(fires | location))` over its locations; on a chain a member's cell is
    in pieces at the gates past its first location, and after a gate several
    pairs end on (piece 0 keeps the mechanism's column, a later one a
    copy's). A one-round wire is never cut.
    """
    wire = WIRES[w]
    locs = wire.locations()
    if len(wire.rounds) == 1:
        gates = shared = set()
    out = []
    for r, rd in enumerate(wire.rounds):
        before = np.array([lr < r for lr, _, _ in locs])
        for name, p in rd.commons:
            out.append((name, 0, np.where(before, p, 0.0)))
        for c, cell in enumerate(rd.cells):
            at = [i for i, (lr, lc, _) in enumerate(locs) if (lr, lc) == (r, c)]
            starts = [
                i for k, i in enumerate(at) if k and (i in gates or at[k - 1] in shared)
            ]
            pieces = np.split(np.array(at), [at.index(i) for i in starts])
            for name, q in cell.member:
                for k, piece in enumerate(pieces):
                    fire = np.zeros(len(locs))
                    fire[piece] = q
                    out.append((name, k, fire))
    return out


def _exact(
    pairs: list[Pair], g: Any, names: list[str], lam: npt.NDArray[np.float64]
) -> dict[int, float]:
    """Every column on a ladder node -> its exact message (module docstring)."""
    n_P, n_dem = g.num_mech_pauli, g.num_mech_dem

    def column(name: str, piece: int) -> int:
        orig = n_P + names.index(name)
        copies = [n_dem + i for i, o in enumerate(g.copy_of.tolist()) if o == orig]
        return ([orig, *copies])[piece]

    gates = [
        {la for wa, la, *_ in pairs if wa == w}
        | {lc for _, _, wc, lc, _ in pairs if wc == w}
        for w in range(len(WIRES))
    ]
    ends = [(wa, la) for wa, la, *_ in pairs] + [(wc, lc) for _, _, wc, lc, _ in pairs]
    shared = [
        {loc for w2, loc in ends if w2 == w and ends.count((w, loc)) >= 2}
        for w in range(len(WIRES))
    ]
    shares, per_col = [], []  # per wire: Z(location), and per column Z(it fires)
    for w, wire in enumerate(WIRES):
        prior = np.array([p for _, _, p in wire.locations()])
        z = prior / prior.sum()
        fired = {}
        for name, piece, fire in _mechanisms(w, gates[w], shared[w]):
            col = column(name, piece)
            on = fire * np.exp(-lam[col])
            z = z * (1.0 - fire + on)
            fired[col] = on / (1.0 - fire + on)
        shares.append(z)
        per_col.append(fired)

    def position(w: int, loc: int) -> npt.NDArray[np.int64]:
        n = len(WIRES[w].locations())
        return np.where(np.arange(n) < loc, 0, np.where(np.arange(n) == loc, 1, 2))

    from alg_decoder.dem_tools.map_to_context.pairs import _logF

    # the joint over every wire's location, a product of shares and pair tables
    joint = np.ones([len(s) for s in shares])
    for w, z in enumerate(shares):
        joint *= z.reshape([-1 if i == w else 1 for i in range(len(shares))])
    for wa, la, wc, lc, (pa, pc, p3) in pairs:
        F = np.exp(_logF(pa, pc, p3))
        table = F[position(wa, la)[:, None], position(wc, lc)[None, :]]
        shape = [1] * len(shares)
        shape[wa], shape[wc] = table.shape
        joint = joint * (table if wa < wc else table.T).reshape(shape)
    Z = joint.sum()
    out = {}
    for w, fired in enumerate(per_col):
        axes = tuple(i for i in range(len(shares)) if i != w)
        at_w = joint.sum(axis=axes)
        for col, f in fired.items():
            z1 = float((at_w * f).sum())
            out[col] = float(
                np.clip(np.log((Z - z1) / z1) - lam[col], -LLR_MAX, LLR_MAX)
            )
    return out


def _graph(pairs: list[Pair], names: list[str] | None = None) -> Any:
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    dem = location_dem(WIRES, pairs, names=names)
    return factor_graph(dem, LossModel(correlation_patches=True))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("case", list(CASES))
def test_the_patched_sweeps_reach_the_exact_marginals(case: str, seed: int) -> None:
    names: list[str] = []
    g = _graph(CASES[case], names)
    rng = np.random.default_rng(seed)
    lam = np.zeros(g.num_mech, np.float32)
    lam[g.num_mech_pauli :] = rng.uniform(-4.0, 4.0, g.num_mech - g.num_mech_pauli)
    want = _exact(CASES[case], g, names, lam.astype(np.float64))
    written = sorted(set(g.common_mech.tolist()) | set(g.member_mechs.tolist()))
    assert sorted(want) == written
    sw = GraphSweeps(g)
    for _ in range(STEPS):
        got = sw.patched(lam)
    np.testing.assert_allclose(
        got[written], [want[c] for c in written], rtol=TOL, atol=TOL
    )
    # not vacuous: the pairs moved the messages
    plain = GraphSweeps(g).patched(lam, with_patches=False)
    assert np.abs(got[written] - plain[written]).max() > 0.05


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c not in ("member_split", "dummy_split", "shared_location")],
)
def test_the_split_is_the_same_distribution(case: str) -> None:
    """
    No pair active, the split ladder's plain sweep is the DEM's.

    The split changes the rounds, not the model (`loss.correlation`). (A cut
    member is two copies, whose columns the DEM does not have.)
    """
    from alg_decoder.loss.graph import factor_graph

    split = _graph(CASES[case])
    whole = factor_graph(location_dem(WIRES, CASES[case]))
    assert split.round_P.size >= whole.round_P.size
    rng = np.random.default_rng(7)
    lam = rng.uniform(-4.0, 4.0, whole.num_mech).astype(np.float32)
    lam[: whole.num_mech_pauli] = 0.0
    a = GraphSweeps(whole).plain(lam)
    b = GraphSweeps(split).plain(lam)
    written = sorted(set(whole.common_mech.tolist()) | set(whole.member_mechs.tolist()))
    np.testing.assert_allclose(a[written], b[written], rtol=TOL, atol=TOL)


def test_no_active_pair_is_the_plain_statements_bit_for_bit() -> None:
    """Every pair inactive: the patched entry runs its plain statements."""
    g = _graph(CASES["memberless"] + CASES["chain_cell"])
    lam = np.random.default_rng(1).uniform(-4, 4, g.num_mech).astype(np.float32)
    off = GraphSweeps(g, np.zeros(g.corr.num_pairs, bool))
    for _ in range(3):
        assert np.array_equal(off.patched(lam), off.patched(lam, with_patches=False))


def test_the_round_split_and_addressing() -> None:
    """
    Where the ends sit: a cut pre cell and a cut member's cell each start a
    round of their own; a member cut in two is two members on its mechanism
    (one copy); a pair on a cut cell has F~ recomputed from g's share of the
    new cell, one on an uncut cell keeps the DEM's.
    """
    pairs = CASES["pre_cell_cut"] + CASES["member_split"] + CASES["chain_cell"]
    dem = location_dem(WIRES, pairs)
    g = _graph(pairs)
    c = g.corr
    # wire 0: [pre loc 0] [pre loc 1] [a's loc 2] [a's loc 3] [dead] | [b] [d] | [h]
    rounds = np.diff(g.round_ptr).tolist()
    assert rounds[0] == 3 + 5 and rounds[1:] == np.diff(dem.round_ptr)[1:].tolist()
    assert c.round[:, 0].tolist() == [1, 3, 5] and (c.atom[:, 1] >= 0).all()
    assert g.num_shared_mechs == 1 and g.copy_of.size == 1
    # the pre cell cut at its second location: g is all of its new cell
    from alg_decoder.dem_tools.context import cell_logF

    np.testing.assert_allclose(
        c.logF[0], cell_logF(dem.corr_logF[0], 1.0, 1.0), atol=1e-6
    )
    np.testing.assert_allclose(c.logF[2], dem.corr_logF_cell[2], atol=1e-6)
    # the round's P is split by the pieces' shares and sums back
    np.testing.assert_allclose(
        g.round_P[: rounds[0]].astype(np.float64).sum(),
        dem.round_P[: np.diff(dem.round_ptr)[0]].sum(),
        rtol=1e-6,
    )


def test_a_pair_with_an_end_on_no_wire_is_left_out() -> None:
    """Its atom is never lost, so its factor is a constant."""
    import dataclasses

    dem = location_dem(WIRES, CASES["memberless"])
    wire = np.asarray(dem.corr_wire).copy()
    wire[1, 0] = -1
    g = _factor_graph(dataclasses.replace(dem, corr_wire=wire))
    assert g.corr.num_pairs == 1


def test_too_many_atoms_are_refused() -> None:
    from alg_decoder.loss.correlation import MAX_ANC_ATOMS

    wires = [*WIRES[:2], LocWire([LocRound([Cell([0.01] * (MAX_ANC_ATOMS + 1))])])]
    with pytest.raises(ValueError, match="MAX_ANC_ATOMS"):
        _factor_graph(location_dem(wires, [(0, 6, 2, 0, _H)]))


def _factor_graph(dem: Any) -> Any:
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    return factor_graph(dem, LossModel(correlation_patches=True))


def test_every_pair_in_order() -> None:
    """Sanity of the cases: every end names a location of its wire."""
    for pairs in CASES.values():
        for wa, la, wc, lc, _ in pairs:
            assert la < len(WIRES[wa].locations()) and lc < len(WIRES[wc].locations())
