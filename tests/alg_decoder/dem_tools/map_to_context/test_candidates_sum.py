"""
The candidate loss locations behind one lost measurement are mutually
exclusive, so a loss mechanism's conditional probability is the SUM of its
branches, `sum_k P(r_k | wire lost) p_{e,k}`, never their XOR. Pinned against
hand-computed sums on wires where the two rules differ, and on a circuit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from synthetic import wire_context

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.context import DemContext


#: The detectors (one mechanism each) a loss at each position of the wire flips.
ALL, COM, G, U = range(4)
#: Location priors pi_k, large enough that a sum and an XOR differ visibly.
PI = np.array([0.05, 0.1, 0.2, 0.1, 0.3])
#: pos 0-1: ALL and the common COM (a prefix: its t node before position 2);
#: pos 2-4: one round, G over positions 2 and 4 (one member), U at 3.
PER_POS = [
    [(ALL, 0.5), (COM, 0.3)],
    [(ALL, 0.5), (COM, 0.4)],
    [(ALL, 0.5), (G, 0.2)],
    [(ALL, 0.5), (U, 0.5)],
    [(ALL, 0.5), (G, 0.7)],
]


def _xor(terms: Sequence[float] | npt.NDArray[np.float64]) -> float:
    """The probability that an odd number of independent events fire."""
    return cast(float, 0.5 * (1.0 - np.prod([1.0 - 2.0 * t for t in terms])))


def _p(llr: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The probability of a float32 LLR, `log((1 - p) / p)`."""
    return 1.0 / (1.0 + np.exp(np.asarray(llr, np.float64)))


def _column_of(ctx: DemContext, det: int) -> int:
    """The loss mechanism (an index into `cond_llr`) whose signature is `det`."""
    H = ctx.H_csr.tocsc()[:, ctx.num_mech_pauli :]
    (col,) = [
        c
        for c in range(H.shape[1])
        if H.indices[H.indptr[c] : H.indptr[c + 1]].tolist() == [det]
    ]
    return col


def test_a_wires_branches_sum_on_a_hand_wire() -> None:
    m, ctx = wire_context(PER_POS, prior=PI)
    pi = PI.astype(np.float32).astype(np.float64)
    s = pi / pi.sum()  # P(r_k | wire lost)
    np.testing.assert_allclose(ctx.loc_share, s, rtol=1e-12)

    # the static prior of every mechanism: its branches summed over the wire
    want = {
        ALL: 0.5 * s.sum(),
        COM: 0.3 * s[0] + 0.4 * s[1],
        G: 0.2 * s[2] + 0.7 * s[4],
        U: 0.5 * s[3],
    }
    xor = {
        ALL: _xor(0.5 * s),
        COM: _xor([0.3 * s[0], 0.4 * s[1]]),
        G: _xor([0.2 * s[2], 0.7 * s[4]]),
    }
    p = _p(ctx.cond_llr)
    for det, w in want.items():
        got = p[_column_of(ctx, det)]
        np.testing.assert_allclose(got, w, rtol=1e-5, err_msg=f"mechanism {det}")
        if det in xor:  # the rule matters here: XOR would be visibly lower
            assert abs(xor[det] - w) > 1e-3 * w, det
            assert not np.isclose(got, xor[det], rtol=1e-3), det

    # the ladder member G (its cell: positions 2 and 4): P(G | its round) is
    # the candidates' pi-weighted branches summed, over the round's mass
    rnd = pi[2:].sum()
    g_member = (0.2 * pi[2] + 0.7 * pi[4]) / rnd
    g_xor = _xor([0.2 * pi[2] / rnd, 0.7 * pi[4] / rnd])
    by_mech = {int(c): k for k, c in enumerate(ctx.member_mechs)}
    got = ctx.member_p[by_mech[_column_of(ctx, G)]]
    np.testing.assert_allclose(got, g_member, rtol=1e-6)
    assert not np.isclose(got, g_xor, rtol=1e-3)
    # the common mechanism: the branches over its prefix, share-weighted
    (com,) = ctx.common_p
    np.testing.assert_allclose(com, want[COM] / s[:2].sum(), rtol=1e-6)
    # the all-round mechanism: P(mechanism | wire lost), every branch summed
    np.testing.assert_allclose(ctx.all_p, [want[ALL]], rtol=1e-6)
    assert abs(xor[ALL] - want[ALL]) > 0.1  # (1 - prod(1 - s_k)) / 2 = 0.35


def test_a_one_round_wires_member_sums_its_candidates() -> None:
    """
    On a one-round wire a member over two locations is `sum_k s_k p_{e,k}`.
    """
    pi = np.array([0.1, 0.3, 0.2])
    _, ctx = wire_context(
        [[(ALL, 0.5), (G, 0.4)], [ALL, U], [(ALL, 0.5), (G, 0.6)]], prior=pi
    )
    assert len(ctx.round_lo) == 1 and len(ctx.common_mech) == 0
    s = pi.astype(np.float32).astype(np.float64)
    s = s / s.sum()
    want = 0.4 * s[0] + 0.6 * s[2]
    by_mech = {int(c): k for k, c in enumerate(ctx.member_mechs)}
    col = _column_of(ctx, G)
    np.testing.assert_allclose(ctx.member_p[by_mech[col]], want, rtol=1e-6)
    np.testing.assert_allclose(_p(ctx.cond_llr[col]), want, rtol=1e-5)
    assert not np.isclose(want, _xor([0.4 * s[0], 0.6 * s[2]]), rtol=1e-3)


def test_cond_llr_is_the_branch_sum_on_a_circuit(steane_map: DemMap) -> None:
    """
    Every loss mechanism's static prior is its share-weighted edge sum.

    On mechanisms fired from several locations the XOR differs measurably.
    """
    c = steane_map.context()
    n_mech_loss = c.num_mech - c.num_mech_pauli
    terms: list[list[float]] = [[] for _ in range(n_mech_loss)]
    for loc in range(len(c.loc_meas)):
        for e in range(c.loc_mech_start[loc], c.loc_mech_end[loc]):
            terms[int(c.mech_of_edge[e])].append(
                float(c.loc_share[loc]) * float(c.edge_probs[e])
            )
    want = np.clip([sum(t) for t in terms], 1e-7, 1 - 1e-7)
    np.testing.assert_allclose(_p(c.cond_llr), want, rtol=1e-4)
    multi = [k for k, t in enumerate(terms) if len(t) > 1]
    assert multi, "no mechanism fired from two locations: the test is vacuous"
    gap = max(abs(sum(terms[k]) - _xor(terms[k])) / sum(terms[k]) for k in multi)
    assert gap > 1e-2, gap


def test_a_dummys_edges_sum_over_its_locations() -> None:
    """
    P(mechanism | dummy) is the share-weighted sum over the dummy's positions.
    """
    V = 4
    pi = np.array([0.05, 0.1, 0.2, 0.3, 0.15])
    # pos 0-1: ALL and COM; round 1: {U, V} at positions 2 and 3 (one dummy
    # member), G at 4
    per = [
        [(ALL, 0.5), (COM, 0.3)],
        [(ALL, 0.5), (COM, 0.4)],
        [(ALL, 0.5), (U, 0.3), (V, 0.6)],
        [(ALL, 0.5), (U, 0.7), (V, 0.2)],
        [(ALL, 0.5), (G, 0.4)],
    ]
    _, ctx = wire_context(per, prior=pi)
    p = pi.astype(np.float32).astype(np.float64)
    s = p / p.sum()
    (dummy,) = np.flatnonzero(np.diff(ctx.member_mech_ptr) == 2)
    lo = ctx.member_mech_ptr[dummy]
    assert sorted(
        ctx.member_locs[ctx.member_loc_ptr[dummy] : ctx.member_loc_ptr[dummy + 1]]
    ) == [2, 3]
    got = dict(
        zip(ctx.member_mechs[lo : lo + 2].tolist(), ctx.member_mech_p[lo : lo + 2])
    )
    for det, (a, b) in {U: (0.3, 0.7), V: (0.6, 0.2)}.items():
        want = (a * s[2] + b * s[3]) / (s[2] + s[3])
        xor = _xor([a * s[2], b * s[3]]) / (s[2] + s[3])
        g = got[_column_of(ctx, det)]
        np.testing.assert_allclose(g, want, rtol=1e-6, err_msg=f"mechanism {det}")
        assert not np.isclose(g, xor, rtol=1e-3), det
    # the dummy itself: its cell over its round, P(dummy | round)
    np.testing.assert_allclose(
        ctx.member_p[dummy], (p[2] + p[3]) / p[2:].sum(), rtol=1e-6
    )
