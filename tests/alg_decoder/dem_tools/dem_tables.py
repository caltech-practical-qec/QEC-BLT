"""
A `DemContext`'s ladder and pair tables recomputed from their definitions, for
the tests on the small circuits and on the gross144 maps.

Each reads only a context's locations, edges and ladder index, never the
intermediate masses `map_to_context` computes.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.map_to_context.pairs import AFTER, AT, BEFORE

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext


def exact_pair_factor(
    pa: float, pc: float, p3: float, qa: float = 0.3, qc: float = 0.2
) -> npt.NDArray[np.float64]:
    """
    Compute the log of a gate's pair factor from the joint, by enumeration.

    Atoms A and C meet at gate g, each lost before g with probability `qa` /
    `qc`; at g each is lost by its `I_ERROR` (`pa` / `pc`), then the `II_ERROR`
    (`p3`) loses both. The joint of the two states (BEFORE, AT, AFTER g or
    never) is divided by the independent model (only the `I_ERROR`s at g); the
    quotient does not depend on `qa` and `qc`.

    Args:
        pa: A's `I_ERROR` hazard at g.
        pc: C's.
        p3: The pair's `II_ERROR` probability.
        qa: P(A lost before g).
        qc: P(C lost before g).

    Returns:
        float64 `[3, 3]`, rows A's state, columns C's, in log.

    """

    def p(event: int, prob: float) -> float:
        return prob if event else 1.0 - prob

    def state(gone: int, *lost_at_g: int) -> int:
        return BEFORE if gone else (AT if any(lost_at_g) else AFTER)

    joint = np.zeros((3, 3))
    for gone_a, gone_c, ea, ec, e3 in itertools.product((0, 1), repeat=5):
        w = p(gone_a, qa) * p(gone_c, qc) * p(ea, pa) * p(ec, pc) * p(e3, p3)
        joint[state(gone_a, ea, e3), state(gone_c, ec, e3)] += w
    alone_a, alone_c = np.zeros(3), np.zeros(3)
    for gone, e in itertools.product((0, 1), repeat=2):
        alone_a[state(gone, e)] += p(gone, qa) * p(e, pa)
        alone_c[state(gone, e)] += p(gone, qc) * p(e, pc)
    out: npt.NDArray[np.float64] = np.log(joint / np.outer(alone_a, alone_c))
    return out


def _wire_rounds(c: DemContext) -> list[tuple[int, list[npt.NDArray[np.int64]]]]:
    """
    Per wire: its index and each round's locations (`round_lo` <= location
    < `round_hi`, on the wire's measurement), in time order.
    """
    out = []
    for w in range(len(c.wire_meas)):
        rounds = []
        for r in range(int(c.round_ptr[w]), int(c.round_ptr[w + 1])):
            locs = np.arange(c.round_lo[r], c.round_hi[r])
            rounds.append(locs[c.loc_meas[locs] == c.wire_meas[w]])
        out.append((w, rounds))
    return out


def cell_shares(c: DemContext) -> npt.NDArray[np.float64]:
    """
    Compute each location's prior over its cell's.

    On a wire of two or more rounds the locations of one round with one slot
    (`loc_slot` >= 0) are a cell; a location in the wire's pre cell (slot -1)
    or on any other wire is its own location, share 1.

    Args:
        c: The context.

    Returns:
        float64 `[n_loc]`.

    """
    prior = np.asarray(c.loc_prior, np.float64)
    out = np.ones(len(prior))
    for _, rounds in _wire_rounds(c):
        if len(rounds) < 2:
            continue
        for locs in rounds:
            for slot in np.unique(c.loc_slot[locs]):
                if slot >= 0:
                    cell = locs[c.loc_slot[locs] == slot]
                    out[cell] = prior[cell] / prior[cell].sum()
    return out


def member_probabilities(c: DemContext) -> npt.NDArray[np.float64]:
    """
    Compute each member's P(its node | its round).

    On a chain (two or more rounds): the member's cell prior over its round's
    mass (slotted locations, plus the pre cell, slot -1, in the first round),
    times, for a single-mechanism member, the mechanism's prior-weighted firing
    probability over the cell. On a one-round wire: the sum over the member's
    locations of share times edge probability (single mechanism) or of share
    (dummy).

    Args:
        c: The context.

    Returns:
        float64 `[n_member]`, in member order.

    """
    prior = np.asarray(c.loc_prior, np.float64)
    share = np.asarray(c.loc_share, np.float64)
    out = np.zeros(len(c.member_loc_ptr) - 1)
    for w, rounds in _wire_rounds(c):
        pre = sum(prior[locs[c.loc_slot[locs] < 0]].sum() for locs in rounds)
        for r, locs in enumerate(rounds):
            mass = prior[locs[c.loc_slot[locs] >= 0]].sum() + (pre if r == 0 else 0.0)
            members = range(
                c.member_ptr[c.round_ptr[w] + r], c.member_ptr[c.round_ptr[w] + r + 1]
            )
            for mbr in members:
                mine = c.member_locs[c.member_loc_ptr[mbr] : c.member_loc_ptr[mbr + 1]]
                mechs = c.member_mechs[
                    c.member_mech_ptr[mbr] : c.member_mech_ptr[mbr + 1]
                ]
                fires_pi, fires_s = 0.0, 0.0
                for k in mine:
                    for e in range(c.loc_mech_start[k], c.loc_mech_end[k]):
                        if len(mechs) == 1 and c.mech_of_edge[e] == mechs[0]:
                            fires_pi += prior[k] * c.edge_probs[e]
                            fires_s += share[k] * c.edge_probs[e]
                cell = prior[mine].sum()
                if len(rounds) >= 2:
                    out[mbr] = cell / mass * (fires_pi / cell if len(mechs) == 1 else 1)
                else:
                    out[mbr] = fires_s if len(mechs) == 1 else share[mine].sum()
    return out


def pair_cell_factor(
    logF: npt.NDArray[np.float64], frac0: float, frac1: float
) -> npt.NDArray[np.float64]:
    """
    Compute F~, a pair's factor over (before, in g's cell, after): an end's
    "in g's cell" is AT g with its share of the cell and AFTER g with the
    rest, each entry the share-weighted sum of the factor (not its log).

    Args:
        logF: `[3, 3]` the factor, in log.
        frac0: Side 0's share of its cell (1: addressed by its location).
        frac1: Side 1's.

    Returns:
        float64 `[3, 3]` F~, in log.

    """
    F = np.exp(logF)
    w0, w1 = (
        np.array([[1.0, 0.0, 0.0], [0.0, f, 1.0 - f], [0.0, 0.0, 1.0]])
        for f in (frac0, frac1)
    )
    out: npt.NDArray[np.float64] = np.log(w0 @ F @ w1.T)
    return out
