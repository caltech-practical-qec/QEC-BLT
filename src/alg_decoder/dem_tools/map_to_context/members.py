"""
Compute the members' and ladder edges' probabilities at a noise point.

With pi the location priors, s_k = P(r_k | wire lost) the wire shares, p_{e,k}
the edge probabilities, pi(cell) a member's mass and m(round) the round's mass
(`Rounds.round_mass`):

    member_p       P(member's node | round); the node is the mechanism for a
                   single-mechanism member, the dummy for a set
      ladder round:    single  (pi(cell) / m(round)) * (sum_k pi_k p_{e,k} / pi(cell))
                       dummy   pi(cell) / m(round)
      one-round wire:  single  max(sum_k s_k p_{e,k}, 1e-30)
                       dummy   sum_k s_k
    member_mech_p  P(mechanism | dummy) = sum_k s_k p_{e,k} / sum_k s_k; 1 for
                   a single-mechanism member
    round_p_empty  max(1 - sum of the round's member_p, 1e-12)
    common_p,      share-weighted mean of p_{e,k} over the mechanism's support
    anti_p, all_p
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder
    from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import LossMechanisms
    from alg_decoder.dem_tools.context import LadderIndex
    from alg_decoder.dem_tools.map_to_context.priors import LocationPriors
    from alg_decoder.dem_tools.map_to_context.rounds import Rounds


class Members(NamedTuple):
    """
    The ladder's probabilities, as defined in the module docstring.

    Attributes:
        member_p: float64 `[n_member]`.
        member_mech_p: float64, per `member_mechs` entry.
        round_p_empty: float64 `[n_round]`.
        common_p: float64 `[n_common]`.
        all_p: float64 `[n_all]`.
        anti_p: float64 `[n_anti]` (empty without anti-commons).

    """

    member_p: npt.NDArray[np.float64]
    member_mech_p: npt.NDArray[np.float64]
    round_p_empty: npt.NDArray[np.float64]
    common_p: npt.NDArray[np.float64]
    all_p: npt.NDArray[np.float64]
    anti_p: npt.NDArray[np.float64]


def _mech_averages(
    loss_mechs: LossMechanisms, share: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Return per loss mechanism sum s_k p_{e,k} / sum s_k over its edges (0 if
    the shares sum to 0).
    """
    n = loss_mechs.H_loss.shape[1]
    num, den = np.zeros(n), np.zeros(n)
    for loc in range(len(loss_mechs.loc_mech_start)):
        for e in range(loss_mechs.loc_mech_start[loc], loss_mechs.loc_mech_end[loc]):
            num[loss_mechs.mech_of_edge[e]] += share[loc] * loss_mechs.edge_probs[e]
            den[loss_mechs.mech_of_edge[e]] += share[loc]
    out = np.zeros(n)
    for col in range(n):
        if den[col] > 0:
            out[col] = num[col] / den[col]
    return out


def members(
    ladder: Ladder,
    loss_mechs: LossMechanisms,
    ix: LadderIndex,
    loc: LocationPriors,
    rnd: Rounds,
) -> Members:
    """
    Compute the members' and edges' probabilities.

    Every sum runs in location and edge order.

    Args:
        ladder: The map's `Ladder`.
        loss_mechs: The map's `LossMechanisms`.
        ix: The ladder's `context.LadderIndex`.
        loc: The location priors (pi and the wire shares s_k).
        rnd: The rounds' masses.

    Returns:
        The `Members` of `ladder`.

    """
    pri, share = loc.prior.astype(np.float64), loc.share
    n_member = len(ix.member_mech)
    loc_member = ix.loc_member

    # 1. per member: its pi mass and its share mass, over its locations
    mass, share_mass = np.zeros(n_member), np.zeros(n_member)
    for k in range(len(pri)):
        mbr = loc_member[k]
        if mbr >= 0:
            mass[mbr] += pri[k]
            share_mass[mbr] += share[k]

    # 2. a single-mechanism member's sums of pi p and s p, and each dummy
    #    edge's sum of s p, over the member's positions
    own_pi_p, own_share_p = np.zeros(n_member), np.zeros(n_member)
    dummy_edge_weight = np.zeros(len(ladder.member_mechs))
    for k in range(len(pri)):
        mbr = loc_member[k]
        if mbr < 0:
            continue
        lo, hi = ladder.member_mech_ptr[mbr], ladder.member_mech_ptr[mbr + 1]
        for e in range(loss_mechs.loc_mech_start[k], loss_mechs.loc_mech_end[k]):
            mech, p = loss_mechs.mech_of_edge[e], loss_mechs.edge_probs[e]
            for entry in range(lo, hi):
                if ladder.member_mechs[entry] == mech:
                    dummy_edge_weight[entry] += share[k] * p
                    break
            if hi - lo == 1 and mech == ladder.member_mechs[lo]:
                own_pi_p[mbr] += pri[k] * p
                own_share_p[mbr] += share[k] * p

    # 3. per member: P(its node | its round)
    rounds_of_wire = np.diff(ladder.round_ptr)
    member_p = np.zeros(n_member)
    for mbr in range(n_member):
        r = ix.member_round[mbr]
        single = ladder.member_mech_ptr[mbr + 1] - ladder.member_mech_ptr[mbr] == 1
        if rounds_of_wire[ix.round_wire[r]] >= 2:  # a ladder round
            cell = rnd.cell_prior[rnd.cell_ptr[r] + ix.member_slot[mbr]]
            round_mass = rnd.round_mass[r]
            in_round = cell / round_mass if round_mass > 0 else 0.0
            if single:
                fires = own_pi_p[mbr] / mass[mbr] if mass[mbr] > 0 else 0.5
                member_p[mbr] = in_round * fires
            else:
                member_p[mbr] = in_round
        elif single:
            member_p[mbr] = max(own_share_p[mbr], 1e-30)
        else:
            member_p[mbr] = share_mass[mbr]

    # 4. P(mechanism | dummy)
    member_mech_p = np.zeros(len(ladder.member_mechs))
    for mbr in range(n_member):
        lo, hi = ladder.member_mech_ptr[mbr], ladder.member_mech_ptr[mbr + 1]
        for entry in range(lo, hi):
            if hi - lo == 1:
                member_mech_p[entry] = 1.0
            elif share_mass[mbr] > 0:
                member_mech_p[entry] = dummy_edge_weight[entry] / share_mass[mbr]

    # 5. P(no member fires | round)
    round_total = np.zeros(len(ladder.round_lo))
    for mbr in range(n_member):
        round_total[ix.member_round[mbr]] += member_p[mbr]
    round_p_empty = np.zeros(len(ladder.round_lo))
    for r in range(len(ladder.round_lo)):
        round_p_empty[r] = max(1.0 - round_total[r], 1e-12)
    # 6. common, all-round and anti-common mechanisms
    average = _mech_averages(loss_mechs, share)
    return Members(
        member_p=member_p,
        member_mech_p=member_mech_p,
        round_p_empty=round_p_empty,
        common_p=np.array([average[col] for col in ladder.common_mech], np.float64),
        all_p=np.array([average[col] for col in ladder.all_mech], np.float64),
        anti_p=np.array([average[col] for col in ladder.anti_mech], np.float64),
    )
