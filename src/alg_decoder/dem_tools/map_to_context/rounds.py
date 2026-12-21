"""
Compute the rounds' and cells' priors from the location priors pi.

    round_prior[r]     sum of pi over round r's cells (pre cell excluded)
    wire_pre_prior[w]  pi of wire w's pre cell (0 if it has none)
    cell_prior[c]      sum of pi over cell c
    round_P[r]         P(round r | wire lost): its mass (pre cell added to the
                       first round) over its wire's; 1 on a one-round wire; 0
                       on a ladder with zero loss prior

Every sum runs in location order, so the masses are reproducible bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder
    from alg_decoder.dem_tools.context import LadderIndex


class Rounds(NamedTuple):
    """
    The rounds' and cells' priors, as defined in the module docstring.

    Attributes:
        wire_pre_prior: float64 `[n_wire]`.
        round_prior: float64 `[n_round]`.
        round_mass: float64 `[n_round]`: `round_prior` with the pre cell added
            to the first round.
        round_P: float64 `[n_round]`.
        cell_ptr: int32 `[n_round + 1]`.
        cell_prior: float64 `[n_cell]`.

    """

    wire_pre_prior: npt.NDArray[np.float64]
    round_prior: npt.NDArray[np.float64]
    round_mass: npt.NDArray[np.float64]
    round_P: npt.NDArray[np.float64]
    cell_ptr: npt.NDArray[np.int32]
    cell_prior: npt.NDArray[np.float64]


def rounds(
    ladder: Ladder, ix: LadderIndex, prior: npt.NDArray[np.floating[Any]]
) -> Rounds:
    """
    Compute the rounds' and cells' priors.

    Args:
        ladder: The map's `Ladder`.
        ix: Its `context.LadderIndex`.
        prior: `[n_loc]`: the location priors pi.

    Returns:
        The `Rounds` of `ladder` at the location priors `prior`.

    """
    pri = prior.astype(np.float64)
    n_round, n_wire = len(ladder.round_lo), len(ladder.wire_meas)
    loc_round, round_wire = ix.loc_round, ix.round_wire

    # each round's cells: one per slot, up to its highest slot
    n_cells = np.zeros(n_round, np.int64)
    for loc in range(len(pri)):
        r, slot = int(loc_round[loc]), int(ladder.loc_slot[loc])
        if r >= 0 and slot >= 0:
            n_cells[r] = max(n_cells[r], slot + 1)
    cell_ptr = np.concatenate([[0], np.cumsum(n_cells)]).astype(np.int32)

    round_prior = np.zeros(n_round)
    wire_pre_prior = np.zeros(n_wire)
    cell_prior = np.zeros(int(cell_ptr[-1]))
    for loc in range(len(pri)):
        r, slot = int(loc_round[loc]), int(ladder.loc_slot[loc])
        if r < 0:
            continue  # a location on no wire
        if slot < 0:  # the wire's pre cell: in no slot
            wire_pre_prior[round_wire[r]] += pri[loc]
        else:
            round_prior[r] += pri[loc]
            cell_prior[cell_ptr[r] + slot] += pri[loc]

    round_mass = round_prior.copy()
    round_P = np.zeros(n_round)
    for w in range(n_wire):
        lo, hi = int(ladder.round_ptr[w]), int(ladder.round_ptr[w + 1])
        if hi == lo:
            continue
        round_mass[lo] += wire_pre_prior[w]
        if hi - lo == 1:
            round_P[lo] = 1.0  # certain, given its heralding measurement
            continue
        total = 0.0
        for r in range(lo, hi):
            total += round_mass[r]
        if total > 0:
            for r in range(lo, hi):
                round_P[r] = round_mass[r] / total
        # else: a ladder that cannot be lost, P = 0
    return Rounds(
        wire_pre_prior=wire_pre_prior,
        round_prior=round_prior,
        round_mass=round_mass,
        round_P=round_P,
        cell_ptr=cell_ptr,
        cell_prior=cell_prior,
    )
