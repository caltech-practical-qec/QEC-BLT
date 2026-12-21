"""
Compute the correlated-loss factors, one per `II_ERROR` pair.

A correlated gate g between wires A and C has a per-atom `I_ERROR` (hazards
pA, pC) and an `II_ERROR` (p3). The joint over the wires' loss locations is
the independent model times one factor per gate on each wire's state relative
to g: lost before, at, or after g:

                C before              C at                           C after
    A before    1                     (pC + (1-pC) p3) / pC          1 - p3
    A at        (pA + (1-pA) p3)/pA   (pA pC + (1-pA pC) p3)/(pA pC)  1 - p3
    A after     1 - p3                1 - p3                          1 - p3

`corr_logF` is that table in log. Where an end sits in a cell of a wire with
two or more rounds, the decoder addresses the cell: state 1 is "in g's cell",
`corr_frac` is g's share of the cell, and `corr_logF_cell` (F~) has that share
summed in. Elsewhere `corr_frac` is 1.

With p3 = 0 the factor is 1. A pair with p3 > 0 on a location of zero hazard
is refused: the table divides by the hazard.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import cell_logF

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.context import LadderIndex
    from alg_decoder.dem_tools.map_to_context.priors import LocationPriors
    from alg_decoder.dem_tools.map_to_context.rounds import Rounds

BEFORE, AT, AFTER = 0, 1, 2


class Pairs(NamedTuple):
    """
    Per `II_ERROR` pair, its factor.

    Attributes:
        corr_loc: int32 `[n_pair, 2]`: each atom's location.
        corr_wire: int32 `[n_pair, 2]`: its wire (-1: none).
        corr_p3: float64 `[n_pair]`: the pair-loss probability.
        corr_logF: float64 `[n_pair, 3, 3]`: the table, in log.
        corr_frac: float64 `[n_pair, 2]`: g's share of the end's cell (1: its
            location).
        corr_logF_cell: float64 `[n_pair, 3, 3]`: log F~, the table with the
            cell shares summed in.

    """

    corr_loc: npt.NDArray[np.int32]
    corr_wire: npt.NDArray[np.int32]
    corr_p3: npt.NDArray[np.float64]
    corr_logF: npt.NDArray[np.float64]
    corr_frac: npt.NDArray[np.float64]
    corr_logF_cell: npt.NDArray[np.float64]


def _logF(pa: float, pc: float, p3: float) -> npt.NDArray[np.float64]:
    """Return the factor table in log, row = side 0's state."""
    F = np.zeros((3, 3))
    if p3 == 0:
        return F  # the factor is 1
    if pa == 0 or pc == 0:
        raise ValueError(
            f"an II_ERROR of probability {p3} sits on a location of zero hazard "
            f"(I_ERROR probabilities {pa}, {pc}): the correlated factor divides "
            "by the hazard; give the location a non-zero I_ERROR or the pair zero"
        )
    log_survive = math.log1p(-p3)
    for a in range(3):
        for c in range(3):
            F[a, c] = log_survive
    F[BEFORE, BEFORE] = 0.0
    F[BEFORE, AT] = math.log((pc + (1 - pc) * p3) / pc)
    F[AT, BEFORE] = math.log((pa + (1 - pa) * p3) / pa)
    F[AT, AT] = math.log((pa * pc + (1 - pa * pc) * p3) / (pa * pc))
    return F


def pairs(
    corr_loc: npt.NDArray[np.integer[Any]],
    locations: Locations,
    ladder: Ladder,
    ix: LadderIndex,
    loc: LocationPriors,
    p_II: npt.ArrayLike,
    rnd: Rounds,
) -> Pairs:
    """
    Compute every correlated pair's factor.

    Args:
        corr_loc: `[n_pair, 2]`: the map's pairs, each atom's location.
        locations: The map's `Locations`.
        ladder: The `Ladder` the stage runs on.
        ix: Its `context.LadderIndex`.
        loc: The location priors.
        p_II: `[n_pair]`: the pairs' probabilities.
        rnd: The rounds' cell priors.

    Returns:
        The `Pairs` of `corr_loc`.

    Raises:
        ValueError: If a pair of non-zero probability sits on a location of
            zero hazard.

    """
    n = len(corr_loc)
    ends = np.asarray(corr_loc, np.int64).reshape(n, 2)
    wire_of_meas = {int(meas): w for w, meas in enumerate(ladder.wire_meas)}
    rounds_of_wire = np.diff(ladder.round_ptr)
    p3 = np.asarray(p_II, np.float64)

    wire = np.full((n, 2), -1, np.int64)
    frac = np.ones((n, 2))
    logF, logF_cell = np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    for g in range(n):
        for side in range(2):
            k = ends[g, side]
            wire[g, side] = wire_of_meas.get(int(locations.loc_meas[k]), -1)
            r, slot = ix.loc_round[k], ladder.loc_slot[k]
            if r >= 0 and slot >= 0 and rounds_of_wire[ix.round_wire[r]] >= 2:
                cell = rnd.cell_prior[rnd.cell_ptr[r] + slot]
                if cell > 0:
                    frac[g, side] = min(float(loc.prior[k]) / cell, 1.0)
        logF[g] = _logF(loc.hazard[ends[g, 0]], loc.hazard[ends[g, 1]], p3[g])
        logF_cell[g] = cell_logF(logF[g], frac[g, 0], frac[g, 1])
    return Pairs(
        corr_loc=ends.astype(np.int32),
        corr_wire=wire.astype(np.int32),
        corr_p3=p3,
        corr_logF=logF,
        corr_frac=frac,
        corr_logF_cell=logF_cell,
    )
