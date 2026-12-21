"""
The linear loss model's differences from the ladder model.

The linear DEM keeps the graph but makes every loss mechanism a plain variable
at its static prior P(mechanism | wire lost) = sum_k P(r_k | wire lost)
p_{e,k} (`priors.cond_llr`). It has no ladder and no correlated factors, so
the later steps run on an empty ladder and no pairs (`structure`).

Correlated loss is merged into the hazards instead: each `II_ERROR` pair's two
`I_ERROR` slots take the independent probability q* = 1 - (1 - p)
sqrt(1 - p3), which matches the probability that neither atom is lost.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations


def q_star(p: float, p3: float) -> float:
    """
    Return the independent per-atom loss probability q* of a correlated gate.

    The gate is `I_ERROR(p)` on each atom then `II_ERROR(p3)` on the pair; q*
    solves (1 - q*)^2 = (1 - p)^2 (1 - p3).

    Args:
        p: Each atom's `I_ERROR` probability.
        p3: The pair's `II_ERROR` probability.

    Returns:
        q*; exactly `p` at p3 = 0 (the formula would round it).

    """
    if p3 == 0:
        return p
    return 1.0 - (1.0 - p) * math.sqrt(1.0 - p3)


def pair_slots(
    locations: Locations, corr_loc: npt.NDArray[np.integer[Any]]
) -> npt.NDArray[np.int64]:
    """
    Find each pair's two `I_ERROR` slots.

    That is the last slot of each atom's location in `corr_loc`, since an
    `II_ERROR` closes its atoms' cells.

    Args:
        locations: The map's `Locations`.
        corr_loc: `[n_pair, 2]`: each pair's two locations.

    Returns:
        int64 `[n_pair, 2]`: each pair's two slots.

    """
    last_slot: dict[int, int] = {}  # location -> its slot of highest rank
    for slot in range(len(locations.target_loc)):
        loc = int(locations.target_loc[slot])
        if loc < 0:
            continue  # unheralded: no location
        rank = int(locations.target_rank[slot])
        if loc not in last_slot or rank > locations.target_rank[last_slot[loc]]:
            last_slot[loc] = slot
    out = np.zeros((len(corr_loc), 2), np.int64)
    for g in range(len(corr_loc)):
        for side in range(2):
            out[g, side] = last_slot[int(corr_loc[g, side])]
    return out


def independent_p_I(
    locations: Locations,
    corr_loc: npt.NDArray[np.integer[Any]],
    p_I: npt.ArrayLike,
    p_II: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Merge each correlated pair into its two slots' hazards: p -> q*(p, p3).

    Args:
        locations: The map's `Locations`.
        corr_loc: `[n_pair, 2]`: each pair's two locations.
        p_I: `[n_slot]`: per `I_ERROR` target, its probability.
        p_II: `[n_pair]`: per `II_ERROR` pair, its probability.

    Returns:
        float64 `[n_slot]`: a copy of `p_I` with the pairs merged in.

    """
    out = np.asarray(p_I, np.float64).copy()
    slots = pair_slots(locations, corr_loc)
    for g in range(len(corr_loc)):
        for side in range(2):
            s = slots[g, side]
            out[s] = q_star(out[s], float(p_II[g]))
    return out


def structure(
    m: DemMap, model: str, p_II: npt.NDArray[np.float64]
) -> tuple[Ladder, npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """
    Pick the structure the stage's later steps run on.

    Args:
        m: The DEM map.
        model: The loss model, "ladder" or "linear".
        p_II: `[n_pair]`: the pairs' probabilities.

    Returns:
        `(ladder, corr_loc, p_II)`: the map's own for the ladder model; for the
        linear one an empty ladder and no pairs.

    """
    if model == "ladder":
        return m.ladder, m.corr_loc, p_II
    empty_ladder = Ladder.empty(len(m.locations.loc_meas))
    return empty_ladder, np.zeros((0, 2), np.int32), np.zeros(0)
