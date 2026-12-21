"""
Locate the correlated-loss (`II_ERROR`) pairs.

Each pair, in the order of `p_II`, is attached to the locations of its two
atoms' `I_ERROR` slots right before it; the pair factor uses those locations'
hazards (`map_to_context.pairs`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.circuit_to_map.circuit import (
    ContextBuildError,
    pair_sites,
)

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.locations import Locations


def correlated(flat: stim.Circuit, locs: Locations) -> npt.NDArray[np.int32]:
    """
    Locate every `II_ERROR` pair: `corr_loc`.

    Args:
        flat: Flattened circuit, SWAPs relabeled.
        locs: Its locations.

    Returns:
        int32 `[n_pairs, 2]`: per pair in circuit order, the two atoms'
        locations.

    Raises:
        ContextBuildError: If an atom of a pair is never measured after the
            gate: its loss is unheralded and has no location. Supporting such
            circuits would require merging the pair into the heralded
            partner's hazard.

    """
    # a pair with no layer (None) finds no slot
    location_of_slot: dict[tuple[int, int | None], int] = {
        (int(q), int(layer)): int(loc)
        for q, layer, loc in zip(locs.target_qubit, locs.target_layer, locs.target_loc)
    }
    out = []
    for a, b, layer, _ in pair_sites(flat):
        loc_a = location_of_slot.get((a, layer), -1)
        loc_b = location_of_slot.get((b, layer), -1)
        if loc_a < 0 or loc_b < 0:
            unheralded = [q for q, loc in ((a, loc_a), (b, loc_b)) if loc < 0]
            raise ContextBuildError(
                f"II_ERROR pair ({a}, {b}) at I_ERROR layer {layer}: atom(s) "
                f"{unheralded} are never measured after the gate, so their loss "
                "there is unheralded and has no location to attach the pair to"
            )
        out.append((loc_a, loc_b))
    return np.asarray(out, np.int32).reshape(-1, 2)
