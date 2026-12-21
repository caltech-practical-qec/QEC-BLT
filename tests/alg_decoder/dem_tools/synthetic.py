"""
A one-wire DEM from hand-written per-location loss DEMs, built through the real
`loss_mechanisms`, `ladder` and `context_from_priors`: the cases no small memory
circuit gives (a set at one position, two commons on one t node). The Pauli part
is one mechanism per detector at 1e-3.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.circuit_to_map.circuit import Noise
from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
from alg_decoder.dem_tools.circuit_to_map.ladder import ladder
from alg_decoder.dem_tools.circuit_to_map.locations import Locations
from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import loss_mechanisms
from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap
from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.map_to_context import context_from_priors
from alg_decoder.dem_tools.map_to_context.priors import (
    LocationPriors,
    shares,
)

#: One loss DEM row: an error's (detectors, observables) and its probability.
_Row = tuple[tuple[tuple[int, ...], tuple[int, ...]], float]


def wire_context(
    per_pos: Sequence[Sequence[Any]],
    prior: npt.ArrayLike | None = None,
    corr: Sequence[tuple[int, int, float]] = (),
) -> tuple[DemMap, DemContext]:
    """
    Build the map and context of one wire (measurement 0).

    Args:
        per_pos: Per location, the detectors a loss there flips: each a
            detector (its own error at p = 0.5) or `(detector, p)`.
        prior: The location priors; None for 1e-3 each.
        corr: The correlated pairs, each `(location, location, p3)`.

    Returns:
        `(map, DemContext)`.

    """
    n = len(per_pos)
    rows: list[list[_Row]] = [
        [
            (((cast(int, d),), ()), 0.5) if np.isscalar(d) else (((d[0],), ()), d[1])
            for d in ds
        ]
        for ds in per_pos
    ]
    n_det = 1 + max(
        (cast(int, d) if np.isscalar(d) else d[0]) for ds in per_pos for d in ds
    )
    locs = Locations.empty()._replace(  # one wire (measurement 0), n locations
        meas_qubit=np.zeros(1, np.int32),
        loc_meas=np.zeros(n, np.int64),
        loc_qubit=np.zeros(n, np.int32),
        loc_layer=np.arange(n, dtype=np.int32),
        num_measurements=1,
    )
    loss_mechs = loss_mechanisms(locs, rows, n_det, 1)
    m = DemMap(
        meta={"structure_hash": "", "lost_readout": "zeroed", "commute": True},
        pauli=PauliMap.of_graph(
            sp.csc_matrix(np.eye(n_det, dtype=np.uint8)),
            sp.csc_matrix((1, n_det), dtype=np.uint8),
        ),
        locations=locs,
        loss_mechanisms=loss_mechs,
        ladder=ladder(locs, loss_mechs),
        corr_loc=np.asarray([c[:2] for c in corr], np.int32).reshape(-1, 2),
        erased=np.zeros(0, np.int64),
        noise=Noise.empty(),
    )
    pri = (
        np.full(n, 1e-3, np.float32) if prior is None else np.asarray(prior, np.float32)
    )
    loc = LocationPriors(
        hazard=pri.astype(np.float64), prior=pri, share=shares(locs, pri)
    )
    p3 = np.asarray([c[2] for c in corr], np.float64)
    p_P = np.full(n_det, 1e-3)
    return m, context_from_priors(m, p_P, loc, p3)
