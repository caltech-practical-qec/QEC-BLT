"""
`map_to_context.assemble`: the graph is the non-zero Pauli mechanisms then the
loss mechanisms; the map's ladder is copied unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from alg_decoder.dem_tools.map_to_context import lossless_context
from alg_decoder.dem_tools.map_to_context.assemble import (
    FROM_LADDER,
    FROM_LOCATIONS,
    FROM_LOSS_MECHANISMS,
)

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def test_graph_and_priors(steane_map: DemMap) -> None:
    m = steane_map
    p = m.noise.p_pauli.copy()
    p[: m.pauli.ch_comp_ptr[40]] = 0.0  # the first 40 channels switched off
    c = m.context(p_pauli=p)
    full = m.context()
    assert c.num_mech_pauli < full.num_mech_pauli  # zero-strength mechanisms gone
    assert (
        c.num_mech_loss
        == m.loss_mechanisms.H_loss.shape[1]
        == len(c.mech_meas)
        == len(c.cond_llr)
    )
    assert len(c.pauli_p) == len(c.pauli_llr) == c.num_mech_pauli
    for part, names in (
        (m.locations, FROM_LOCATIONS),
        (m.loss_mechanisms, FROM_LOSS_MECHANISMS),
        (m.ladder, FROM_LADDER),
    ):
        assert all(np.array_equal(getattr(c, k), getattr(part, k)) for k in names)


def test_a_bare_dem_through_the_same_assembly() -> None:
    H = np.array([[1, 1, 0], [0, 1, 1]])
    c = lossless_context(H, np.array([[1, 0, 0]]), [0.1, 0.2, 0.3])
    assert c.num_mech == c.num_mech_pauli == 3 and c.num_mech_loss == 0
    assert len(c.wire_meas) == len(c.corr_loc) == 0 and c.memory_structured
