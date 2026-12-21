"""
`loss_mechanisms`: a wire's locations share one mechanism per signature; within
one location same-signature rows XOR.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from alg_decoder.dem_tools.circuit_to_map.locations import Locations
from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import loss_mechanisms

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.loss_dems import Row, Signature

#: Two signatures: (detectors, observables).
A: Signature = ((1,), ())
B: Signature = ((2,), (0,))


def test_loss_mechanisms_and_edges() -> None:
    locs = Locations.empty()._replace(loc_meas=np.array([0, 0, 1]))
    rows: list[list[Row]] = [[(A, 0.5), (B, 0.1), (B, 0.2)], [(A, 0.5)], [(A, 0.5)]]
    c = loss_mechanisms(locs, rows, n_det=3, n_obs=1)
    assert list(c.mech_meas) == [0, 0, 1]  # A is wire 0's and wire 1's own
    assert list(c.mech_of_edge) == [0, 1, 0, 2]
    np.testing.assert_allclose(c.edge_probs[1], 0.1 * 0.8 + 0.2 * 0.9)
    assert list(c.H_loss.indices) == [1, 2, 1] and list(c.L_loss.indices) == [0]
