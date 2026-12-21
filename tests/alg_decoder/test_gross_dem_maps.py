"""
The DEM maps of the circuits the paper decodes: QEC-Atom's gross
[[144,12,12]] memories with one-bit teleportation every 4, both bases, as
12-round full shots and as the stream templates the window adapter decodes
through (`window_layouts.PAPER_STREAM_TEMPLATE`), each through the DEM map cache.

- Every loss slot's stim DEM is what the map's ladder fires
  (`dem_tools.cross_check.cross_check_stim`): every slot of the full shots,
  sampled slots of each template.
- The full shots' tables are their definitions (`dem_tables`): every
  correlated pair's 3x3 factor is the exact joint over the independent
  model; every pair end's cell share is its location's prior over its
  cell's, and F~ carries those shares; every member's probability is its
  cell over its round's mass, the pre cell counted with a chain's first
  round.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import stim
from problems import full_shot_context, window_context
from window_layouts import PAPER_STREAM_TEMPLATE as PAPER

#: Template slots the cross-check samples
TEMPLATE_SLOTS = 6000


def _circuit(basis: Literal["X", "Z"], kind: str) -> stim.Circuit:
    """The 12-round full shot, or the stream template, of the gross memory."""
    if kind == "full_shot":
        return full_shot_context("gross_144_12_12", rounds=12, basis=basis).circuit
    from qec_atom.data.stream_shots import stream_circuit

    from alg_decoder import problem

    rounds = PAPER.stream_rounds[0]
    stream = window_context("gross_144_12_12", rounds=rounds, basis=basis)
    t = problem.template_rounds(stream.structure, rounds, PAPER.commit, PAPER.buffer)
    assert t == PAPER.rounds
    return stream_circuit(stream.with_rounds(t))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["full_shot", "template"])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_every_loss_slot_fires_what_the_ladder_says(
    basis: Literal["X", "Z"], kind: str
) -> None:
    from alg_decoder import problem
    from alg_decoder.dem_tools.cross_check import cross_check_stim

    circuit = _circuit(basis, kind)
    m, dem = problem.dem_map(circuit), problem.circuit_dem(circuit)
    if kind == "full_shot":
        bad = cross_check_stim(
            m, dem, circuit, slots=range(len(m.locations.target_loc))
        )
    else:
        bad = cross_check_stim(m, dem, circuit, n_samples=TEMPLATE_SLOTS, seed=11)
    assert bad == 0


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_the_full_shots_tables_are_their_definitions(basis: Literal["X", "Z"]) -> None:
    sys.path.append(str(Path(__file__).resolve().parent / "dem_tools"))
    from dem_tables import (
        cell_shares,
        exact_pair_factor,
        member_probabilities,
        pair_cell_factor,
    )

    from alg_decoder import problem

    c = problem.circuit_dem(_circuit(basis, "full_shot"))
    assert len(c.corr_loc) and (c.corr_p3 > 0).all()
    for g, (a, b) in enumerate(c.corr_loc):
        want = exact_pair_factor(c.loc_hazard[a], c.loc_hazard[b], c.corr_p3[g])
        np.testing.assert_allclose(
            c.corr_logF[g], want, rtol=1e-9, atol=1e-15, err_msg=f"pair {g}"
        )
    shares = cell_shares(c)[c.corr_loc]
    np.testing.assert_allclose(c.corr_frac, shares, rtol=1e-6)
    assert (shares < 1).any()
    for g in np.flatnonzero((shares < 1).any(axis=1)):
        np.testing.assert_allclose(
            c.corr_logF_cell[g],
            pair_cell_factor(c.corr_logF[g], *shares[g]),
            rtol=1e-6,
            atol=1e-9,
            err_msg=f"pair {g}",
        )
    np.testing.assert_allclose(c.member_p, member_probabilities(c), rtol=1e-6)
    chains = np.diff(c.round_ptr) >= 2
    assert (chains & (c.wire_pre_prior > 0)).any(), "no chain has a pre cell"
