"""
The lossless streams' DEM is the circuit's DEM: QEC-Atom's composed unit
structure (`compose_unit_structure`) equals `problem.circuit_dem` bit for bit in
H and L, mechanism order included, and in priors up to float rounding.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEP = 4e-3


@pytest.mark.parametrize(
    "rounds", [12, pytest.param(20, marks=pytest.mark.slow)], ids=["r12", "r20"]
)
def test_composed_problem_is_the_compiled_one(rounds: int) -> None:
    from problems import full_shot_context, lossless_noise, window_context
    from qec_atom.unit_structure.compose import compose_unit_structure

    from alg_decoder import problem

    kw: dict[str, Any] = dict(
        rounds=rounds, gadget="standard", period=None, noise_params=lossless_noise(DEP)
    )
    context = window_context("gross_144_12_12", **kw)
    H1, L1, p1 = compose_unit_structure(context.structure, rounds)
    dem = problem.circuit_dem(full_shot_context("gross_144_12_12", **kw).circuit)
    H2, L2, p2 = dem.H_csr, dem.L_csr, dem.pauli_p
    assert H1.shape == H2.shape and L1.shape == L2.shape
    assert (sp.csr_matrix(H1) != sp.csr_matrix(H2)).nnz == 0
    assert (sp.csr_matrix(L1) != sp.csr_matrix(L2)).nnz == 0
    np.testing.assert_allclose(np.asarray(p1), np.asarray(p2), rtol=1e-12, atol=0)
