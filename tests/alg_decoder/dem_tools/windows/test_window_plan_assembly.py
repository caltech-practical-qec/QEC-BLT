"""
A full-shot decoder of a lossless circuit (`problem.full_shot_problem`) decodes
the DEM tools' context of that circuit, whose mechanisms are stim's DEM of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import stim


def _stim_mechanisms(circuit: stim.Circuit) -> dict[tuple[tuple[int, ...], ...], float]:
    """
    Stim's DEM of `circuit`, one probability per distinct (detectors,
    observables) set, duplicates merged as independent mechanisms.
    """
    out: dict[tuple[tuple[int, ...], ...], float] = {}
    for ins in circuit.detector_error_model().flattened():
        if ins.type != "error":
            continue
        dets = tuple(
            sorted(t.val for t in ins.targets_copy() if t.is_relative_detector_id())
        )
        obs = tuple(
            sorted(t.val for t in ins.targets_copy() if t.is_logical_observable_id())
        )
        p, q = ins.args_copy()[0], out.get((dets, obs), 0.0)
        out[(dets, obs)] = p * (1 - q) + q * (1 - p)
    return out


def test_a_full_lossless_circuit_decodes_on_its_dem() -> None:
    """
    A lossless gross r3 full-shot DEM has no loss block and matches stim's DEM.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from problems import full_shot_context, lossless_noise

    from alg_decoder import problem

    context = full_shot_context(
        "gross_144_12_12",
        rounds=3,
        gadget="standard",
        period=None,
        noise_params=lossless_noise(1e-3),
    )
    got = dem = problem.full_shot_problem(context)
    assert dem.lost_readout is None and got.num_mech == got.num_mech_pauli
    H, L = got.H_csr.tocsc(), got.L_csr.tocsc()
    mine = {
        (
            tuple(H.indices[H.indptr[j] : H.indptr[j + 1]].tolist()),
            tuple(L.indices[L.indptr[j] : L.indptr[j + 1]].tolist()),
        ): float(dem.pauli_p[j])
        for j in range(got.num_mech)
    }
    want = _stim_mechanisms(context.circuit)
    assert len(mine) == got.num_mech and mine.keys() == want.keys()
    keys = list(want)
    np.testing.assert_allclose(
        [mine[k] for k in keys], [want[k] for k in keys], rtol=1e-9
    )
