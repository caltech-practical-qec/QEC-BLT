"""
`erased_readouts` on a committed QEC-Atom memory: it is the detectors' span,
checked against the same GF(2) row reduction as the hand circuits
(`test_erased_readouts.py`), and no other data readout is erased.
"""

from __future__ import annotations

import numpy as np
import stim
from test_erased_readouts import _determined

from alg_decoder.dem_tools.circuit_to_map.circuit import read
from alg_decoder.dem_tools.circuit_to_map.loss_dems import erased_readouts


def test_a_memory_erases_exactly_its_determined_readouts() -> None:
    """
    gross144 r04, one-bit every 2 rounds: `erased_readouts` is the detectors' span.

    No other data readout is erased, including the final Z-memory data readout
    (only its checks' parities are determined).
    """
    from window_layouts import N_DATA

    path = (
        "tests/data/dems/gross144_z_r04_onebit2_dep0.001_ls0.0005_l20.001_c0.5_li0.0001"
        "/noisy_circuit.stim"
    )
    flat = read(stim.Circuit.from_file(path))
    erased = erased_readouts(flat)
    assert erased == _determined(flat)
    assert erased, "a Z memory's Z-check readouts are determined"

    # every measurement's atom, on the raw circuit (data atoms are 0..n_data - 1)
    atom_list: list[int] = []
    for ins in stim.Circuit.from_file(path).flattened():
        if stim.gate_data(ins.name).produces_measurements:
            atom_list += [t.value for t in ins.targets_copy()]
    atoms = np.asarray(atom_list)
    data = set(np.flatnonzero(atoms < N_DATA["onebit"]).tolist())
    assert data and data - erased, "the test is vacuous: every data readout pinned"
    final = set(range(len(atoms) - 144, len(atoms)))
    assert final <= data and not final & erased
