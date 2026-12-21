"""
The default loss DEM erases a lost readout exactly when the detectors determine
it (a parity of detectors equals it); erasing any other would discard
information. Checked on `erased_readouts` against a GF(2) row reduction, and on
the map built from a hand circuit.
"""

from __future__ import annotations

import numpy as np
import stim

from alg_decoder.dem_tools.circuit_to_map.loss_dems import erased_readouts

#: m0 a detector reads alone; m1 and m2 only as their parity; m1 in the
#: observable as well.
HAND = """
    R 0 1 2
    I_ERROR(0.01) 0 1 2
    M 0 1 2
    DETECTOR rec[-3]
    DETECTOR rec[-2] rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-2]
"""


def _determined(flat: stim.Circuit) -> set[int]:
    """
    The measurements in the span of the detectors' measurement parities, by a
    dense GF(2) row reduction (not `erased_readouts`'s echelon table): in the
    reduced form, e_m is in the row space exactly when some row is e_m.
    """
    rows, n_meas = [], 0
    for ins in flat:
        if ins.name == "DETECTOR":
            rows.append([n_meas + t.value for t in ins.targets_copy()])
        elif stim.gate_data(ins.name).produces_measurements:
            n_meas += len(ins.target_groups())
    A = np.zeros((len(rows), n_meas), dtype=bool)
    for i, r in enumerate(rows):
        for m in r:
            A[i, m] ^= True
    pivot_row = 0
    for col in range(n_meas):
        hit = np.flatnonzero(A[pivot_row:, col])
        if not hit.size:
            continue
        r = pivot_row + hit[0]
        A[[pivot_row, r]] = A[[r, pivot_row]]
        others = np.flatnonzero(A[:, col])
        others = others[others != pivot_row]
        A[others] ^= A[pivot_row]
        pivot_row += 1
        if pivot_row == A.shape[0]:
            break
    return {int(np.flatnonzero(row)[0]) for row in A if row.sum() == 1}


def test_only_a_readout_the_detectors_pin_is_erased() -> None:
    flat = stim.Circuit(HAND).flattened()
    assert erased_readouts(flat) == {0} == _determined(flat)
    # a second detector on m2 alone pins m1 too: a span, not a list of names
    both = stim.Circuit(HAND + "DETECTOR rec[-1]").flattened()
    assert erased_readouts(both) == {0, 1, 2} == _determined(both)


def test_the_map_erases_the_determined_readout_only() -> None:
    """
    Under "erase_determined" atom 0's loss is a gauge coin on detector 0.

    Atoms 1 and 2 read 0 lost as unlost, so their losses flip nothing; "zeroed"
    erases nothing.
    """
    from alg_decoder.dem_tools import build_map
    from alg_decoder.dem_tools.context import KIND_GAUGE

    c = stim.Circuit(HAND)
    m = build_map(c, lost_readout="erase_determined", n_workers=1)
    assert m.erased.tolist() == [0]
    ctx = m.context()
    H, L = ctx.H_csr.tocsc(), ctx.L_csr.tocsc()
    by_meas: dict[int, list[int]] = {}
    for loc, meas in enumerate(ctx.loc_meas):
        edges = range(ctx.loc_mech_start[loc], ctx.loc_mech_end[loc])
        cols = sorted({int(ctx.mech_of_edge[e]) for e in edges})
        by_meas.setdefault(int(meas), []).extend(cols)
    (col,) = by_meas[0]
    n_P = ctx.num_mech_pauli
    assert H.indices[H.indptr[n_P + col] : H.indptr[n_P + col + 1]].tolist() == [0]
    assert L.indptr[n_P + col + 1] == L.indptr[n_P + col]
    assert ctx.mech_kind[col] == KIND_GAUGE
    assert not by_meas.get(1) and not by_meas.get(2)

    z = build_map(c, lost_readout="zeroed", n_workers=1)
    assert z.erased.size == 0 and z.context().num_mech_loss == 0
