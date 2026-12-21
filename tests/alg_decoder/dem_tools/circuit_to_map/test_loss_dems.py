"""`loss_dems`: one loss DEM per location, noise-independent."""

from __future__ import annotations

import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import read
from alg_decoder.dem_tools.circuit_to_map.locations import locations
from alg_decoder.dem_tools.circuit_to_map.loss_dems import loss_dems
from alg_decoder.dem_tools.context import GAUGE_P as GAUGE


def test_every_mechanism_is_a_gauge_or_near_certain(steane_corr: stim.Circuit) -> None:
    flat = read(steane_corr)
    rows, erased = loss_dems(flat, locations(flat), n_workers=1)
    ps = {p for r in rows for _, p in r}
    assert GAUGE in ps and ps <= {GAUGE, float(__import__("numpy").float32(1 - 1e-6))}
    assert len(erased)  # the X checks' readouts are parities of detectors


def test_zeroed_erases_nothing(steane_corr: stim.Circuit) -> None:
    flat = read(steane_corr)
    _, erased = loss_dems(flat, locations(flat), "zeroed", n_workers=1)
    assert len(erased) == 0


def test_a_y_measurement_heralds_loss_as_x_and_z_do() -> None:
    """
    MY heals a loss: zeroed gives no mechanism, erased a gauge coin.

    The stim cross-check agrees on every slot.
    """
    from alg_decoder.dem_tools import build_map
    from alg_decoder.dem_tools.context import KIND_GAUGE
    from alg_decoder.dem_tools.cross_check import cross_check_stim

    c = stim.Circuit(
        "RY 0 1\nI_ERROR(0.01) 0 1\nCY 0 1\nI_ERROR(0.01) 0 1\n"
        "MY 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    )
    m = build_map(c, lost_readout="erase_determined", n_workers=1)
    ctx = m.context()
    assert ctx.num_mech_loss > 0 and (ctx.mech_kind == KIND_GAUGE).all()
    assert cross_check_stim(m, ctx, c, slots=range(len(m.locations.target_loc))) == 0
    z = build_map(c, lost_readout="zeroed", n_workers=1)
    assert (
        cross_check_stim(z, z.context(), c, slots=range(len(z.locations.target_loc)))
        == 0
    )


def test_the_splice_resets_a_y_readout_in_y_or_in_a_conjugate_basis() -> None:
    """
    Before an MY, a lost atom is reset with RY (zeroed: reads 0) or with
    R (erased: Z eigenstates read as a coin in Y).
    """
    from alg_decoder.dem_tools.circuit_to_map.circuit import read
    from alg_decoder.dem_tools.circuit_to_map.splice import Splicer

    c = read(stim.Circuit("RY 0\nI_ERROR(0.01) 0\nMY 0\nDETECTOR rec[-1]"))
    resets = [
        [
            (i.name, len(i.targets_copy()))
            for i in Splicer(c).build(0, 0, zero)
            if i.name.startswith("R")
        ]
        for zero in (True, False)
    ]
    # stim fuses the spliced RY into the circuit's own RY: one instruction,
    # two targets
    assert resets == [[("RY", 2)], [("RY", 1), ("R", 1)]]


#: A zero-reference circuit with one loss that moves the reference: atom 0,
#: lost between two CXs onto atom 1, skips the second, so atom 1 reads 1.
#: Detector 0 is M0 alone (erased under "erase_determined"), detector 1 is
#: M1 ^ M2, the observable M1.
REFERENCE_MOVING = """
R 0 1 2
X 0
CX 0 1
I_ERROR(0.01) 0
CX 0 1
X 0
X_ERROR(0.001) 1 2
M 0 1 2
DETECTOR rec[-3]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""


def test_a_loss_that_moves_the_reference_is_a_baseline_mechanism() -> None:
    """
    The reference's shift (det 1, obs 0) at p = 1 is a BASELINE mechanism.

    Erased, atom 0's own readout adds a gauge mechanism on detector 0.
    """
    import numpy as np

    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map as build_map
    from alg_decoder.dem_tools.context import KIND_BASELINE, KIND_GAUGE

    c = stim.Circuit(REFERENCE_MOVING)
    assert not any(c.reference_sample())
    shift = (((1,), (0,)), 1.0)
    for model, rows_want, kinds in (
        ("zeroed", [shift], [KIND_BASELINE]),
        ("erase_determined", [shift, (((0,), ()), GAUGE)], [KIND_BASELINE, KIND_GAUGE]),
    ):
        flat = read(c)
        rows, erased = loss_dems(flat, locations(flat), model, n_workers=1)
        assert rows == [rows_want], model
        assert erased.tolist() == ([0] if model == "erase_determined" else [])
        ctx = build_map(c, lost_readout=model, n_workers=1).context()
        n_P = ctx.num_mech_pauli
        H, L = ctx.H_csr.toarray()[:, n_P:], ctx.L_csr.toarray()[:, n_P:]
        cols = [
            (tuple(np.flatnonzero(H[:, j])), tuple(np.flatnonzero(L[:, j])))
            for j in range(H.shape[1])
        ]
        assert cols == [s for s, _ in rows_want], model
        assert ctx.mech_kind.tolist() == kinds, model


def test_a_twin_is_alike_in_the_observables_too() -> None:
    """
    Of the two Pauli mechanisms on detector 1, only atom 1's readout flip is the
    shift's twin; atom 2's flips no observable.
    """
    import numpy as np

    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map as build_map

    ctx = build_map(
        stim.Circuit(REFERENCE_MOVING), lost_readout="zeroed", n_workers=1
    ).context()
    n_P = ctx.num_mech_pauli
    H, L = ctx.H_csr.toarray(), ctx.L_csr.toarray()
    sig = {
        j: (tuple(np.flatnonzero(H[:, j])), tuple(np.flatnonzero(L[:, j])))
        for j in range(ctx.num_mech)
    }
    alike_h = sorted(j for j in range(n_P) if sig[j][0] == sig[n_P][0])
    twin = [j for j in alike_h if sig[j][1] == sig[n_P][1]]
    assert len(alike_h) == 2 and len(twin) == 1
    assert np.asarray(ctx.twin_pairs).tolist() == [[twin[0], n_P]]
