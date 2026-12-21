"""
`alg_decoder.dem_tools.windows.unit_dems`: a DEM cut into its units' DEMs.

On the Steane memory: every mechanism and location lands in one unit and the
blocks rebuild the DEM; unit comparison ignores order but sees a probability.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
import stim

from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.map_to_context import map_to_context
from alg_decoder.dem_tools.windows.unit_dems import (
    UnitDem,
    differing_body_units,
    location_units,
    pauli_dem_text,
    unit_dems,
    unit_form,
)

#: The module's cut: the context, its unit detector boundaries, its units'
#: DEMs and each location's unit.
_Cut = tuple[DemContext, tuple[int, ...], list[UnitDem], npt.NDArray[np.int64]]


def _cuts(n: int, parts: int) -> tuple[int, ...]:
    return tuple(int(x) for x in np.linspace(0, n, parts + 1).round())


@pytest.fixture(scope="module")
def cut(steane_corr: stim.Circuit, steane_map: DemMap) -> _Cut:
    ctx = map_to_context(steane_map, steane_corr)
    dets = _cuts(ctx.num_detectors, 3)
    recs = _cuts(ctx.num_measurements, 3)
    loc_unit = location_units(steane_corr, steane_map.locations, dets)
    return ctx, dets, unit_dems(ctx, dets, recs, loc_unit), loc_unit


def _place(
    blocks: tuple[sp.csr_matrix, ...], cut_: tuple[int, ...], unit: int, n_rows: int
) -> sp.csr_matrix:
    """`blocks` (rows of units `unit`, `unit + 1`, ...) back on all rows."""
    out = sp.lil_matrix((n_rows, blocks[0].shape[1]), dtype=np.uint8)
    for i, b in enumerate(blocks):
        lo = cut_[unit + i]
        out[lo : lo + b.shape[0]] = b
    return out.tocsr()


def test_the_pauli_blocks_put_the_dem_back_together(cut: _Cut) -> None:
    ctx, dets, dems, _ = cut
    nP = ctx.num_mech_pauli
    owned = np.concatenate([d.pauli_mechs for d in dems])
    assert np.array_equal(np.sort(owned), np.arange(nP))  # each owned once
    H, L = ctx.H_csr.tocsc(), ctx.L_csr.tocsc()
    for d in dems:
        whole = _place(d.pauli_h, dets, d.unit, ctx.num_detectors)
        assert (whole != H[:, d.pauli_mechs]).nnz == 0
        assert (d.pauli_l != L[:, d.pauli_mechs]).nnz == 0
        assert np.array_equal(d.pauli_p, ctx.pauli_p[d.pauli_mechs])
        first = H[:, d.pauli_mechs].tocsr().nonzero()[0]
        assert first.size == 0 or first.min() >= dets[d.unit]


def test_each_location_and_its_edges_land_in_one_unit(cut: _Cut) -> None:
    ctx, dets, dems, loc_unit = cut
    nP = ctx.num_mech_pauli
    locs = np.concatenate([d.locs for d in dems])
    assert np.array_equal(np.sort(locs), np.arange(ctx.loc_meas.size))
    H = ctx.H_csr.tocsc()
    for d in dems:
        assert (loc_unit[d.locs] == d.unit).all()
        for i, loc in enumerate(d.locs):
            e = slice(d.loc_edge_ptr[i], d.loc_edge_ptr[i + 1])
            ref = slice(ctx.loc_mech_start[loc], ctx.loc_mech_end[loc])
            assert np.array_equal(d.loss_mechs[d.edge_mech[e]], ctx.mech_of_edge[ref])
            assert np.array_equal(d.edge_p[e], ctx.edge_probs[ref])
        if d.loss_mechs.size:
            whole = _place(d.loss_h, dets, d.unit, ctx.num_detectors)
            assert (whole != H[:, nP + d.loss_mechs]).nnz == 0


def test_a_slot_belongs_to_the_unit_of_the_next_detector() -> None:
    c = stim.Circuit("""
        I_ERROR(0.1) 0
        M 0
        DETECTOR rec[-1]
        I_ERROR(0.1) 0
        M 0
        DETECTOR rec[-1]
        I_ERROR(0.1) 0
        M 0
    """)
    locs = SimpleNamespace(loc_layer=np.array([0, 1, 2]))
    # units: detector 0, then detector 1; the last slot follows every detector
    assert location_units(c, locs, (0, 1, 2)).tolist() == [0, 1, 1]


def test_units_that_miss_detectors_are_refused(cut: _Cut) -> None:
    ctx, dets, _, loc_unit = cut
    with pytest.raises(ValueError, match="units cover"):
        unit_dems(
            ctx, dets[:-1] + (dets[-1] - 1,), _cuts(ctx.num_measurements, 3), loc_unit
        )


def test_a_units_form_ignores_order_and_sees_a_probability(cut: _Cut) -> None:
    _, _, dems, _ = cut
    d = dems[1]
    perm = np.random.default_rng(0).permutation(d.pauli_mechs.size)
    shuffled = replace(
        d,
        pauli_mechs=d.pauli_mechs[perm],
        pauli_h=tuple(b[:, perm] for b in d.pauli_h),
        pauli_l=d.pauli_l[:, perm],
        pauli_p=d.pauli_p[perm],
    )
    assert unit_form(shuffled) == unit_form(d)
    body = [dems[0], d, replace(d, unit=2), shuffled, dems[-1]]
    assert differing_body_units(body) == []
    p = d.pauli_p.copy()
    p[0] *= 1.5
    body[2] = replace(d, unit=2, pauli_p=p)
    assert differing_body_units(body) == [2]


def test_the_pauli_text_is_a_stim_dem(cut: _Cut) -> None:
    _, _, dems, _ = cut
    for d in dems:
        dem = stim.DetectorErrorModel(pauli_dem_text(d))
        assert dem.num_errors == d.pauli_mechs.size
        assert dem.num_detectors <= sum(b.shape[0] for b in d.pauli_h)
