"""
Window layout: checked against its circuit, tiled with no gap or overlap, and
the loss structure kept. Synthetic tests pin `UnitLayout`, `windows_of` and the
partition checks; circuit tests use two committed DEMs (gross144 r04 one-bit
every 2 rounds, r12 Knill every 4) with windows given by hand over their units.
Their counts are measured, so they fail if `qec_atom` changes the circuit.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from window_layouts import (
    dem_dir,
    dem_n_data,
    dem_of,
    layout_over_units,
    loss_point,
)

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.windows import graphs as W
from alg_decoder.dem_tools.windows.layout import UnitLayout
from alg_decoder.dem_tools.windows.plan import LOSS_BASE_LLR

#: A circuit's measurement bookkeeping (`geom`): its path, measurement count,
#: seams, each detector's latest measurement and its ladders' measurements.
Geom = dict[str, Any]

ONEBIT2 = dem_dir(loss_point(4, 2))
KNILL4 = dem_dir(loss_point(12, gadget="knill"))


# Synthetic: the layout, windows_of and the partition checks.


def test_windowspec_rejects_a_buffer_before_the_commit_region() -> None:
    # a buffer before the commit region belongs to the parallel-window scheme
    with pytest.raises(ValueError, match="parallel-window"):
        W.WindowSpan(0, commit=(10, 20), window=(5, 20), kind="body")


def test_windowspec_rejects_an_empty_commit_region() -> None:
    with pytest.raises(ValueError, match="empty commit"):
        W.WindowSpan(0, commit=(10, 10), window=(10, 20), kind="body")


#: Five units of 100 measurements each, two detectors per unit whose latest
#: measurements lie in it: what `windows_of` checks a layout against.
SEAMS = [100, 200, 300, 400, 500]
DET_MAX = np.repeat(np.asarray(SEAMS) - 1, 2)
UNIT_MEAS = (0, *SEAMS)
DETECTORS = (0, 2, 4, 6, 8, 10)


def _windows(
    windows: tuple[tuple[int, int, int], ...], **kw: Any
) -> list[W.WindowSpan]:
    layout = UnitLayout(UNIT_MEAS, DETECTORS, windows, 1, 1, 1)
    args: dict[str, Any] = dict(seams=SEAMS, det_max=DET_MAX, n_meas=500) | kw
    return W.windows_of(layout, **args)


def test_windows_of_maps_units_to_measurements_and_labels_by_position() -> None:
    # QEC-Atom's c1/b1 layout of five units: PROLOGUE, two BODY, EPILOGUE
    ws = _windows(((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 5, 5)))
    assert [w.commit for w in ws] == [(0, 100), (100, 200), (200, 300), (300, 500)]
    assert [w.window for w in ws] == [(0, 200), (100, 300), (200, 400), (300, 500)]
    assert [w.kind for w in ws] == ["prologue", "body", "body", "epilogue"]
    W.assert_commit_regions_tile(ws, 500)
    one = _windows(((0, 5, 5),))  # the whole circuit: the identity anchor
    assert [(w.commit, w.window, w.kind) for w in one] == [
        ((0, 500), (0, 500), "epilogue")
    ]


def test_windows_of_refuses_a_unit_boundary_off_a_seam() -> None:
    """
    A window edge inside a unit would cut a loss ladder off from its own
    closing measurement: the layout is refused, not decoded.
    """
    with pytest.raises(ValueError, match=r"measurements \[300\] are not seams"):
        _windows(((0, 1, 2), (1, 5, 5)), seams=[100, 200, 400, 500])


def test_a_lossless_layout_need_not_cut_at_seams() -> None:
    """
    `seams=None`: no ladder to keep whole, so a unit boundary anywhere
    (a lossless memory's units are its rounds; it has no seams).
    """
    ws = _windows(((0, 1, 2), (1, 5, 5)), seams=None)
    assert [w.commit for w in ws] == [(0, 100), (100, 500)]


def test_windows_of_refuses_a_detector_in_another_unit_than_its_measurement() -> None:
    """
    The plan gives a detector to the window holding its latest measurement; a
    unit whose detector range says otherwise would slice it to another window.
    """
    late = DET_MAX.copy()
    late[3] = 250  # unit 1's second detector, read at a unit-2 measurement
    with pytest.raises(
        ValueError, match="detector 3 \\(unit 1, latest measurement 250"
    ):
        _windows(((0, 1, 2), (1, 5, 5)), det_max=late)


def test_windows_of_refuses_another_circuit() -> None:
    with pytest.raises(ValueError, match="hold 500 measurements and 10 detectors"):
        _windows(((0, 5, 5),), n_meas=600)
    with pytest.raises(ValueError, match="hold 500 measurements and 10 detectors"):
        _windows(((0, 5, 5),), det_max=DET_MAX[:-1])


@pytest.mark.parametrize(
    "unit_meas, detectors, windows, match",
    [
        ((0, 100), (0, 2, 4), ((0, 1, 1),), "one more of each"),
        ((0, 100, 100), (0, 2, 4), ((0, 2, 2),), "rise strictly"),
        ((5, 100), (0, 2), ((0, 1, 1),), "rise strictly"),
        ((0, 100, 200), (0, 4, 2), ((0, 2, 2),), "must rise from 0"),
        (UNIT_MEAS, DETECTORS, (), "no windows"),
        (UNIT_MEAS, DETECTORS, ((0, 1, 2), (2, 5, 5)), "window 1"),  # a gap
        (UNIT_MEAS, DETECTORS, ((0, 2, 2), (1, 5, 5)), "window 1"),  # an overlap
        (UNIT_MEAS, DETECTORS, ((0, 0, 2), (0, 5, 5)), "window 0"),  # empty commit
        (UNIT_MEAS, DETECTORS, ((0, 2, 1), (2, 5, 5)), "window 0"),  # ends early
        (UNIT_MEAS, DETECTORS, ((0, 1, 6), (1, 5, 5)), "window 0"),  # past the end
        (UNIT_MEAS, DETECTORS, ((0, 1, 2), (1, 4, 5)), "end at unit 4 of 5"),
    ],
)
def test_unit_layout_refuses(
    unit_meas: tuple[int, ...],
    detectors: tuple[int, ...],
    windows: tuple[tuple[int, int, int], ...],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        UnitLayout(unit_meas, detectors, windows, 1, 1, 1)


def test_unit_layout_refuses_window_sizes_that_cannot_be() -> None:
    with pytest.raises(ValueError, match="commit_units=0"):
        UnitLayout(UNIT_MEAS, DETECTORS, ((0, 5, 5),), 0, 1, 1)
    with pytest.raises(ValueError, match="buffer_units=-1"):
        UnitLayout(UNIT_MEAS, DETECTORS, ((0, 5, 5),), 1, -1, 1)


def test_commit_regions_tile_catches_a_gap_and_an_overlap() -> None:
    first = W.WindowSpan(0, (0, 100), (0, 100), "prologue")
    good = [first, W.WindowSpan(1, (100, 200), (100, 200), "epilogue")]
    W.assert_commit_regions_tile(good, 200)
    gap = [first, W.WindowSpan(1, (150, 200), (150, 200), "epilogue")]
    with pytest.raises(ValueError, match="gap of 50"):
        W.assert_commit_regions_tile(gap, 200)
    over = [first, W.WindowSpan(1, (50, 200), (50, 200), "epilogue")]
    with pytest.raises(ValueError, match="overlap of 50"):
        W.assert_commit_regions_tile(over, 200)
    with pytest.raises(ValueError, match="end at measurement 200"):
        W.assert_commit_regions_tile(good, 999)


# Real circuits.


#: The two committed circuits' DEM directories.
DIRS = {"onebit2": ONEBIT2, "knill4": KNILL4}


@pytest.fixture(scope="module")
def ctxs() -> dict[str, DemContext]:
    """Each DEM's context (the ladders' `lad_meas` below are its)."""
    return {name: dem_of(d) for name, d in DIRS.items()}


@pytest.fixture(scope="module")
def geom(ctxs: dict[str, DemContext]) -> dict[str, Geom]:
    """Parse each circuit once; these files are large."""
    from alg_decoder.dem_tools import circuit_meas as R

    out = {}
    for name, d in DIRS.items():
        p = f"{d}/noisy_circuit.stim"
        flat = R.flat_circuit(p)
        out[name] = dict(
            path=p,
            n_meas=R.n_measurements(flat),
            seams=R.seam_meas(flat, dem_n_data(d)),
            det_max=R.detector_max_meas(flat),
            # the measurements of the wires of two or more rounds (ladders)
            lad_meas=np.asarray(ctxs[name].wire_meas)[
                np.diff(ctxs[name].round_ptr) >= 2
            ],
        )
    return out


@pytest.mark.parametrize(
    "name, n_meas, n_det, n_lad, seams",
    [
        ("knill4", 2736, 1728, 864, [864, 1728, 2592, 2736]),
        ("onebit2", 1008, 576, 288, [432, 864, 1008]),
    ],
)
def test_circuit_shape(
    geom: dict[str, Geom],
    name: str,
    n_meas: int,
    n_det: int,
    n_lad: int,
    seams: list[int],
) -> None:
    g = geom[name]
    assert g["n_meas"] == n_meas
    assert g["det_max"].size == n_det
    assert g["lad_meas"].size == n_lad
    assert g["seams"] == seams
    # one seam per data measurement, and the ladders closed at each sum to
    # the total: 288 at each teleportation of knill4, 144 of onebit2, and none
    # at the final readout, whose wires are one-round groups.
    per = [
        int(((g["lad_meas"] >= lo) & (g["lad_meas"] < hi)).sum())
        for lo, hi in zip([0] + seams[:-1], seams)
    ]
    assert sum(per) == n_lad and per[-1] == 0


#: Each circuit's windows at (commit, buffer), in units: knill4 has four
#: (c1/b1 is QEC-Atom's layout of r12), onebit2 three.
WINDOWS = {
    ("knill4", 1, 1): ((0, 1, 2), (1, 4, 4)),
    ("knill4", 1, 0): ((0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4)),
    ("onebit2", 1, 1): ((0, 1, 2), (1, 3, 3)),
    ("onebit2", 1, 0): ((0, 1, 1), (1, 2, 2), (2, 3, 3)),
}


def _plan_windows(g: Geom, name: str, commit: int, buffer: int) -> list[W.WindowSpan]:
    """
    The windows of `name` at (commit, buffer); `commit` = every unit is
    the whole circuit as one window.
    """
    n = len(g["seams"])
    triples = ((0, n, n),) if commit == n else WINDOWS[(name, commit, buffer)]
    layout = layout_over_units(
        g["seams"], g["det_max"], triples, commit=commit, buffer=buffer
    )
    return W.windows_of(
        layout, seams=g["seams"], det_max=g["det_max"], n_meas=g["n_meas"]
    )


@pytest.mark.parametrize("name", ["knill4", "onebit2"])
@pytest.mark.parametrize("commit,buf", [(1, 1), (1, 0)])
def test_windows_partition_detectors_and_ladders(
    geom: dict[str, Geom], name: str, commit: int, buf: int
) -> None:
    g = geom[name]
    ws = _plan_windows(g, name, commit, buf)
    W.assert_commit_regions_tile(ws, g["n_meas"])

    # every detector is committed by the window whose commit region holds its
    # latest measurement, every ladder by its closing measurement's
    bounds = np.asarray([w.commit[1] for w in ws])[:-1]
    lo, hi = (np.asarray([w.commit[i] for w in ws]) for i in (0, 1))
    for meas in (g["det_max"], g["lad_meas"]):
        owner = W.window_of(bounds, meas)
        assert np.all((lo[owner] <= meas) & (meas < hi[owner]))


@pytest.mark.parametrize("name", ["knill4", "onebit2"])
def test_a_single_window_owns_everything(geom: dict[str, Geom], name: str) -> None:
    """The identity configuration: one window, no windowing."""
    g = geom[name]
    ws = _plan_windows(g, name, len(g["seams"]), 0)
    assert len(ws) == 1
    w = ws[0]
    assert w.commit == (0, g["n_meas"])


# Mechanism ownership.
#
# Every mechanism by its earliest detector, so no row is carried across a seam:
# a theorem of min-of-detectors ownership (see `graphs`), not a measurement.


def _owners(
    geom: dict[str, Geom],
    ctx: DemContext,
    name: str,
    commit_units: int,
    buffer_units: int,
) -> tuple[list[W.WindowSpan], npt.NDArray[np.intp], npt.NDArray[np.int32]]:
    g = geom[name]
    ws = _plan_windows(g, name, commit_units, buffer_units)
    bounds = np.asarray([w.commit[1] for w in ws])[:-1]
    det_owner = W.window_of(bounds, g["det_max"])
    owner = W.earliest_detector_owner(
        ctx.H_csr.tocsc(), int(ctx.num_mech), det_owner, len(ws)
    )
    return ws, det_owner, owner


@pytest.mark.parametrize("name", ["knill4", "onebit2"])
def test_columns_partition_across_windows(
    geom: dict[str, Geom], ctxs: dict[str, DemContext], name: str
) -> None:
    ctx = ctxs[name]
    ws, det_owner, owner = _owners(geom, ctx, name, 1, 1)
    assert owner.size == ctx.H_csr.shape[1]
    # each mechanism goes to the window of its earliest detector
    h = ctx.H_csr.tocoo()
    want = np.full(owner.size, len(ws) - 1, dtype=np.int64)
    np.minimum.at(want, h.col, det_owner[h.row])
    np.testing.assert_array_equal(owner, want)


# The window graph.


def _graphs(
    geom: dict[str, Geom],
    ctxs: dict[str, DemContext],
    name: str,
    commit_units: int,
    buffer_units: int,
) -> tuple[
    list[W.WindowGraph],
    sp.csr_matrix,
    sp.csr_matrix,
    npt.NDArray[np.int32],
    npt.NDArray[np.intp],
]:
    ctx = ctxs[name]
    ws, det_owner, owner = _owners(geom, ctx, name, commit_units, buffer_units)
    H, L = ctx.H_csr, ctx.L_csr
    # the plan's base LLRs: Pauli LLRs, every loss mechanism at LOSS_BASE_LLR
    base = np.concatenate(
        [ctx.pauli_llr, np.full(ctx.num_mech_loss, LOSS_BASE_LLR, np.float32)]
    )
    gs = W.build_window_graphs(H, L, base, owner, geom[name]["det_max"], ws)
    return gs, H, L, owner, det_owner


@pytest.mark.parametrize("name", ["knill4", "onebit2"])
def test_a_single_window_graph_is_bit_identical_to_the_full_dem(
    geom: dict[str, Geom], ctxs: dict[str, DemContext], name: str
) -> None:
    """
    One window's graph must be the full problem, bit for bit.

    Otherwise a windowed-vs-batch comparison measures the slicer.
    """
    gs, H, L, owner, _ = _graphs(geom, ctxs, name, len(geom[name]["seams"]), 0)
    assert len(gs) == 1
    g = gs[0]
    assert g.H.shape == H.shape and g.L.shape == L.shape
    assert (g.H != H).nnz == 0
    assert (g.L != L).nnz == 0
    assert g.commit_mechs.size == H.shape[1]
    W.assert_graphs_round_trip(gs, H, L, owner)


@pytest.mark.parametrize("name, n_windows", [("knill4", 2), ("onebit2", 2)])
def test_round_trip_holds_when_sliced(
    geom: dict[str, Geom],
    ctxs: dict[str, DemContext],
    name: str,
    n_windows: int,
) -> None:
    """
    H in-window, L in full, commit mechanisms partitioning, nothing dangling,
    and no row an earlier window committed is carried.
    """
    gs, H, L, owner, det_owner = _graphs(geom, ctxs, name, 1, 1)
    assert len(gs) == n_windows
    W.assert_graphs_round_trip(gs, H, L, owner)
    for g in gs:
        assert (det_owner[g.rows] >= g.spec.index).all(), g.spec.index
    assert sum(g.commit_mechs.size for g in gs) == H.shape[1]


def test_round_trip_catches_a_dropped_column(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    """
    A mechanism nobody commits must fail: the decoder could never select it.
    """
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    maimed = [
        W.WindowGraph(
            spec=g.spec,
            rows=g.rows,
            mechs=g.mechs,
            commit_mechs=g.commit_mechs[:-1] if g.spec.index == 0 else g.commit_mechs,
            H=g.H,
            L=g.L,
            priors=g.priors,
        )
        for g in gs
    ]
    with pytest.raises(ValueError, match="committed by nobody"):
        W.assert_graphs_round_trip(maimed, H, L, owner)


def _maim(gs: list, index: int, **fields: Any) -> list:
    return [
        dataclasses.replace(g, **fields) if g.spec.index == index else g for g in gs
    ]


def test_round_trip_catches_a_wrong_in_window_h_support(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    """One committed mechanism's in-window H column flipped on one row fails, named."""
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    g = gs[0]
    j = int(np.searchsorted(g.mechs, g.commit_mechs[5]))
    h = sp.lil_matrix(g.H.astype(np.uint8))
    h[0, j] = 1 - h[0, j]
    with pytest.raises(
        ValueError, match=f"mechanism {int(g.commit_mechs[5])} in-window H"
    ):
        W.assert_graphs_round_trip(_maim(gs, 0, H=sp.csr_matrix(h)), H, L, owner)


def test_round_trip_names_a_window_whose_mechanisms_repeat(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    """A mechanism held in two columns fails, named: a search finds one of them."""
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    mechs = np.array(gs[0].mechs)
    mechs[1] = mechs[0]
    with pytest.raises(ValueError, match="window 0: its mechanisms are not"):
        W.assert_graphs_round_trip(_maim(gs, 0, mechs=mechs), H, L, owner)


def test_round_trip_names_a_committed_mechanism_its_window_does_not_hold(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    g = gs[0]
    gone = int(g.commit_mechs[5])
    mechs = np.array(g.mechs)
    mechs = mechs[mechs != gone]
    with pytest.raises(ValueError, match=f"window 0: commits mechanism {gone},"):
        W.assert_graphs_round_trip(_maim(gs, 0, mechs=mechs), H, L, owner)


def test_round_trip_names_a_window_whose_h_has_another_number_of_rows(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    short = sp.csr_matrix(gs[0].H)[:-1]
    with pytest.raises(ValueError, match=r"window 0: H has \d+ rows for \d+ det"):
        W.assert_graphs_round_trip(_maim(gs, 0, H=short), H, L, owner)


def test_round_trip_catches_a_wrong_observable_support(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    """A committed mechanism's L column flipped fails, named, though every H matches."""
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    g = gs[-1]
    j = int(np.searchsorted(g.mechs, g.commit_mechs[3]))
    lm = sp.lil_matrix(g.L.astype(np.uint8))
    lm[0, j] = 1 - lm[0, j]
    with pytest.raises(
        ValueError, match=f"mechanism {int(g.commit_mechs[3])} OBSERVABLE"
    ):
        W.assert_graphs_round_trip(
            _maim(gs, g.spec.index, L=sp.csr_matrix(lm)), H, L, owner
        )


def test_round_trip_catches_a_mechanism_dangling_past_the_last_window(
    geom: dict[str, Geom], ctxs: dict[str, DemContext]
) -> None:
    """A last-window mechanism reaching a row the last window lacks fails."""
    gs, H, L, owner, _ = _graphs(geom, ctxs, "onebit2", 1, 1)
    last = gs[-1]
    first_row = int(last.rows[0])
    # the last window without its first row: whatever reaches that row now dangles
    rows = last.rows[1:]
    hl = sp.csr_matrix(last.H)[1:]
    reach = (
        np.asarray(sp.csc_matrix(H)[first_row, last.commit_mechs].todense()).ravel() > 0
    )
    assert reach.any()
    want = [int(c) for c in np.asarray(last.commit_mechs)[reach]]
    with pytest.raises(
        ValueError, match=rf"{len(want)} mechanism\(s\) reach past the LAST"
    ):
        W.assert_graphs_round_trip(
            _maim(gs, last.spec.index, rows=rows, H=hl), H, L, owner
        )
