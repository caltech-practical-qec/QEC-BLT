"""
Windows in measurement coordinates, mechanism ownership, and window graphs.

`windows_of` places a `UnitLayout`'s windows on a circuit's measurements
(`alg_decoder.dem_tools.circuit_meas`), `earliest_detector_owner` assigns each
mechanism the window that commits it, `build_window_graphs` slices the full DEM
into one `WindowGraph` per window, and the `assert_*` functions check the
result. `windows.plan.WindowPlan` composes them. Priors are carried through the
slice but never read, so the checks do not depend on them.

Coordinates are measurement indices, not rounds: a teleportation round holds
both the outgoing code instance's last measurements and the incoming one's
first gates, so a unit boundary can lie inside a round. With loss, every unit
boundary is a seam (just past a data measurement), so no loss ladder straddles
it. Adjacent code instances overlap in time, so windows overlap in the
measurements they read, never in the mechanisms they commit; the reads arrive
with the earlier window's commit already applied. A window is never sent loss
flags past its end: the next code instance's ladders reach into its buffer,
but their lost measurements come after it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.windows.layout import UnitLayout

if TYPE_CHECKING:
    import scipy.sparse as sp

    from alg_decoder.dem_tools.context import DemContext


@dataclass(frozen=True)
class WindowSpan:
    """
    One decoding window, in half-open measurement ranges `[lo, hi)`.

    Which windows are the same decoding problem is decided by
    `windows.kinds.assign_kinds`, not by position.

    Attributes:
        index: the window's place in the layout, 0-based.
        commit: the measurements whose mechanisms the window commits.
        window: the measurements the window spans: its commit region, then its
            buffer.
        kind: the window's position, "prologue", "body" or "epilogue": a label,
            not its decoding problem.

    Raises:
        ValueError: If the commit region is empty, the window does not start
            where its commit region does or ends before it, or `kind` is
            unknown.

    """

    index: int
    commit: tuple[int, int]
    window: tuple[int, int]
    kind: str

    @property
    def buffer(self) -> tuple[int, int]:
        """The evidence-only tail. Empty (`lo == hi`) for the epilogue window."""
        return (self.commit[1], self.window[1])

    def __post_init__(self) -> None:
        if not self.commit[0] < self.commit[1]:
            raise ValueError(f"window {self.index}: empty commit region {self.commit}")
        if self.window[0] != self.commit[0]:
            raise ValueError(
                f"window {self.index}: window {self.window} must start where its "
                f"commit region {self.commit} does; a buffer BEFORE the commit "
                f"region is the parallel-window scheme, and this is the sequential one"
            )
        if self.window[1] < self.commit[1]:
            raise ValueError(
                f"window {self.index}: window {self.window} ends before its commit "
                f"region {self.commit}"
            )
        if self.kind not in ("prologue", "body", "epilogue"):
            raise ValueError(f"window {self.index}: unknown kind {self.kind!r}")


# The windows: a layout over the circuit's units.


def windows_of(
    layout: UnitLayout,
    *,
    seams: list[int] | None,
    det_max: npt.NDArray[np.int64],
    n_meas: int,
) -> list[WindowSpan]:
    """
    Place the windows of `layout` on a circuit's measurements.

    The layout must be this circuit's: its units hold all measurements and
    detectors; with loss every unit boundary is a seam, so no window edge cuts
    a loss ladder off from its closing measurement, the most informative
    observation of whether the atom was lost; and each detector lies in the
    unit of its latest measurement, so the window committing it is the one its
    slice goes to. Each window's `kind` is its position: the first
    "prologue", the last "epilogue", the rest "body".

    Args:
        layout: the units and windows over them.
        seams: the circuit's seams, the measurement indices of its
            teleportations (`circuit_meas.seam_meas`); None on a lossless
            circuit.
        det_max: int64 `[n_det]`, each detector's latest measurement.
        n_meas: the circuit's measurement count.

    Returns:
        One `WindowSpan` per window of `layout`, in order.

    Raises:
        ValueError: If the layout does not fit the circuit.

    """
    meas, det = layout.unit_meas, layout.unit_detectors
    det_max = np.asarray(det_max)
    if meas[-1] != n_meas or det[-1] != det_max.size:
        raise ValueError(
            f"the layout's units hold {meas[-1]} measurements and {det[-1]} "
            f"detectors; the circuit has {n_meas} and {det_max.size}"
        )
    off = sorted(set(meas[1:-1]) - set(seams)) if seams is not None else []
    if off:
        raise ValueError(
            f"unit boundaries at measurements {off} are not seams (the seams are "
            f"{sorted(cast(list[int], seams))}): a window edge there would cut a "
            "loss ladder off "
            "from its own closing measurement"
        )
    by_meas = np.searchsorted(np.asarray(meas[1:-1]), det_max, side="right")
    by_index = np.repeat(np.arange(len(meas) - 1), np.diff(np.asarray(det)))
    bad = np.flatnonzero(by_meas != by_index)
    if bad.size:
        d = int(bad[0])
        raise ValueError(
            f"{bad.size} detector(s) lie in another unit than their latest "
            f"measurement's, e.g. detector {d} (unit {int(by_index[d])}, latest "
            f"measurement {int(det_max[d])} in unit {int(by_meas[d])}): the "
            "window that commits it would not be the one its slice goes to"
        )
    last = len(layout.windows) - 1
    return [
        WindowSpan(
            index=i,
            commit=(meas[lo], meas[commit]),
            window=(meas[lo], meas[hi]),
            kind="epilogue" if i == last else ("prologue" if i == 0 else "body"),
        )
        for i, (lo, commit, hi) in enumerate(layout.windows)
    ]


def assert_commit_regions_tile(windows: list[WindowSpan], n_meas: int) -> None:
    """
    Check that the commit regions partition the measurement axis.

    A gap leaves errors that no window corrects, and an overlap double-counts;
    both would give a plausible logical error rate rather than an error.

    Args:
        windows: the windows, in order.
        n_meas: the circuit's measurement count.

    Raises:
        ValueError: If there are no windows, or the commit regions do not tile
            `[0, n_meas)` in order.

    """
    if not windows:
        raise ValueError("no windows")
    cur = windows[0].commit[0]
    if cur != 0:
        raise ValueError(f"first commit region starts at measurement {cur}, not 0")
    for w in windows:
        if w.commit[0] != cur:
            raise ValueError(
                f"window {w.index} commits from measurement {w.commit[0]} but the "
                f"previous commit ended at {cur}: "
                f"{'gap' if w.commit[0] > cur else 'overlap'} of "
                f"{abs(w.commit[0] - cur)} measurement(s)"
            )
        cur = w.commit[1]
    if cur != n_meas:
        raise ValueError(
            f"commit regions end at measurement {cur}, circuit has {n_meas}"
        )


def window_of(
    boundaries: npt.NDArray[np.integer[Any]], meas: npt.ArrayLike
) -> npt.NDArray[np.intp]:
    """
    Find the window whose commit region holds each measurement.

    Args:
        boundaries: the ascending commit-region end points, the last window's
            left out.
        meas: measurement indices.

    Returns:
        The window committing each of `meas`.

    """
    return np.searchsorted(boundaries, np.asarray(meas), side="right")


# Mechanism ownership: every mechanism is committed by the window of its
# earliest detector, so it touches no row committed by an earlier window. A
# loss ladder straddling a seam is split, and the later window infers it with
# the committed mechanisms absent (`windows.context`).


def earliest_detector_owner(
    H_csc: sp.csc_matrix,
    n_mech: int,
    det_owner: npt.NDArray[np.integer[Any]],
    n_windows: int,
) -> npt.NDArray[np.int32]:
    """
    Assign each of the first `n_mech` mechanisms the window of its earliest
    detector.

    This is the standard sliding-window convention and QEC-Atom's. A mechanism
    crossing a commit boundary is committed by the earlier window, and its
    flips past the boundary form the next window's imprint. A mechanism with no
    detector is assigned the last window, but no window graph holds a
    mechanism touching none of its rows, so `assert_graphs_round_trip` rejects
    the plan.

    Args:
        H_csc: the DEM check matrix, CSC.
        n_mech: the number of leading mechanisms to assign.
        det_owner: the window committing each detector (`window_of`).
        n_windows: the number of windows.

    Returns:
        int32 `[n_mech]`, the owner window of each mechanism.

    """
    out = np.full(n_mech, n_windows - 1, dtype=np.int32)
    for c in range(n_mech):
        rows = H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]
        if rows.size:
            out[c] = det_owner[rows].min()
    return out


def loss_mech_meas(ctx: DemContext) -> npt.NDArray[np.int64]:
    """
    Return the measurement whose loss flag enables each loss mechanism.

    Args:
        ctx: the DEM's context.

    Returns:
        int64 `[n_mech_loss]`, a copy of `ctx.mech_meas`.

    """
    return np.asarray(ctx.mech_meas, dtype=np.int64).copy()


def assert_loss_meas_reach_owner(
    ctx: DemContext,
    owner: npt.NDArray[np.integer[Any]],
    windows: Sequence[WindowSpan],
) -> None:
    """
    Check that every loss mechanism's enabling flag is sent to its owner window.

    A window is never sent a flag at or past its end. A loss mechanism owned by
    a window that cannot see its lost measurement would be frozen in every
    shot, never selectable, and nothing else would raise.

    Args:
        ctx: the DEM's context.
        owner: the owner window of each mechanism (`earliest_detector_owner`).
        windows: the windows, in order.

    Raises:
        ValueError: If a loss mechanism has no lost measurement, or it lies at
            or past its owner window's end.

    """
    n_P = int(ctx.num_mech_pauli)
    loss_meas = loss_mech_meas(ctx)
    if (loss_meas < 0).any():
        raise ValueError(
            f"{int((loss_meas < 0).sum())} loss mechanism(s) belong to no "
            f"measurement's range, so no loss flag can ever enable them"
        )
    ends = np.asarray([w.window[1] for w in windows], dtype=np.int64)
    bad = np.nonzero(loss_meas >= ends[owner[n_P:]])[0]
    if bad.size:
        c = int(bad[0])
        raise ValueError(
            f"{bad.size} loss mechanism(s) are owned by a window that never sees "
            f"their lost measurement, e.g. mechanism {n_P + c} (lost measurement "
            f"{int(loss_meas[c])}, owner window {int(owner[n_P + c])} ends at "
            f"{int(ends[owner[n_P + c]])}): "
            f"they would be frozen, i.e. never selectable, in every shot"
        )


# The window graph: rows, mechanisms, and the slice.


@dataclass(frozen=True)
class WindowGraph:
    """
    One window's decoding problem in local indices, with maps back to global.

    Built once and shared by every shot. `rows` includes the buffer's
    detectors, which this window reads but does not commit.

    Attributes:
        spec: the window.
        rows: global detector indices, ascending.
        mechs: global mechanism indices, ascending.
        commit_mechs: global indices of the mechanisms this window commits.
        H: the DEM check matrix on `rows` x `mechs`, CSR.
        L: the DEM observable matrix on `mechs`, CSR.
        priors: `[n_mechs]` the full DEM's priors of `mechs`, carried through.

    """

    spec: WindowSpan
    rows: npt.NDArray[np.intp]
    mechs: npt.NDArray[np.intp]
    commit_mechs: npt.NDArray[np.intp]
    H: sp.csr_matrix
    L: sp.csr_matrix
    priors: npt.NDArray[Any]


def build_window_graphs(
    H_csr: sp.csr_matrix,
    L_csr: sp.csr_matrix,
    priors: npt.ArrayLike,
    owner: npt.NDArray[np.integer[Any]],
    det_max: npt.ArrayLike,
    windows: list[WindowSpan],
) -> list[WindowGraph]:
    """
    Slice the full graph into one `WindowGraph` per window.

    A window's rows are those touched by a mechanism no earlier window commits
    and whose value is known by the window's end (`det_max` before it); its
    mechanisms are those same mechanisms touching its rows. Visibility
    is by measurement, not by which window commits the row: the window before
    the epilogue has a buffer that is only part of the epilogue's commit
    region, which a rule by window would drop.

    Args:
        H_csr: the full DEM check matrix, CSR.
        L_csr: the full DEM observable matrix, CSR.
        priors: `[n_mech]` per-mechanism priors, carried into each window.
        owner: the owner window of each mechanism (`earliest_detector_owner`).
        det_max: `[n_det]` each detector's latest measurement.
        windows: the windows, in order.

    Returns:
        One `WindowGraph` per window, in order.

    """
    import scipy.sparse as sp

    H_csc = H_csr.tocsc()
    out = []
    det_max = np.asarray(det_max)
    for w in windows:
        visible = det_max < w.window[1]

        live = np.nonzero(owner >= w.index)[0]
        touched = np.zeros(H_csr.shape[0], dtype=bool)
        for c in live:
            touched[H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]] = True
        rows = np.nonzero(touched & visible)[0]

        keep = np.zeros(H_csr.shape[1], dtype=bool)
        row_set = np.zeros(H_csr.shape[0], dtype=bool)
        row_set[rows] = True
        for c in live:
            r = H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]
            if r.size and row_set[r].any():
                keep[c] = True
        cols = np.nonzero(keep)[0]

        commit_mechs = np.intersect1d(cols, np.nonzero(owner == w.index)[0])
        out.append(
            WindowGraph(
                spec=w,
                rows=rows,
                mechs=cols,
                commit_mechs=commit_mechs,
                H=sp.csr_matrix(H_csr[rows][:, cols]),
                L=sp.csr_matrix(L_csr[:, cols]),
                priors=np.asarray(priors)[cols],
            )
        )
    return out


def assert_graphs_round_trip(
    graphs: list[WindowGraph],
    H_csr: sp.csr_matrix,
    L_csr: sp.csr_matrix,
    owner: npt.NDArray[np.integer[Any]],
) -> None:
    """
    Check that reassembling the windows reconstructs the full graph.

    1. The commit mechanisms partition the mechanism space: a mechanism nobody
       commits is never selected, one committed twice is double-counted.
    2. Every committed mechanism's support within its window's rows matches
       the full graph. Flips past the window are carried by the imprint.
    3. Every committed mechanism's `L` support matches in full: a wrong `L`
       passes every detector check.

    The last window must also have no mechanism reaching past it.

    Args:
        graphs: the window graphs, in window order.
        H_csr: the full DEM check matrix, CSR.
        L_csr: the full DEM observable matrix, CSR.
        owner: the owner window of each mechanism.

    Raises:
        ValueError: If any of the three conditions or the closing condition
            fails.

    """
    n_mech = H_csr.shape[1]
    committed = (
        np.sort(np.concatenate([g.commit_mechs for g in graphs]).astype(np.int64))
        if graphs
        else np.empty(0, dtype=np.int64)
    )
    if committed.size != n_mech or not np.array_equal(committed, np.arange(n_mech)):
        missing = np.setdiff1d(np.arange(n_mech), committed)
        dup = committed.size - np.unique(committed).size
        raise ValueError(
            f"commit mechanisms do not partition the mechanism space: "
            f"{missing.size} committed by nobody, {dup} committed twice. A "
            f"mechanism nobody commits is a mechanism the decoder can never select "
            f"(INVARIANTS.md #4)."
        )

    H_csc, L_csc = H_csr.tocsc(), L_csr.tocsc()
    # Conditions 2 and 3 as sparse support comparisons; the per-mechanism loop
    # runs only to name the first failure.
    if not all(_window_supports_match(g, H_csr, L_csc) for g in graphs):
        _round_trip_detail(graphs, H_csc, L_csc)
    last = graphs[-1]
    outside = np.ones(H_csr.shape[0], dtype=np.int64)
    outside[np.asarray(last.rows, dtype=np.int64)] = 0
    reach = _support(H_csc[:, np.asarray(last.commit_mechs, dtype=np.int64)])
    past = np.asarray(reach.T @ outside).ravel() > 0
    dangling = [int(c) for c in np.asarray(last.commit_mechs)[past]]
    if dangling:
        raise ValueError(
            f"{len(dangling)} mechanism(s) reach past the LAST window (e.g. "
            f"{dangling[:3]}). Nothing may dangle at the end: those flips are "
            f"carried forward to a window that does not exist."
        )


def _support(m: sp.spmatrix) -> sp.csc_matrix:
    """`m`'s stored entries as ones (duplicates merged, explicit zeros kept)."""
    import scipy.sparse as sp

    out = sp.csc_matrix(m, copy=True)
    out.sum_duplicates()
    out.data = np.ones(out.data.size, dtype=np.int8)
    return out


def _window_supports_match(
    g: WindowGraph, H_csr: sp.csr_matrix, L_csc: sp.csc_matrix
) -> bool:
    """
    Check conditions 2 and 3 of `assert_graphs_round_trip` for one window.
    """
    mechs = np.asarray(g.mechs, dtype=np.int64)
    cm = np.asarray(g.commit_mechs, dtype=np.int64)
    if (np.diff(mechs) <= 0).any():
        # a mechanism held twice has two columns, and the search finds one
        raise ValueError(
            f"window {g.spec.index}: its mechanisms are not strictly increasing"
        )
    j = np.searchsorted(mechs, cm)
    held = j < mechs.size
    held[held] = mechs[j[held]] == cm[held]
    if not held.all():
        raise ValueError(
            f"window {g.spec.index}: commits mechanism {int(cm[~held][0])}, "
            "which it does not hold"
        )
    import scipy.sparse as sp

    gH, gL = sp.csc_matrix(g.H), sp.csc_matrix(g.L)
    rows = np.asarray(g.rows, dtype=np.int64)
    if gH.shape[0] != rows.size or gL.shape[0] != L_csc.shape[0]:
        raise ValueError(
            f"window {g.spec.index}: H has {gH.shape[0]} rows for {rows.size} "
            f"detectors and L {gL.shape[0]} for {L_csc.shape[0]} observables"
        )
    want_h = _support(H_csr[rows][:, cm])
    want_l = _support(L_csc[:, cm])
    same_h = (want_h != _support(gH[:, j])).nnz == 0
    same_l = (want_l != _support(gL[:, j])).nnz == 0
    return bool(same_h and same_l)


def _round_trip_detail(
    graphs: list[WindowGraph], H_csc: sp.csc_matrix, L_csc: sp.csc_matrix
) -> None:
    """Name the first committed mechanism whose H or L support differs."""
    for g in graphs:
        loc = {int(c): i for i, c in enumerate(g.mechs)}
        row_pos = {int(r): i for i, r in enumerate(g.rows)}
        gH, gL = g.H.tocsc(), g.L.tocsc()
        for c in g.commit_mechs:
            j = loc[int(c)]
            full = set(H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]].tolist())
            want = {r for r in full if r in row_pos}
            got = {int(g.rows[i]) for i in gH.indices[gH.indptr[j] : gH.indptr[j + 1]]}
            if got != want:
                raise ValueError(
                    f"window {g.spec.index}: mechanism {int(c)} in-window H support "
                    f"differs by {len(got ^ want)} row(s)"
                )
            fullL = set(L_csc.indices[L_csc.indptr[c] : L_csc.indptr[c + 1]].tolist())
            gotL = set(gL.indices[gL.indptr[j] : gL.indptr[j + 1]].tolist())
            if gotL != fullL:
                raise ValueError(
                    f"window {g.spec.index}: mechanism {int(c)} OBSERVABLE support "
                    f"differs ({sorted(gotL ^ fullL)}). H can be right while L is "
                    f"wrong and every detector check still passes."
                )
    raise AssertionError("the sparse support check and the per-mechanism one disagree")
