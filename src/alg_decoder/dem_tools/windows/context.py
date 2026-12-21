"""
Restrict a `DemContext` to one decoding window (`restrict`).

`windows.graphs.build_window_graphs` gives a window its own `H`, `L` and
priors; `restrict` re-indexes the loss structure (mechanisms, wires, rounds,
members, locations) into the window's own indices. The window is sliced, not
masked: masking stops a mechanism from being selected but keeps its rows, and a
window must not see rows past its buffer.

What a window keeps: a wire whose measurement it sees (before the window's end)
and whose ladder mechanisms (commons and members) are each in the window,
`decided` or `later`, at least one in the window. A one-round wire with no
member is kept by its all-round mechanisms instead. A kept wire keeps every
round, cell and location. A member none of whose mechanisms are in the window
is dropped and its probability added to its round's empty mass
(`round_p_empty`); a member the window cuts is refused; a common not in the
window is dropped. A location keeps its edges to the window's mechanisms. An
all-round mechanism is kept when the window sees its measurement and holds it.
A correlated pair is kept when both its wires are; with one wire kept, that wire
carries its own hazard alone, which is exact only when the other atom was not
lost.

A window's mechanisms are ordered [Pauli..., loss...], so `num_mech_pauli` is
positional; `restrict` checks the order.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import DemContext, derive_twin_pairs

if TYPE_CHECKING:
    from alg_decoder.dem_tools.windows.graphs import WindowGraph

Int64Array = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


def _ranges(lo: npt.ArrayLike, hi: npt.ArrayLike) -> Int64Array:
    """The indices `lo[i] .. hi[i] - 1` of every range i, concatenated."""
    lo, hi = np.asarray(lo, dtype=np.int64), np.asarray(hi, dtype=np.int64)
    parts = [np.arange(a, b) for a, b in zip(lo.tolist(), hi.tolist())]
    return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)


def _ptr(counts: npt.ArrayLike) -> npt.NDArray[np.int32]:
    """A CSR pointer from per-row counts."""
    out = np.zeros(np.size(counts) + 1, dtype=np.int32)
    np.cumsum(counts, out=out[1:])
    return out


def _kept_wires(
    dem: DemContext, here: BoolArray, absent_ok: BoolArray, end: int
) -> Int64Array:
    """
    Select the wires a window infers (module docstring).

    Args:
        dem: The whole DEM.
        here: bool `[n_mech_loss]`, the loss mechanisms the window holds.
        absent_ok: bool `[n_mech_loss]`, those an earlier window committed or a
            later one owns.
        end: The window's end, in measurements.

    Returns:
        The kept wires, ascending.

    """
    round_ptr = np.asarray(dem.round_ptr, dtype=np.int64)
    member_ptr = np.asarray(dem.member_ptr, dtype=np.int64)
    member_mech_ptr = np.asarray(dem.member_mech_ptr, dtype=np.int64)
    member_mechs = np.asarray(dem.member_mechs, dtype=np.int64)
    n_wire = len(dem.wire_meas)
    # each wire's commons, and each measurement's all-round mechanisms
    round_wire = np.repeat(np.arange(n_wire), np.diff(round_ptr))
    common_wire = round_wire[np.asarray(dem.common_round, dtype=np.int64)]
    by_wire = np.argsort(common_wire, kind="stable")
    common_mechs = np.asarray(dem.common_mech, dtype=np.int64)[by_wire]
    common_ptr = _ptr(np.bincount(common_wire, minlength=n_wire))
    all_of_meas: dict[int, list[int]] = {}
    for c, m in zip(
        np.asarray(dem.all_mech).tolist(), np.asarray(dem.all_meas).tolist()
    ):
        all_of_meas.setdefault(m, []).append(c)
    kept = []
    for w, meas in enumerate(np.asarray(dem.wire_meas).tolist()):
        if meas >= end:
            continue
        r0, r1 = int(round_ptr[w]), int(round_ptr[w + 1])
        e0, e1 = member_mech_ptr[member_ptr[r0]], member_mech_ptr[member_ptr[r1]]
        if r1 - r0 == 1 and e0 == e1:
            # a one-round wire with no member: by its all-round mechanisms
            mechs = np.asarray(all_of_meas.get(meas, []), dtype=np.int64)
        else:
            commons = common_mechs[common_ptr[w] : common_ptr[w + 1]]
            mechs = np.concatenate([commons, member_mechs[e0:e1]])
        if here[mechs].any() and (here[mechs] | absent_ok[mechs]).all():
            kept.append(w)
    return np.asarray(kept, dtype=np.int64)


def restrict(
    dem: DemContext,
    graph: WindowGraph,
    *,
    decided: npt.ArrayLike | None = None,
    later: npt.ArrayLike | None = None,
) -> DemContext:
    """
    Restrict a DEM to one window, in the window's own indices.

    A wire stays inferred only when each of its mechanisms missing from the
    window is `decided` (neutral evidence; a round losing every member keeps its
    `round_P`) or `later` (it touches no row this window sees, so omitting it is
    exact). The window keeps the DEM's twin pairs it holds whole, the DEM's
    `num_measurements` (measurement indices stay absolute), `num_unheralded_loss`
    and `lost_readout`, and no circuit stamp.

    Args:
        dem: The whole DEM.
        graph: The window's graph.
        decided: bool `[n_mech]`, True where an earlier window committed the
            mechanism; None: none.
        later: bool `[n_mech]`, True where a later window owns it; None: none.

    Returns:
        The window's `DemContext`.

    Raises:
        ValueError: If the DEM has anti-commons, the window's mechanisms are not
            strictly ascending, or the window cuts a member of a kept round.

    """
    if len(dem.anti_mech):
        raise ValueError(
            f"the DEM has {len(dem.anti_mech)} anti-common errors, which windows "
            "do not restrict yet: build it without anti_commons to window it"
        )
    cols = np.asarray(graph.mechs, dtype=np.int64)
    if np.any(np.diff(cols) <= 0):
        raise ValueError(
            "window mechanisms are not strictly ascending, so the [Pauli | loss] "
            "split is not inherited: every loss prior would land on a Pauli "
            "mechanism"
        )
    n_P, n_mech = int(dem.num_mech_pauli), int(dem.num_mech)
    n_P_local = int(np.searchsorted(cols, n_P))
    pauli, loss = cols[:n_P_local], cols[n_P_local:] - n_P
    # each loss mechanism's index among the window's, -1 where it is absent
    loss_new = np.full(dem.num_mech_loss, -1, dtype=np.int64)
    loss_new[loss] = np.arange(loss.size)
    here = loss_new >= 0
    absent_ok = np.zeros(n_mech, dtype=bool)
    for marks in (decided, later):
        if marks is not None:
            absent_ok |= np.asarray(marks, dtype=bool)
    end = int(graph.spec.window[1])

    # wires and their rounds
    wires = _kept_wires(dem, here, absent_ok[n_P:], end)
    wire_new = np.full(len(dem.wire_meas), -1, dtype=np.int64)
    wire_new[wires] = np.arange(wires.size)
    round_ptr = np.asarray(dem.round_ptr, dtype=np.int64)
    rounds = _ranges(round_ptr[wires], round_ptr[wires + 1])
    round_new = np.full(len(dem.round_lo), -1, dtype=np.int64)
    round_new[rounds] = np.arange(rounds.size)

    # members: kept with every mechanism here, else folded into the empty mass
    member_ptr = np.asarray(dem.member_ptr, dtype=np.int64)
    member_mech_ptr = np.asarray(dem.member_mech_ptr, dtype=np.int64)
    member_loc_ptr = np.asarray(dem.member_loc_ptr, dtype=np.int64)
    member_mechs = np.asarray(dem.member_mechs, dtype=np.int64)
    member_round = np.repeat(np.arange(len(dem.round_lo)), np.diff(member_ptr))
    edge_member = np.repeat(np.arange(len(dem.member_p)), np.diff(member_mech_ptr))
    missing = cast(
        "npt.NDArray[np.float64]",
        np.bincount(
            edge_member, weights=~here[member_mechs], minlength=len(dem.member_p)
        ),
    )
    in_window = round_new[member_round] >= 0
    _refuse_split_members(dem, graph, in_window, missing, member_round)
    members = np.flatnonzero(in_window & (missing == 0))
    folded = np.flatnonzero(in_window & (missing > 0))
    round_p_empty = np.array(dem.round_p_empty, dtype=np.float64)
    np.add.at(round_p_empty, member_round[folded], np.asarray(dem.member_p)[folded])
    member_edges = _ranges(member_mech_ptr[members], member_mech_ptr[members + 1])
    member_locs = _ranges(member_loc_ptr[members], member_loc_ptr[members + 1])

    # commons: kept on a kept round, when their mechanism is here
    common_round = np.asarray(dem.common_round, dtype=np.int64)
    common_mech = np.asarray(dem.common_mech, dtype=np.int64)
    commons = np.flatnonzero((round_new[common_round] >= 0) & here[common_mech])

    # locations: every location of a kept round, with its edges to mechanisms
    # here; cells: every cell of a kept round
    round_lo = np.asarray(dem.round_lo, dtype=np.int64)
    round_hi = np.asarray(dem.round_hi, dtype=np.int64)
    keep_loc = np.zeros(len(dem.loc_meas), dtype=bool)
    keep_loc[_ranges(round_lo[rounds], round_hi[rounds])] = True
    before = _ptr(keep_loc).astype(np.int64)  # each location's kept predecessors
    loc_new = np.where(keep_loc, before[:-1], -1)
    locs = np.flatnonzero(keep_loc)
    start = np.asarray(dem.loc_mech_start, dtype=np.int64)[locs]
    stop = np.asarray(dem.loc_mech_end, dtype=np.int64)[locs]
    edges = _ranges(start, stop)
    edge_loc = np.repeat(np.arange(locs.size), stop - start)
    on = here[np.asarray(dem.mech_of_edge, dtype=np.int64)[edges]]
    edges, edge_loc = edges[on], edge_loc[on]
    loc_edge_ptr = _ptr(np.bincount(edge_loc, minlength=locs.size))
    cell_ptr = np.asarray(dem.cell_ptr, dtype=np.int64)
    cells = _ranges(cell_ptr[rounds], cell_ptr[rounds + 1])

    # all-round mechanisms: seen, and here
    all_mech = np.asarray(dem.all_mech, dtype=np.int64)
    alls = np.flatnonzero((np.asarray(dem.all_meas) < end) & here[all_mech])

    # correlated pairs: both wires kept (an end on no wire is never kept)
    corr_wire = np.asarray(dem.corr_wire, dtype=np.int64).reshape(-1, 2)
    corr_loc = np.asarray(dem.corr_loc, dtype=np.int64).reshape(-1, 2)
    kept_ends = (corr_wire >= 0) & (wire_new[np.maximum(corr_wire, 0)] >= 0)
    pairs = np.flatnonzero(kept_ends.all(axis=1))

    # twin pairs: the whole DEM's, both mechanisms here
    whole = derive_twin_pairs(dem) if dem.twin_pairs is None else dem.twin_pairs
    mech_new = np.full(n_mech, -1, dtype=np.int64)
    mech_new[cols] = np.arange(cols.size)
    twins = mech_new[np.asarray(whole, dtype=np.int64).reshape(-1, 2)]
    twins = twins[(twins >= 0).all(axis=1)]  # still sorted: mech_new increases

    i32 = np.int32
    member_ptr_new = _ptr(
        np.bincount(round_new[member_round[members]], minlength=rounds.size)
    )
    return DemContext(
        num_mech_pauli=n_P_local,
        num_mech=int(cols.size),
        num_measurements=int(dem.num_measurements),
        num_detectors=int(graph.H.shape[0]),
        num_observables=int(graph.L.shape[0]),
        H_csr=graph.H,
        L_csr=graph.L,
        pauli_p=np.asarray(dem.pauli_p)[pauli],
        pauli_llr=np.asarray(dem.pauli_llr)[pauli],
        cond_llr=np.asarray(dem.cond_llr)[loss],
        mech_meas=np.asarray(dem.mech_meas)[loss],
        mech_kind=np.asarray(dem.mech_kind)[loss],
        num_unheralded_loss=int(dem.num_unheralded_loss),
        loc_meas=np.asarray(dem.loc_meas)[locs],
        loc_mech_start=loc_edge_ptr[:-1],
        loc_mech_end=loc_edge_ptr[1:],
        mech_of_edge=loss_new[np.asarray(dem.mech_of_edge)[edges]].astype(i32),
        edge_probs=np.asarray(dem.edge_probs)[edges],
        loc_slot=np.asarray(dem.loc_slot)[locs],
        loc_prior=np.asarray(dem.loc_prior)[locs],
        loc_hazard=np.asarray(dem.loc_hazard)[locs],
        loc_share=np.asarray(dem.loc_share)[locs],
        wire_meas=np.asarray(dem.wire_meas)[wires],
        round_ptr=_ptr(np.diff(round_ptr)[wires]),
        round_lo=before[round_lo[rounds]].astype(i32),
        round_hi=before[round_hi[rounds]].astype(i32),
        wire_pre_prior=np.asarray(dem.wire_pre_prior)[wires],
        round_prior=np.asarray(dem.round_prior)[rounds],
        round_P=np.asarray(dem.round_P)[rounds],
        cell_ptr=_ptr(np.diff(cell_ptr)[rounds]),
        cell_prior=np.asarray(dem.cell_prior)[cells],
        round_p_empty=round_p_empty[rounds],
        common_round=round_new[common_round[commons]].astype(i32),
        common_mech=loss_new[common_mech[commons]].astype(i32),
        common_p=np.asarray(dem.common_p)[commons],
        member_ptr=member_ptr_new,
        member_loc_ptr=_ptr(np.diff(member_loc_ptr)[members]),
        member_locs=loc_new[np.asarray(dem.member_locs)[member_locs]].astype(i32),
        member_mech_ptr=_ptr(np.diff(member_mech_ptr)[members]),
        member_mechs=loss_new[member_mechs[member_edges]].astype(i32),
        member_p=np.asarray(dem.member_p)[members],
        member_mech_p=np.asarray(dem.member_mech_p)[member_edges],
        all_mech=loss_new[all_mech[alls]].astype(i32),
        all_meas=np.asarray(dem.all_meas)[alls],
        all_p=np.asarray(dem.all_p)[alls],
        corr_loc=loc_new[corr_loc[pairs]].astype(i32).reshape(-1, 2),
        corr_wire=wire_new[corr_wire[pairs]].astype(i32).reshape(-1, 2),
        corr_p3=np.asarray(dem.corr_p3)[pairs],
        corr_logF=np.asarray(dem.corr_logF).reshape(-1, 3, 3)[pairs],
        corr_frac=np.asarray(dem.corr_frac).reshape(-1, 2)[pairs],
        corr_logF_cell=np.asarray(dem.corr_logF_cell).reshape(-1, 3, 3)[pairs],
        model=dem.model,
        lost_readout=dem.lost_readout,
        twin_pairs=twins.astype(np.int64),
        det_check_type=(
            None
            if dem.det_check_type is None
            else np.asarray(dem.det_check_type, dtype=np.int8)[graph.rows]
        ),
    )


def _refuse_split_members(
    dem: DemContext,
    graph: WindowGraph,
    in_window: BoolArray,
    missing: npt.NDArray[np.float64],
    member_round: Int64Array,
) -> None:
    """
    Refuse a member of a kept round with some, but not all, of its mechanisms
    in the window. Folding it into its round's empty mass would drop the
    mechanisms the window holds; QEC-Atom's circuits have no such member.
    """
    n_edges = np.diff(np.asarray(dem.member_mech_ptr, dtype=np.int64))
    split = np.flatnonzero(in_window & (missing > 0) & (missing < n_edges))
    if not split.size:
        return
    m = int(split[0])
    rnd = int(member_round[m])
    round_ptr = np.asarray(dem.round_ptr, dtype=np.int64)
    wire = int(np.searchsorted(round_ptr, rnd, side="right") - 1)
    first = int(np.asarray(dem.member_ptr)[rnd])
    raise ValueError(
        f"window {graph.spec.index}: member {m - first} of round "
        f"{rnd - int(round_ptr[wire])} of wire {wire} (measurement "
        f"{int(np.asarray(dem.wire_meas)[wire])}) has {int(missing[m])} of its "
        f"{int(n_edges[m])} mechanisms outside the window: a dummy member "
        f"cannot be cut by a window ({split.size} such member(s))"
    )


def assert_owned_groups_inferred(
    dem: DemContext,
    window_ctxs: Sequence[DemContext],
    graphs: Sequence[WindowGraph],
) -> None:
    """
    Check that every ladder mechanism is committed by a window that infers its
    wire.

    A wire split across a seam has its parts committed by different windows,
    so the check is per mechanism. A wire missing from the committing window
    would be decided mask-style with a static prior, and nothing else would
    raise. Wires are named by their measurement (`wire_meas`).

    Args:
        dem: The whole DEM.
        window_ctxs: Each window's context (`restrict`), in window order.
        graphs: Each window's graph, in window order.

    Raises:
        ValueError: If a window commits a mechanism of a wire it does not
            infer.

    """
    n_P = int(dem.num_mech_pauli)
    wire_meas = np.asarray(dem.wire_meas, dtype=np.int64)
    round_meas = np.repeat(wire_meas, np.diff(dem.round_ptr))
    member_meas = np.repeat(round_meas, np.diff(dem.member_ptr))
    meas_of_mech = {
        n_P + c: int(m)
        for mechs, meas in (
            (dem.common_mech, round_meas[np.asarray(dem.common_round)]),
            (dem.member_mechs, np.repeat(member_meas, np.diff(dem.member_mech_ptr))),
        )
        for c, m in zip(np.asarray(mechs).tolist(), meas.tolist())
    }
    for g, wc in zip(graphs, window_ctxs):
        have = set(np.asarray(wc.wire_meas).tolist())
        missing = {
            meas_of_mech[c]
            for c in np.asarray(g.commit_mechs).tolist()
            if c in meas_of_mech and meas_of_mech[c] not in have
        }
        if missing:
            raise ValueError(
                f"window {g.spec.index} commits mechanisms of {len(missing)} "
                f"wire(s) it does not infer, e.g. the wire of measurement "
                f"{min(missing)}: they would be decided mask-style, without the "
                f"wire's ladder. The wire has a mechanism the window lacks that no "
                f"earlier window committed and no later window owns"
            )


__all__ = ["assert_owned_groups_inferred", "restrict"]
