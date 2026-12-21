"""
Per-shot graph views for the CPU legs: the shot's graph with the loss
mechanisms its masking froze removed.

A mechanism a shot's measurements rule out is absent from that shot's graph,
not merely priced high. (The GPU masks in place instead, since CUDA-graph
capture needs a fixed launch geometry.) A view is built once per shot and CPU
stage, `trim_view` for the plain kernel or `ladder_view` for the ladder kernel,
and is a dict of C-ready arrays, their ctypes pointers and sizes.
`pack_ladder` packs the decoder's factor graph once per decoder; `trim` and
`untrim` move per-mechanism arrays between the full and a view's space.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.cpu.kernels.checkserial_bp import INT_PTR
from alg_decoder.cpu.kernels.ladder_graph import ladder_graph
from alg_decoder.cpu.kernels.ladder_graph import sweep_scratch as _sweep_scratch
from alg_decoder.cpu.kernels.patch_graph import shot_patch_graph
from alg_decoder.dem_tools.context import DemContext
from alg_decoder.loss.graph import FactorGraph, graph_of
from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.loss.loss_model import LossModel

#: A shot's graph view (`trim_view`, `ladder_view`): its arrays, their ctypes
#: pointers and sizes; `view["kind"]` is "trim" or "ladder".
View = dict[str, Any]
#: A decoder's factor graph packed C-ready (`pack_ladder`).
PackedLadder = dict[str, Any]


def pack_ladder(
    ctx: FactorGraph | DemContext,
    loss_model: LossModel | None = None,
) -> PackedLadder:
    """
    Pack the decoder's factor graph once per decoder.

    Args:
        ctx: the decoder's factor graph, or a `DemContext`
            (`loss.graph.graph_of`).
        loss_model: the decoder's loss model (a `DemContext` only).

    Returns:
        The factor graph (`graph`), the per-member-edge, per-member, per-common
        and per-round indexes `ladder_view` re-indexes it with, and under
        correlation patches the memberless one-round wires a pair ends on and
        the columns that carry their loss flags (`flag_wires`, `flag_cols`).

    Raises:
        ValueError: If the sweep does not run the graph.

    """
    g = graph_of(ctx, loss_model)
    n_round = g.round_P.size
    member_round = np.repeat(np.arange(n_round), np.diff(g.member_ptr))
    edge_member = np.repeat(np.arange(member_round.size), np.diff(g.member_mech_ptr))
    # A memberless one-round wire a pair ends on is kept by its loss flag: any
    # of its measurement's loss mechanisms left open by the masking.
    flag_wires: npt.NDArray[np.signedinteger[Any]] = np.zeros(0, dtype=np.int64)
    if g.corr is not None:
        r = g.round_ptr[:-1]
        one = np.diff(g.round_ptr) == 1
        memberless = np.zeros(g.num_wires, dtype=bool)
        memberless[one] = g.member_ptr[r[one] + 1] == g.member_ptr[r[one]]
        flag_wires = np.intersect1d(np.unique(g.corr.wire), np.flatnonzero(memberless))
    n_P = g.num_mech_pauli
    return {
        "graph": g,
        "n_P": n_P,
        # each round's wire, each member's round, each member edge's member,
        # each common's round
        "round_wire": np.repeat(np.arange(g.num_wires), np.diff(g.round_ptr)),
        "member_round": member_round,
        "edge_member": edge_member,
        "common_round": np.repeat(np.arange(n_round), np.diff(g.common_ptr)),
        "flag_wires": flag_wires,
        "flag_cols": [
            n_P + np.flatnonzero(g.mech_meas == g.wire_meas[w]) for w in flag_wires
        ],
    }


def trim_view(
    H_csc: sp.csc_matrix,
    n_P: int,
    channel_llr: npt.ArrayLike,
    *,
    thr: float = FROZEN_THR,
    always: bool = False,
) -> View | None:
    """
    Build a shot's trimmed graph: the loss mechanisms the masking froze, removed.

    A loss mechanism (index `n_P:`) is frozen when `llr >= thr`, the same test
    as the GPU kernels and the IP; no real prior reaches the threshold. The
    Pauli block is the identity prefix of the trimmed space, which the ladder
    kernel relies on.

    Args:
        H_csc: `[n_det, n_mech]` the DEM check matrix, CSC.
        n_P: number of Pauli mechanisms, the block never trimmed.
        channel_llr: float32 `[n_mech]` the shot's channel LLRs.
        thr: the frozen test's threshold.
        always: build the view even when nothing is frozen.

    Returns:
        A dict of C-ready arrays plus `keep`, int64 `[n_keep]` the
        trimmed-to-global mechanism map; None when nothing is frozen, unless
        `always`.

    """
    cl = np.asarray(channel_llr, dtype=np.float32)
    keep = np.concatenate(
        [np.arange(n_P, dtype=np.int64), np.flatnonzero(cl[n_P:] < thr) + n_P]
    )
    if keep.size == cl.size and not always:
        return None
    Ht = sp.csr_matrix(H_csc[:, keep])
    # Cast once per view, not per leg. The int32 cast cannot wrap: the engine's
    # graph refuses 2**31 nonzeros (`bp.check_kernel_graph`).
    indptr = np.ascontiguousarray(Ht.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(Ht.indices, dtype=np.int32)
    return {
        "kind": "trim",
        "keep": keep,
        "n_mech": int(keep.size),
        "nnz": int(Ht.nnz),
        "H": Ht,
        "indptr": indptr,
        "indices": indices,
        "indptr_p": indptr.ctypes.data_as(INT_PTR),
        "indices_p": indices.ctypes.data_as(INT_PTR),
    }


def ladder_view(
    H_csc: sp.csc_matrix,
    lc: PackedLadder,
    channel_llr: npt.ArrayLike,
    *,
    thr: float = FROZEN_THR,
) -> View:
    """
    Build `trim_view` plus the packed factor graph re-indexed into its
    mechanism space (`num_mech = n_P + n_active_loss`).

    The view keeps the wires the shot lost. A wire of two or more rounds is
    kept if any of its commons or member mechanisms survives the trim; its
    trimmed commons and member mechanisms are dropped, and so is a member with
    no mechanism left. A one-round wire is kept only when every member
    mechanism survives; a memberless one a correlated pair ends on, when its
    loss flag is up. Every probability is the graph's own.

    Args:
        H_csc: `[n_det, n_mech]` the kernels' check matrix, CSC.
        lc: the packed factor graph (`pack_ladder`).
        channel_llr: float32 `[n_mech]` the shot's channel LLRs.
        thr: the frozen test's threshold.

    Returns:
        The trimmed view with the shot's graph (`graph`: the `LadderGraph` and its
        arrays), its all-round columns, the graph's wires it kept (`wire_live`),
        the rounds of its chains (`rungs`, the sweep's work), and the shot's
        active correlated pairs (`patch`: the `PatchGraph` and its arrays; None
        without one).

    """
    nP = lc["n_P"]
    g: FactorGraph = lc["graph"]
    cl = np.asarray(channel_llr, dtype=np.float32)
    # never None: `always` builds the view whatever is frozen
    base = cast("View", trim_view(H_csc, nP, cl, thr=thr, always=True))
    keep = base["keep"]
    live = keep[nP:]
    # global -> trimmed, -1 for dropped
    g2t = np.full(cl.size, -1, dtype=np.int32)
    g2t[keep] = np.arange(keep.size, dtype=np.int32)

    rounds_of = np.diff(g.round_ptr)
    round_wire, member_round = lc["round_wire"], lc["member_round"]
    edge_member = lc["edge_member"]
    edge_round = member_round[edge_member]
    t_edge = g2t[g.member_mechs]
    t_common = g2t[g.common_mech]
    alive_e, alive_c = t_edge >= 0, t_common >= 0

    def per_wire(rounds: npt.NDArray[Any]) -> npt.NDArray[np.int64]:
        return np.bincount(round_wire[rounds], minlength=g.num_wires)

    edges = per_wire(edge_round)
    left = per_wire(edge_round[alive_e])
    wire_live = np.where(
        rounds_of >= 2,
        left + per_wire(lc["common_round"][alive_c]) > 0,
        (edges > 0) & (left == edges),
    )
    for w, cols in zip(lc["flag_wires"], lc["flag_cols"]):
        wire_live[w] = bool((g2t[cols] >= 0).any())
    round_keep = wire_live[round_wire]
    new_round = np.cumsum(round_keep) - 1  # the kept rounds keep their order
    n_kept = int(round_keep.sum())
    edge_keep = alive_e & round_keep[edge_round]
    member_keep = np.bincount(edge_member[edge_keep], minlength=member_round.size) > 0
    common_keep = alive_c & round_keep[lc["common_round"]]

    def ptr(counts: npt.NDArray[Any], n: int) -> npt.NDArray[np.int32]:
        p = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts, out=p[1:])
        return p

    def per_round(of_round: npt.NDArray[Any]) -> npt.NDArray[np.int32]:
        return ptr(np.bincount(new_round[of_round], minlength=n_kept), n_kept)

    n_member = int(member_keep.sum())
    new_member = np.cumsum(member_keep) - 1
    graph = ladder_graph(
        {
            "round_ptr": np.concatenate([[0], np.cumsum(rounds_of[wire_live])]),
            "round_P": g.round_P[round_keep],
            "round_p_empty": g.round_p_empty[round_keep],
            "common_ptr": per_round(lc["common_round"][common_keep]),
            "common_mech": t_common[common_keep],
            "common_p": g.common_p[common_keep],
            "member_ptr": per_round(member_round[member_keep]),
            "member_p": g.member_p[member_keep],
            "member_mech_ptr": ptr(
                np.bincount(new_member[edge_member[edge_keep]], minlength=n_member),
                n_member,
            ),
            "member_mechs": t_edge[edge_keep],
            "member_mech_p": g.member_mech_p[edge_keep],
        },
        g.max_rounds,
        g.max_members,
        g.max_dummy,
    )
    t_all = g2t[g.all_mech]

    def C(a: npt.ArrayLike, d: npt.DTypeLike) -> npt.NDArray[Any]:
        return np.ascontiguousarray(a, dtype=d)

    view = {
        **base,
        "kind": "ladder",
        "n_P": nP,
        "graph": graph,
        "max_rounds": g.max_rounds,
        "max_members": g.max_members,
        "max_dummy": g.max_dummy,
        "all_mechs": C(t_all[t_all >= 0], np.int32),
        "all_llr": C(g.all_llr[t_all >= 0], np.float32),
        "static_loss_prior": C(cl[live], np.float32),
        "wire_live": np.flatnonzero(wire_live),
        "rungs": int(rounds_of[wire_live & (rounds_of >= 2)].sum()),
        # (PatchGraph, arrays) or None; the arrays keep the struct's pointers
        # alive while the view is decoded
        "patch": None,
    }
    if g.corr is not None:
        wire_new = np.full(g.num_wires, -1, dtype=np.int64)
        wire_new[wire_live] = np.arange(int(wire_live.sum()))
        view["patch"] = shot_patch_graph(g.corr.restrict(wire_new))
    return view


def sweep_scratch(view: View) -> npt.NDArray[np.float32]:
    """
    Allocate one leg's sweep scratch for a ladder view; legs never share it.

    Args:
        view: the shot's ladder view.

    Returns:
        float32 scratch sized for the view's graph widths.

    """
    return _sweep_scratch(view["max_rounds"], view["max_members"], view["max_dummy"])


def trim(view: View, a: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """
    Restrict a full-width per-mechanism array to the view's mechanisms.

    Args:
        view: the shot's view.
        a: `[n_mech]` the array, in the full mechanism space.

    Returns:
        float32 `[n_keep]` its entries on the view's mechanisms, C-contiguous.

    """
    return np.ascontiguousarray(np.asarray(a)[view["keep"]], dtype=np.float32)


def untrim(view: View, llr: npt.ArrayLike, n_mech: int) -> npt.NDArray[np.float32]:
    """
    Place a trimmed leg's posterior back in full mechanism space.

    Args:
        view: the shot's view.
        llr: float32 `[n_keep]` the posterior on the view's mechanisms.
        n_mech: number of mechanisms of the full space.

    Returns:
        float32 `[n_mech]` the posterior; dropped mechanisms read `BIG_LLR`
        (confident "no error"), so a correction never includes one.

    """
    full = np.full(n_mech, BIG_LLR, dtype=np.float32)
    full[view["keep"]] = llr
    return full


__all__ = [
    "ladder_view",
    "pack_ladder",
    "sweep_scratch",
    "trim",
    "trim_view",
    "untrim",
]
