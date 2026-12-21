"""
Group windows into kinds: one decoder instance per kind, not per window.

A window's decoding problem depends only on its neighborhood, so on a periodic
circuit every body window is the same problem and the number of kinds is
bounded at any length. QEC-Atom's layouts give three kinds: the prologue
window (state preparation), the body windows, and the epilogue window (final
readout). A window near an end can form a kind of its own (`assign_kinds`).

Windows of one kind are equal up to a permutation of their Pauli mechanisms,
since stim emits DEM errors in first-appearance order; matching by index would
decode a window with another's priors on the wrong mechanisms. Mechanisms are
matched by content (rows, observables, prior, whether the window commits it,
soft-merge twins), and every array the decoder reads is then checked equal
under the permutation; a mismatch after a match raises. Loss mechanisms are
never permuted, since the loss structure indexes them. The measurement-keyed
fields (`MEAS_KEYED_FIELDS`) are not compared: they differ between windows of
one kind, and only the per-shot masking reads them, on each window's own
context.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import OPTIONAL_FIELDS, DemContext

if TYPE_CHECKING:
    from alg_decoder.dem_tools.windows.graphs import WindowGraph

#: The fields indexed by Pauli mechanism: compared under the kind's
#: permutation.
PAULI_FIELDS = ("pauli_p", "pauli_llr")
#: Every loss-model field a decoder instance bakes in, compared unpermuted.
LOSS_MODEL_FIELDS = (
    "cond_llr",
    "mech_kind",
    "loc_mech_start",
    "loc_mech_end",
    "mech_of_edge",
    "edge_probs",
    "loc_slot",
    "loc_prior",
    "loc_hazard",
    "loc_share",
    "round_ptr",
    "round_lo",
    "round_hi",
    "wire_pre_prior",
    "round_prior",
    "round_P",
    "cell_ptr",
    "cell_prior",
    "round_p_empty",
    "common_round",
    "common_mech",
    "common_p",
    "member_ptr",
    "member_loc_ptr",
    "member_locs",
    "member_mech_ptr",
    "member_mechs",
    "member_p",
    "member_mech_p",
    "all_mech",
    "all_p",
    "corr_loc",
    "corr_wire",
    "corr_p3",
    "corr_logF",
    "corr_frac",
    "corr_logF_cell",
    "model",
)
#: The fields keyed by absolute measurement: not compared across a kind, and
#: hashed for every window by `plan.WindowPlan.fingerprint`.
MEAS_KEYED_FIELDS = ("mech_meas", "loc_meas", "wire_meas", "all_meas")


#: Every `DemContext` field is either compared across a kind
#: (`assert_same_kind`) or not: H / L (compared as the window graph),
#: measurement-keyed fields, counts, the whole DEM's fields, and stamps.
#: Checked at import, so a new field cannot go unclassified.
_KIND_COMPARED = frozenset(
    {*PAULI_FIELDS, *LOSS_MODEL_FIELDS, "twin_pairs", "det_check_type"}
)
_KIND_NOT_COMPARED = frozenset(
    {
        "H_csr",
        "L_csr",
        *MEAS_KEYED_FIELDS,
        "num_mech_pauli",
        "num_mech",
        "num_measurements",
        "num_detectors",
        "num_observables",
        "num_unheralded_loss",  # the whole DEM's (`windows.context.restrict`)
        "circuit_sha256",
        "lost_readout",
        # anti-commons: empty in every window (`windows.context.restrict`
        # refuses a DEM that has them)
        *OPTIONAL_FIELDS,
    }
)


def _check_field_partition() -> None:
    ctx = {f.name for f in dataclasses.fields(DemContext)}
    if ctx != _KIND_COMPARED | _KIND_NOT_COMPARED:
        raise AssertionError(
            "windows.kinds does not account for DemContext field(s) "
            f"{sorted(ctx ^ (_KIND_COMPARED | _KIND_NOT_COMPARED))}: compare each "
            "one a decoder reads in assert_same_kind, and list it"
        )


@dataclass
class WindowKindMap:
    """
    How window `index` is decoded by its kind's shared instance.

    Rows need no map: they correspond in order (checked).

    Attributes:
        index: the window.
        kind: the kind whose shared instance decodes it.
        perm: int64 `[n_mech_window]`, `perm[k]` is the window-local mechanism
            playing the kind's mechanism `k`, so a window-local array `x` is
            presented to the decoder as `x[..., perm]` and a kind-local
            correction `c` is returned as `local[..., perm] = c`.

    """

    index: int
    kind: int
    perm: npt.NDArray[np.int64]


#: A mechanism's content, what `match_columns` pairs mechanisms by: its rows,
#: its observables, its prior, whether the window commits it, its twins.
_ColumnKey = tuple[tuple[int, ...], tuple[int, ...], float, bool, tuple[int, ...]]


def _twins_by_pauli(pairs: npt.ArrayLike) -> dict[int, list[int]]:
    """
    Group twin pairs by their Pauli mechanism.

    Args:
        pairs: int64 `[n, 2]` (Pauli, loss) mechanism pairs.

    Returns:
        `{Pauli mechanism: [its twin loss mechanisms]}`.

    """
    out: dict[int, list[int]] = {}
    for j, c in np.asarray(pairs, dtype=np.int64).reshape(-1, 2).tolist():
        out.setdefault(j, []).append(c)
    return out


def _column_keys(
    graph: WindowGraph, commit_mask: npt.NDArray[np.bool_], ctx: DemContext
) -> list[_ColumnKey]:
    # L is part of a mechanism's identity: the stages vote on logical cosets
    # through L, so mechanisms differing only in L must not be paired. So are
    # a Pauli mechanism's twins: mechanisms alike in the window can differ
    # outside it, and a soft-merging instance reads which is a twin.
    # A window's context always carries its twin pairs (`windows.context`).
    twins = _twins_by_pauli(cast(npt.NDArray[np.int64], ctx.twin_pairs))
    Hc = graph.H.tocsc()
    Lc = graph.L.tocsc()
    # exact: window priors are float64 Pauli priors and a constant for loss
    # mechanisms, so they agree across machines (`_same` is for the rest)
    pri = np.asarray(graph.priors, dtype=np.float64)
    return [
        (
            tuple(Hc.indices[Hc.indptr[k] : Hc.indptr[k + 1]].tolist()),
            tuple(Lc.indices[Lc.indptr[k] : Lc.indptr[k + 1]].tolist()),
            float(pri[k]),
            bool(commit_mask[k]),
            tuple(twins.get(k, ())),
        )
        for k in range(Hc.shape[1])
    ]


def _commit_mask(graph: WindowGraph) -> npt.NDArray[np.bool_]:
    m = np.zeros(graph.mechs.size, dtype=bool)
    m[np.searchsorted(graph.mechs, graph.commit_mechs)] = True
    return m


def match_columns(
    rep: WindowGraph,
    rep_ctx: DemContext,
    graph: WindowGraph,
    ctx: DemContext,
) -> npt.NDArray[np.int64] | None:
    """
    The permutation making `graph` equal to `rep`, or None if there is none.

    Mechanisms with equal keys are interchangeable for the decoder and are
    paired in order of appearance, which maps an unpermuted block to itself
    (the loss-block check relies on this).

    Args:
        rep: the kind representative's window graph.
        rep_ctx: the representative's window context.
        graph: the window's graph.
        ctx: the window's context.

    Returns:
        int64 `[n_mech_window]`, the window-local mechanism playing each of the
        representative's (`WindowKindMap.perm`); None when the shapes, the
        Pauli mechanism counts or the mechanisms' contents differ, or the loss
        block would be permuted.

    """
    if graph.H.shape != rep.H.shape or graph.H.nnz != rep.H.nnz:
        return None
    if int(ctx.num_mech_pauli) != int(rep_ctx.num_mech_pauli):
        return None
    slots: dict[_ColumnKey, list[int]] = {}
    for k, key in enumerate(_column_keys(graph, _commit_mask(graph), ctx)):
        slots.setdefault(key, []).append(k)
    heads = {key: 0 for key in slots}
    perm = np.empty(rep.H.shape[1], dtype=np.int64)
    for k, key in enumerate(_column_keys(rep, _commit_mask(rep), rep_ctx)):
        s = slots.get(key)
        if s is None or heads[key] >= len(s):
            return None
        perm[k] = s[heads[key]]
        heads[key] += 1

    n_P = int(rep_ctx.num_mech_pauli)
    if not np.array_equal(perm[n_P:], np.arange(n_P, perm.size)):
        return None  # a permuted loss block: refused, see the module docstring
    return perm


def assert_same_kind(
    rep: WindowGraph,
    rep_ctx: DemContext,
    graph: WindowGraph,
    ctx: DemContext,
    perm: npt.NDArray[np.int64],
) -> None:
    """
    Check that everything one decoder instance bakes in is identical under
    `perm`.

    Redundant with the match by design: it checks the arrays the decoder is
    handed, namely the per-mechanism fields under `perm`, the detectors' check
    types (rows are not permuted), and the unpermuted loss model.

    Args:
        rep: the kind representative's window graph.
        rep_ctx: the representative's window context.
        graph: the window's graph.
        ctx: the window's context.
        perm: the window-local mechanism playing each of the representative's
            (`match_columns`).

    Raises:
        ValueError: Naming the first field that differs.

    """
    _assert_columns_match(rep, rep_ctx, graph, ctx, perm)
    # the rows are not permuted: a split stage reads the kind's check types
    a, b = rep_ctx.det_check_type, ctx.det_check_type
    if (a is None) != (b is None) or (
        a is not None and not np.array_equal(np.asarray(a), np.asarray(b))
    ):
        raise ValueError(
            f"window {graph.spec.index}: detector check types differ from its kind's"
        )
    diff = loss_model_differs(rep_ctx, ctx)
    if diff:
        raise ValueError(f"window {graph.spec.index}: {diff}")


def _assert_columns_match(
    rep: WindowGraph,
    rep_ctx: DemContext,
    graph: WindowGraph,
    ctx: DemContext,
    perm: npt.NDArray[np.int64],
) -> None:
    """
    Check H, L, priors, Pauli LLRs, commit mechanisms and soft-merge twins
    against the representative's under `perm`.
    """
    if (graph.H[:, perm] != rep.H).nnz:
        raise ValueError(f"window {graph.spec.index}: H differs from its kind's")
    if graph.L.shape != rep.L.shape or (graph.L[:, perm] != rep.L).nnz:
        raise ValueError(f"window {graph.spec.index}: L differs from its kind's")
    if not _same(np.asarray(graph.priors)[perm], np.asarray(rep.priors)):
        raise ValueError(f"window {graph.spec.index}: priors differ from its kind's")
    n_P = int(rep_ctx.num_mech_pauli)
    for f in PAULI_FIELDS:
        if not _same(
            np.asarray(getattr(ctx, f))[perm[:n_P]], np.asarray(getattr(rep_ctx, f))
        ):
            raise ValueError(f"window {graph.spec.index}: {f} differs")
    if not np.array_equal(_commit_mask(graph)[perm], _commit_mask(rep)):
        raise ValueError(f"window {graph.spec.index}: commit mechanisms differ")
    if not np.array_equal(_kind_twins(ctx, perm), _kind_twins(rep_ctx, None)):
        # every window of a kind holds the same twin pairs, up to `perm`
        raise ValueError(f"window {graph.spec.index}: soft-merge twin pairs differ")


def loss_model_differs(rep_ctx: DemContext, ctx: DemContext) -> str | None:
    """
    Find the first loss-model field (`LOSS_MODEL_FIELDS`) differing from the
    representative's, compared without permutation.

    Args:
        rep_ctx: The kind representative's window context.
        ctx: The window's context.

    Returns:
        A description of the first difference, or None.

    """
    for f in LOSS_MODEL_FIELDS:
        if not _same(np.asarray(getattr(ctx, f)), np.asarray(getattr(rep_ctx, f))):
            return f"loss-model field {f} differs"
    return None


#: Relative tolerance for float fields: a few float32 ulps, for DEMs built on
#: another machine; a real mismatch is far larger.
RTOL = 1e-6


def _same(x: npt.NDArray[Any], y: npt.NDArray[Any]) -> bool:
    """Equal shape and dtype; floats within `RTOL`, everything else exactly."""
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.kind == "f":
        return bool(np.allclose(x, y, rtol=RTOL, atol=0.0, equal_nan=True))
    return bool(np.array_equal(x, y))


def _kind_twins(
    ctx: DemContext, perm: npt.NDArray[np.int64] | None
) -> npt.NDArray[np.int64]:
    """
    A window's twin pairs in its kind's mechanism order (`perm`; None: the
    identity), sorted.
    """
    pairs: npt.NDArray[np.int64] = np.asarray(ctx.twin_pairs, dtype=np.int64).reshape(
        -1, 2
    )
    if perm is not None:
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        pairs = inv[pairs]
    return cast(npt.NDArray[np.int64], pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))])


def assign_kinds(
    graphs: Sequence[WindowGraph], ctxs: Sequence[DemContext]
) -> tuple[list[int], list[WindowKindMap]]:
    """
    Group windows into kinds.

    First-fit against the existing representatives, in window order, so a
    kind's representative is its earliest window and its `perm` is the
    identity. A window joins a kind when its mechanisms and its loss model
    both match the representative's; otherwise it starts a new kind. On
    QEC-Atom's layouts every body window is one kind.

    Args:
        graphs: Each window's graph, in window order.
        ctxs: Each window's `DemContext`.

    Returns:
        The representative window of each kind, and each window's map.

    Raises:
        ValueError: When matched mechanisms differ in a per-mechanism field
            (`assert_same_kind`): `match_columns` paired them wrongly.

    """
    reps: list[int] = []
    maps: list[WindowKindMap] = []
    for g, c in zip(graphs, ctxs):
        for kind, r in enumerate(reps):
            perm = match_columns(graphs[r], ctxs[r], g, c)
            if perm is None or loss_model_differs(ctxs[r], c):
                continue
            assert_same_kind(graphs[r], ctxs[r], g, c, perm)
            maps.append(WindowKindMap(g.spec.index, kind, perm))
            break
        else:
            reps.append(g.spec.index)
            maps.append(
                WindowKindMap(
                    g.spec.index, len(reps) - 1, np.arange(g.H.shape[1], dtype=np.int64)
                )
            )
    return reps, maps


_check_field_partition()
