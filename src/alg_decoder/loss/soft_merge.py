"""
The soft-conditional merge's plan: which Pauli mechanisms have a loss twin,
and which twin each merges into on a shot.

A twin is a loss mechanism identical in H and L to a Pauli mechanism: one
mechanism with two variables once the loss is live. By its place on the
factor graph (`twin_edges`):

- a plain twin (an all-round mechanism, or any loss mechanism of the linear
  model) merges by prior XOR: the Pauli is frozen and the twin takes the XOR
  of the two priors, which is exact (`PriorXorMerge`);
- a common twin: that common edge's factor becomes the soft conditional at
  its `common_p` (`gpu.kernels.sweep_soft`);
- a member twin: a binary symmetric channel on that plain member, or the soft
  conditional on that dummy's edge at its `member_mech_p`.

Per shot, each Pauli with a live twin merges into one of them: its first live
plain twin, else the lowest live common twin, else the lowest live member twin.
The choice depends only on the shot's live loss mechanisms, so the GPU kernels
re-derive it from the lane's prior: an edge is soft where its Pauli has no
earlier live twin. A twin with degenerate copies merges at its first node.

Twins are a property of the whole DEM: a window can hold Pauli and loss
mechanisms alike on its detectors that differ outside it. The DEM tools derive
the pairs once on the whole DEM and a window keeps those it holds. A window's
twin whose wire lies outside it is skipped (`SoftPlan.skipped`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import derive_twin_pairs
from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

Int64Array = npt.NDArray[np.int64]
#: The soft kernels' host tables (`soft_tables`), by name.
SoftTables = dict[str, npt.NDArray[Any]]

#: A twin's kind: a plain variable (merged by prior XOR), a common edge, a
#: member edge. GAUGE is a plain twin of any prior, not a gauge mechanism.
GAUGE, COMMON, EXCL = 0, 1, 2


@dataclasses.dataclass
class SoftPlan:
    """
    Per factor graph: every Pauli with a mergeable twin, and its twins in
    preference order.

    Attributes:
        n_P: number of Pauli mechanisms.
        pauli: int64 `[n_c]` the Pauli mechanisms with a mergeable twin.
        twin: int64 `[n_c, K]` their twins, global loss columns in preference
            order; -1 pads.
        kind: int8 `[n_c, K]` each twin's kind: GAUGE (plain) / COMMON / EXCL.
        edge: int64 `[n_c, K]` each twin's edge: COMMON an index of the
            graph's `common_mech`, EXCL of its `member_mechs`; -1 for GAUGE.
        skipped: number of twins the merge does not place (a window's, on no
            node there and not all-round).

    """

    n_P: int
    pauli: Int64Array
    twin: Int64Array
    kind: npt.NDArray[np.int8]
    edge: Int64Array
    skipped: int

    def __post_init__(self) -> None:
        # loss mechanism -> its (Pauli row, preference position) pairs, as CSR
        r_idx, k_idx = np.nonzero(self.twin >= 0)
        loss = self.twin[r_idx, k_idx] - self.n_P
        order = np.argsort(loss, kind="stable")
        self._by_loss = (loss[order], r_idx[order], k_idx[order])

    def first_entries(
        self, shots: npt.ArrayLike, columns: npt.ArrayLike
    ) -> tuple[Int64Array, Int64Array, Int64Array]:
        """
        Find each Pauli's first live twin from the live loss entries alone.

        Args:
            shots: int `[n_live]` the shot of each live loss entry.
            columns: int `[n_live]` its loss column.

        Returns:
            `(b, c, k)`: the (shot, Pauli) pairs with a live twin, in
            row-major order, and the first live twin's preference position;
            equal to `np.nonzero(first < K)` and `first[b, c]` of
            `first_live`, without the dense `[n_shots, n_c]` array.

        """
        b_idx = np.asarray(shots, dtype=np.int64)
        c_idx = np.asarray(columns, dtype=np.int64)
        loss, r_of, k_of = self._by_loss
        lo = np.searchsorted(loss, c_idx, side="left")
        cnt = np.searchsorted(loss, c_idx, side="right") - lo
        total = int(cnt.sum())
        if not total:
            none = np.zeros(0, dtype=np.int64)
            return none, none.copy(), none.copy()
        pos = np.repeat(lo - (np.cumsum(cnt) - cnt), cnt) + np.arange(total)
        bb, rr, kk = np.repeat(b_idx, cnt), r_of[pos], k_of[pos]
        # the least position of each (shot, Pauli), the pairs in row-major order
        key = bb * int(self.twin.shape[0]) + rr
        order = np.lexsort((kk, key))
        key = key[order]
        lead = np.ones(key.size, dtype=bool)
        lead[1:] = key[1:] != key[:-1]
        at = order[lead]
        return bb[at], rr[at].astype(np.int64), kk[at].astype(np.int64)

    def first_live(self, live_loss: npt.ArrayLike) -> npt.NDArray[np.int16]:
        """
        Find each Pauli's first live twin.

        Args:
            live_loss: bool `[n_shots, n_loss_columns]`, True where the loss
                column is live.

        Returns:
            int16 `[n_shots, n_c]` each Pauli's first live twin's preference
            position, K where it has none.

        """
        live = np.asarray(live_loss, dtype=bool)
        n_shots = live.shape[0]
        n_c, K = self.twin.shape
        first = np.full((n_shots, n_c), K, dtype=np.int16)  # K: no live twin
        loss, r_of, k_of = self._by_loss
        b_idx, c_idx = np.nonzero(live)
        lo = np.searchsorted(loss, c_idx, side="left")
        hi = np.searchsorted(loss, c_idx, side="right")
        cnt = hi - lo
        if cnt.sum():
            bb = np.repeat(b_idx, cnt)
            # the ranges lo..hi of every live mechanism, concatenated in order
            pos = np.repeat(lo - (np.cumsum(cnt) - cnt), cnt) + np.arange(cnt.sum())
            np.minimum.at(first, (bb, r_of[pos]), k_of[pos].astype(np.int16))
        return first

    def choose(
        self, live_loss: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int8], Int64Array]:
        """
        Choose the twin each Pauli merges into, walking only live mechanisms.

        Args:
            live_loss: bool `[n_shots, n_loss_columns]`, True where the loss
                column is live.

        Returns:
            `(merged, kind, edge)`: bool `[n_shots, n_c]`, True where the Pauli
            merges; int8 `[n_shots, n_c]` the kind and int64 `[n_shots, n_c]`
            the edge of the twin it merges into, -1 where unmerged (and the
            edge -1 for a plain twin).

        """
        first = self.first_live(live_loss)
        n_c, K = self.twin.shape
        n_shots = first.shape[0]
        merged = first < K
        k = np.minimum(first, K - 1).astype(np.int64)
        rows = np.broadcast_to(np.arange(n_c), (n_shots, n_c))
        kind = np.where(merged, self.kind[rows, k], -1)
        edge = np.where(merged, self.edge[rows, k], -1)
        return merged, kind, edge


def _plain_mergeable(graph: FactorGraph, e: TwinEdges) -> npt.NDArray[np.bool_]:
    """
    Which of `e`'s twins a prior XOR merges: a plain twin (on no edge) that is
    an all-round mechanism, or any twin of the linear model (a graph with no
    wire), whose loss mechanisms are all plain variables.
    """
    plain: npt.NDArray[np.bool_] = e.kind == GAUGE
    if not graph.num_wires:
        return plain
    return plain & np.isin(e.twin, graph.all_mech)


def soft_plan(graph: FactorGraph, pairs: npt.ArrayLike) -> SoftPlan:
    """
    Build the plan on a factor graph.

    Args:
        graph: the decoder's factor graph.
        pairs: int64 `[n, 2]` its DEM's twin pairs (`FactorGraph.twin_pairs`).

    Returns:
        The plan.

    Raises:
        ValueError: If a loss mechanism is the twin of two Paulis.

    """
    e = twin_edges(graph, pairs)
    plain = _plain_mergeable(graph, e)
    placed = plain | (e.kind != GAUGE)
    twins, n_twin = np.unique(e.twin[placed], return_counts=True)
    if (n_twin > 1).any():
        raise ValueError(
            f"loss mechanism {int(twins[n_twin > 1][0])} is the twin of "
            f"{int(n_twin.max())} Pauli mechanisms: the merge needs one"
        )
    rows: dict[int, list[tuple[int, int, int, int]]] = {}
    for j, c, k, edge, ok in zip(
        e.pauli.tolist(), e.twin.tolist(), e.kind.tolist(), e.edge.tolist(),
        placed.tolist(),
    ):  # fmt: skip
        if ok:
            # preference: plain, then common, then member twins, each by column
            rows.setdefault(j, []).append((k, c, k, edge))
    pauli = sorted(rows)
    K = max((len(r) for r in rows.values()), default=1)
    n_c = len(pauli)
    twin = np.full((n_c, K), -1, dtype=np.int64)
    kind = np.full((n_c, K), GAUGE, dtype=np.int8)
    edge = np.full((n_c, K), -1, dtype=np.int64)
    for r, j in enumerate(pauli):
        row = sorted(rows[j])
        twin[r, : len(row)] = [x[1] for x in row]
        kind[r, : len(row)] = [x[2] for x in row]
        edge[r, : len(row)] = [x[3] for x in row]
    return SoftPlan(
        n_P=int(graph.num_mech_pauli),
        pauli=np.asarray(pauli, dtype=np.int64),
        twin=twin,
        kind=kind,
        edge=edge,
        skipped=int((~placed).sum()),
    )


@dataclasses.dataclass
class FullMerge:
    """
    The merge's `full` level: each Pauli with a live twin is frozen, whatever
    its twin's kind. A plain first twin takes the XOR of the two priors here;
    the soft kernels (`gpu.kernels.sweep_soft`) soften a common or member
    edge, found from the same liveness in the lane's prior.

    Attributes:
        plan: the graph's plan.

    """

    plan: SoftPlan

    @classmethod
    def of(cls, graph: FactorGraph) -> FullMerge:
        """
        Build the full merge on a factor graph.

        Args:
            graph: the decoder's factor graph.

        Returns:
            The merge, on `soft_plan(graph, graph.twin_pairs)`.

        """
        return cls(soft_plan(graph, graph.twin_pairs))

    def tables(self, graph: FactorGraph, *, prior_scale: float = 1.0) -> SoftTables:
        """
        Build the soft kernels' tables.

        Args:
            graph: the factor graph the plan is of.
            prior_scale: the stage's prior scale (`soft_tables`).

        Returns:
            `soft_tables(self.plan, graph, prior_scale=prior_scale)`.

        """
        return soft_tables(self.plan, graph, prior_scale=prior_scale)

    def apply(
        self, channel_llr: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float32], Int64Array]:
        """
        Freeze each merged Pauli; a Pauli whose first live twin is plain
        hands the twin the XOR of the two priors first.

        Args:
            channel_llr: float `[n_shots, n_mech]` the shots' channel LLRs, in
                the graph's columns.

        Returns:
            `(llr, merges)`: float32 `[n_shots, n_mech]` a copy of the channel
            LLRs with each merged Pauli frozen at BIG_LLR and each plain first
            twin at the XOR, and int64 `[n_shots]` each shot's merge count.

        """
        llr = np.array(channel_llr, dtype=np.float32, copy=True)
        plan = self.plan
        first = plan.first_live(llr[:, plan.n_P :] < FROZEN_THR)
        b, c = np.nonzero(first < plan.twin.shape[1])
        k = first[b, c].astype(np.int64)
        plain = plan.kind[c, k] == GAUGE
        pb, pc = b[plain], c[plain]
        t, j = plan.twin[pc, k[plain]], plan.pauli[pc]
        # each loss mechanism is one Pauli's twin (`soft_plan`): no (shot, twin) twice
        llr[pb, t] = xor_llr(llr[pb, j], llr[pb, t])
        llr[b, plan.pauli[c]] = np.float32(BIG_LLR)
        return llr, np.bincount(b, minlength=llr.shape[0])


def soft_tables(
    plan: SoftPlan, graph: FactorGraph, *, prior_scale: float = 1.0
) -> SoftTables:
    """
    Build the soft kernels' tables (`gpu.kernels.sweep_soft`) as host arrays.

    Per edge (each common, each member edge): the p1 of the Pauli it would
    merge (0: none) and, as a CSR, that Pauli's earlier twins. p1 is the
    Pauli's prior as this stage sees it: its LLR scaled by `prior_scale` and
    clipped as `gpu.stage.ScaledPrior` does.

    Args:
        plan: a `SoftPlan` of `graph`.
        graph: the factor graph.
        prior_scale: the stage's prior scale (1: none).

    Returns:
        Per edge family `<f>` in "c" (the commons, `common_mech`'s order) and
        "x" (the member edges, `member_mechs`'): `p1<f>` float32 `[n_edge]`,
        `ptr<f>` int32 `[n_edge + 1]` and `col<f>` int32 `[nnz]`, the earlier
        twins' CSR.

    """
    from alg_decoder.contract import LADDER_MAX_OUT

    base = np.asarray(graph.channel_llr_base, dtype=np.float64)[plan.pauli]
    if prior_scale != 1.0:
        base = np.clip(base * float(prior_scale), -LADDER_MAX_OUT, LADDER_MAX_OUT)
    p1 = (1.0 / (1.0 + np.exp(base))).astype(np.float32)
    sizes = {COMMON: int(graph.common_mech.size), EXCL: int(graph.member_mechs.size)}
    out: SoftTables = {}
    for name, kind in (("c", COMMON), ("x", EXCL)):
        n = sizes[kind]
        tab = np.zeros(n, dtype=np.float32)
        blockers: list[list[int]] = [[] for _ in range(n)]
        r_idx, k_idx = np.nonzero((plan.kind == kind) & (plan.twin >= 0))
        for r, k in zip(r_idx.tolist(), k_idx.tolist()):
            e = int(plan.edge[r, k])
            tab[e] = p1[r]
            blockers[e] = plan.twin[r, :k].tolist()
        ptr = np.zeros(n + 1, dtype=np.int32)
        ptr[1:] = np.cumsum([len(b) for b in blockers])
        col = np.asarray([c for b in blockers for c in b], dtype=np.int32)
        out[f"p1{name}"], out[f"ptr{name}"], out[f"col{name}"] = tab, ptr, col
    return out


# The twins on the factor graph.


def twin_pairs_of(dem: DemContext) -> Int64Array:
    """
    Read a DEM's twin pairs: its own (`DemContext.twin_pairs`), or, when it
    carries none, derived from its H and L (`derive_twin_pairs`).

    Args:
        dem: The whole DEM's context.

    Returns:
        int64 `[n, 2]` (Pauli, loss) pairs, global mechanism indices.

    """
    if dem.twin_pairs is not None:
        return np.asarray(dem.twin_pairs, dtype=np.int64).reshape(-1, 2)
    return derive_twin_pairs(dem)


@dataclasses.dataclass(frozen=True)
class TwinEdges:
    """
    Each twin pair's place on the factor graph.

    Attributes:
        pauli: int64 `[n]` each pair's Pauli mechanism.
        twin: int64 `[n]` its loss twin (a global mechanism of the DEM).
        kind: int8 `[n]` GAUGE: a plain variable, merged by prior XOR (an
            all-round mechanism, or a linear model's loss mechanism); COMMON:
            a common edge; EXCL: a member's edge (a plain member, or a dummy's
            edge to that mechanism).
        edge: int64 `[n]` the edge: COMMON an index of `common_mech`, EXCL of
            `member_mechs`; -1 for GAUGE.

    """

    pauli: Int64Array
    twin: Int64Array
    kind: npt.NDArray[np.int8]
    edge: Int64Array


def twin_edges(graph: FactorGraph, pairs: npt.ArrayLike) -> TwinEdges:
    """
    Map each twin pair to the factor-graph edge of the twin's own column (a
    mechanism with degenerate copies: its first node), or none.

    Args:
        graph: The decoder's factor graph.
        pairs: int64 `[n, 2]` (Pauli, loss) twin pairs of its DEM.

    Returns:
        The pairs' edges.

    """
    p = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    common = np.full(graph.num_mech, -1, dtype=np.int64)
    common[graph.common_mech] = np.arange(graph.common_mech.size)
    member = np.full(graph.num_mech, -1, dtype=np.int64)
    member[graph.member_mechs] = np.arange(graph.member_mechs.size)
    on_common, on_member = common[p[:, 1]], member[p[:, 1]]
    kind = np.where(on_common >= 0, COMMON, np.where(on_member >= 0, EXCL, GAUGE))
    edge = np.where(on_common >= 0, on_common, on_member)
    return TwinEdges(p[:, 0].copy(), p[:, 1].copy(), kind.astype(np.int8), edge)


def check_twins_on_nodes(graph: FactorGraph, pairs: npt.ArrayLike) -> None:
    """
    Refuse a ladder DEM with a twin the merge cannot place: a loss mechanism
    on a wire the DEM holds, on no ladder node and not all-round.

    A linear DEM is never refused (every twin is plain). A twin whose wire
    lies outside a window is not refused; the merge skips it (`soft_plan`).

    Args:
        graph: The whole DEM's factor graph.
        pairs: int64 `[n, 2]` its twin pairs (`twin_pairs_of`).

    Raises:
        ValueError: If a twin of a ladder DEM is on no node and not all-round.

    """
    if not graph.num_wires:  # the linear model: every twin is plain
        return
    e = twin_edges(graph, pairs)
    plain = e.twin[e.kind == GAUGE]
    plain = plain[~np.isin(plain, graph.all_mech)]
    n_P = graph.num_mech_pauli
    bad = plain[np.isin(graph.mech_meas[plain - n_P], graph.wire_meas)]
    if bad.size:
        raise ValueError(
            f"loss mechanism {int(bad[0])} is a twin on no ladder node and not "
            "an all-round mechanism: the soft merge has nothing to merge its "
            "Pauli into"
        )


def xor_llr(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """
    The LLR of the XOR of two independent bits of LLRs a and b (the tanh
    rule): 2 atanh(tanh(a / 2) tanh(b / 2)). 0 when either is 0, as a 1/2
    prior XOR anything is 1/2.
    """
    t = np.tanh(np.asarray(a, np.float64) / 2.0) * np.tanh(
        np.asarray(b, np.float64) / 2.0
    )
    return cast("npt.NDArray[np.float32]", (2.0 * np.arctanh(t)).astype(np.float32))


@dataclasses.dataclass
class PriorXorMerge:
    """
    The merge's `gauge` level: the merge of the factor graph's plain twins.

    On a shot where a Pauli has a live plain twin, the Pauli is frozen and its
    first live plain twin takes the XOR of the two priors. This is exact: the
    two are one mechanism, which fires iff exactly one of them does.

    Attributes:
        pauli: int64 `[n_g]` the Paulis with a plain twin.
        ptr: int64 `[n_g + 1]` CSR pointers over `mechs`.
        mechs: int64 their plain twins, in pair order.

    """

    pauli: Int64Array
    ptr: Int64Array
    mechs: Int64Array

    @classmethod
    def of(cls, graph: FactorGraph, pairs: npt.ArrayLike) -> PriorXorMerge:
        """
        Build the merge of a factor graph's plain twins.

        Args:
            graph: The decoder's factor graph.
            pairs: int64 `[n, 2]` its DEM's twin pairs, in any order.

        Returns:
            The merge.

        """
        e = twin_edges(graph, pairs)
        plain = np.flatnonzero(_plain_mergeable(graph, e))
        # each Pauli's twins as one run, in pair order
        plain = plain[np.argsort(e.pauli[plain], kind="stable")]
        pauli, start = np.unique(e.pauli[plain], return_index=True)
        ptr = np.append(start, plain.size).astype(np.int64)
        return cls(pauli, ptr, e.twin[plain].copy())

    def tables(self, graph: FactorGraph, *, prior_scale: float = 1.0) -> None:
        """Build no kernel tables: the prior XOR is the whole merge."""
        return None

    def apply(
        self, channel_llr: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float32], Int64Array]:
        """
        Merge each Pauli into its first live plain twin.

        Args:
            channel_llr: float `[n_shots, n_mech]` the shots' channel LLRs.

        Returns:
            `(llr, merges)`: float32 `[n_shots, n_mech]` a copy of the channel
            LLRs, each merged Pauli frozen at BIG_LLR and its twin at the
            XOR of the two priors; int64 `[n_shots]` each shot's merge count.

        """
        llr = np.array(channel_llr, dtype=np.float32, copy=True)
        merges = np.zeros(llr.shape[0], dtype=np.int64)
        for g, j in enumerate(self.pauli.tolist()):
            twins = self.mechs[self.ptr[g] : self.ptr[g + 1]]
            live = llr[:, twins] < FROZEN_THR
            b = np.flatnonzero(live.any(axis=1))
            first = twins[np.argmax(live[b], axis=1)]
            llr[b, first] = xor_llr(llr[b, j], llr[b, first])
            llr[b, j] = np.float32(BIG_LLR)
            merges[b] += 1
        return llr, merges


__all__ = [
    "COMMON",
    "EXCL",
    "FullMerge",
    "GAUGE",
    "PriorXorMerge",
    "SoftPlan",
    "SoftTables",
    "TwinEdges",
    "check_twins_on_nodes",
    "soft_plan",
    "soft_tables",
    "twin_edges",
    "twin_pairs_of",
]
