"""
Where a ladder factor graph is not exact: four checks on the graph
`loss.graph.factor_graph` builds, after the correlation split if any.

1. Degenerate mechanisms: a loss mechanism on two or more nodes of its wire
   (commons, anti-commons, members); the graph copies it per node.
2. Inexact averages: a node whose probability averages one mechanism's edge
   probabilities p_{e,k} over several locations k (a single-mechanism member,
   a dummy's edge, a common, an anti-common, an all-round mechanism). The
   average is exact when every averaged p_{e,k} is equal. A single member of
   a one-round wire a correlated pair ends on averages nothing.
3. Patch cycles: the wires as vertices, each correlated pair an edge; the
   patches add no loop when this is a forest. `multi_patch` lists wires joined
   by several pairs; `girth` is the shortest cycle. Repeated syndrome rounds
   alone make the girth 4, so it is reported but not warned about.
4. Shared gate cells: a location two or more pairs end on, where each pair's
   factor treats the pairs as independent.

`factor_graph` logs a warning per check with a finding (`warn`);
`scripts/logic-factor-graphs/` writes the findings per circuit.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.loss.correlation import Correlation

logger = logging.getLogger(__name__)

#: The kinds of averaging node (check 2), each counted on its own.
AVERAGE_KINDS = ("member", "dummy_edge", "common", "all", "anti_common")


@dataclass(frozen=True)
class Degenerate:
    """A loss mechanism (loss-block index) on `num_nodes` nodes of `wire`."""

    wire: int
    mech: int
    num_nodes: int


@dataclass(frozen=True)
class InexactAverage:
    """
    A node averaging unequal p_{e,k} of a loss mechanism over `num_locs`
    locations: `kind` is one of `AVERAGE_KINDS`; `wire` is its wire, -1 for an
    all-round mechanism whose wire the graph lacks (a window's); `max_diff`
    is the largest p_{e,k} less the smallest.
    """

    kind: str
    wire: int
    mech: int
    num_locs: int
    max_diff: float


@dataclass(frozen=True)
class Diagnostics:
    """
    The four checks' findings (module docstring).

    Attributes:
        degenerate: check 1, per (wire, mechanism).
        num_averages: check 2, per kind (`AVERAGE_KINDS`), the nodes
            averaging over two or more locations.
        inexact: check 2, those whose average is not exact.
        multi_patch: check 3, `(wire, wire, number of pairs)` for every two
            wires joined by two or more pairs.
        girth: check 3, the shortest cycle of the patches' wire graph; None
            for a forest or without correlation patches.
        shared_cells: check 4, `(location, number of pair ends)` for every
            location two or more pairs end on.

    """

    degenerate: list[Degenerate]
    num_averages: dict[str, int]
    inexact: list[InexactAverage]
    multi_patch: list[tuple[int, int, int]]
    girth: int | None
    shared_cells: list[tuple[int, int]]


def _degenerate(lad: Any, round_wire: npt.NDArray[np.int64]) -> list[Degenerate]:
    """Check 1: each (wire, mechanism) over the commons, anti-commons, members."""
    member_round = np.repeat(np.arange(len(round_wire)), np.diff(lad.member_ptr))
    member_of_entry = np.repeat(
        np.arange(len(member_round)), np.diff(lad.member_mech_ptr)
    )
    wires = np.concatenate(
        [
            round_wire[np.asarray(lad.common_round, dtype=np.int64)],
            round_wire[np.asarray(lad.anti_round, dtype=np.int64)],
            round_wire[member_round[member_of_entry]],
        ]
    )
    mechs = np.concatenate([lad.common_mech, lad.anti_mech, lad.member_mechs])
    counts = Counter(zip(wires.tolist(), mechs.tolist()))
    return [Degenerate(w, c, n) for (w, c), n in sorted(counts.items()) if n >= 2]


def _edge_p(dem: DemContext) -> dict[tuple[int, int], float]:
    """p_{e,k} per (location, loss mechanism): one edge per location and mechanism."""
    out = {}
    for loc in range(len(dem.loc_meas)):
        for e in range(int(dem.loc_mech_start[loc]), int(dem.loc_mech_end[loc])):
            out[(loc, int(dem.mech_of_edge[e]))] = float(dem.edge_probs[e])
    return out


def _averages(
    dem: DemContext, lad: Any, round_wire: npt.NDArray[np.int64], atom_wires: set[int]
) -> tuple[dict[str, int], list[InexactAverage]]:
    """Check 2: every averaged node's p_{e,k}, and those that differ."""
    p_at = _edge_p(dem)
    # (kind, wire, mechanism, the averaged p_{e,k}) per averaging node
    nodes: list[tuple[str, int, int, list[float]]] = []
    for w in range(len(lad.round_ptr) - 1):
        for r in range(int(lad.round_ptr[w]), int(lad.round_ptr[w + 1])):
            for m in range(int(lad.member_ptr[r]), int(lad.member_ptr[r + 1])):
                locs = lad.member_locs[
                    lad.member_loc_ptr[m] : lad.member_loc_ptr[m + 1]
                ]
                mechs = lad.member_mechs[
                    lad.member_mech_ptr[m] : lad.member_mech_ptr[m + 1]
                ]
                if len(mechs) == 1 and w in atom_wires:
                    continue  # the patches read each location's own p
                kind = "member" if len(mechs) == 1 else "dummy_edge"
                for c in mechs.tolist():
                    # every location of a member has an edge to each of its
                    # mechanisms (`circuit_to_map.ladder`); a hand-built DEM
                    # may give none, which adds nothing
                    ps = [p_at[(k, c)] for k in locs.tolist() if (k, c) in p_at]
                    nodes.append((kind, w, c, ps))
    # commons and all-round mechanisms average over every edge of theirs
    edges_of: dict[int, list[float]] = {}
    for (_, c), p in p_at.items():
        edges_of.setdefault(c, []).append(p)
    common_wire = round_wire[np.asarray(lad.common_round, dtype=np.int64)]
    anti_wire = round_wire[np.asarray(lad.anti_round, dtype=np.int64)]
    # a window keeps the whole DEM's measurement indices but only its own
    # wires: an all-round mechanism whose wire it lacks has wire -1
    wire_of_meas = {int(m): w for w, m in enumerate(dem.wire_meas)}
    all_wire = np.array(
        [wire_of_meas.get(int(m), -1) for m in dem.all_meas], dtype=np.int64
    )
    for kind, mechs, wires in (
        ("common", lad.common_mech, common_wire),
        ("all", dem.all_mech, all_wire),
        ("anti_common", lad.anti_mech, anti_wire),
    ):
        for c, w in zip(np.asarray(mechs).tolist(), wires.tolist()):
            nodes.append((kind, w, c, edges_of.get(c, [])))

    averaged = [n for n in nodes if len(n[3]) >= 2]
    inexact = [
        InexactAverage(kind, w, c, len(ps), max(ps) - min(ps))
        for kind, w, c, ps in averaged
        if max(ps) != min(ps)
    ]
    num_averages = {kind: 0 for kind in AVERAGE_KINDS}
    for kind, *_ in averaged:
        num_averages[kind] += 1
    return num_averages, inexact


def _girth(num_vertices: int, edges: list[tuple[int, int]]) -> int | None:
    """
    The shortest cycle of an undirected multigraph, None for a forest: 2 for
    a repeated edge, else the shortest over a breadth-first search from every
    vertex (a non-tree edge (u, v) closes a cycle of at most
    dist[u] + dist[v] + 1, and the shortest cycle is found exactly from any
    of its vertices).
    """
    if len(set(edges)) < len(edges):
        return 2
    adjacent: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in edges:
        adjacent[u].append(v)
        adjacent[v].append(u)
    best: int | None = None
    for source in range(num_vertices):
        dist, parent = {source: 0}, {source: -1}
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v in adjacent[u]:
                if v not in dist:
                    dist[v], parent[v] = dist[u] + 1, u
                    queue.append(v)
                elif parent[u] != v:
                    cycle = dist[u] + dist[v] + 1
                    best = cycle if best is None else min(best, cycle)
    return best


def diagnose(
    dem: DemContext, lad: Any, corr: Correlation | None, *, girth: bool = True
) -> Diagnostics:
    """
    Run the four checks on a factor graph's ladder.

    Args:
        dem: The DEM's general context, ladder model.
        lad: The ladder the graph runs: `dem` itself, or its split under
            correlation patches (`loss.correlation.Ladder`).
        corr: The correlated pairs on the graph; None without correlation
            patches (checks 3 and 4 then find nothing).
        girth: False skips check 3's shortest-cycle search (the findings'
            `girth` is then None); the search runs from every wire and
            dominates a graph build under correlation patches.

    Returns:
        The findings.

    """
    n_wire = len(lad.round_ptr) - 1
    round_wire = np.repeat(np.arange(n_wire), np.diff(lad.round_ptr))
    atom_wires: set[int] = set()
    multi_patch: list[tuple[int, int, int]] = []
    shortest = None
    shared_cells: list[tuple[int, int]] = []
    if corr is not None:
        atom_wires = set(np.flatnonzero(np.diff(corr.atom_ptr)).tolist())
        edges = [(min(a, b), max(a, b)) for a, b in corr.wire.tolist()]
        multi_patch = [
            (a, b, n) for (a, b), n in sorted(Counter(edges).items()) if n >= 2
        ]
        if girth:
            shortest = _girth(n_wire, edges)
        # the pairs on the graph are those with both ends on a wire (`correlate`)
        corr_wire = np.asarray(dem.corr_wire).reshape(-1, 2)
        corr_loc = np.asarray(dem.corr_loc).reshape(-1, 2)
        on_graph = (corr_wire >= 0).all(axis=1)
        ends = Counter(corr_loc[on_graph].ravel().tolist())
        shared_cells = [(loc, n) for loc, n in sorted(ends.items()) if n >= 2]
    num_averages, inexact = _averages(dem, lad, round_wire, atom_wires)
    return Diagnostics(
        degenerate=_degenerate(lad, round_wire),
        num_averages=num_averages,
        inexact=inexact,
        multi_patch=multi_patch,
        girth=shortest,
        shared_cells=shared_cells,
    )


def warn(diag: Diagnostics) -> None:
    """
    Log a warning for each of checks 2 to 4 with a finding, `girth` aside.
    `loss.graph.factor_graph` logs check 1 itself.
    """
    for kind in AVERAGE_KINDS:
        spreads = [a.max_diff for a in diag.inexact if a.kind == kind]
        if spreads:
            logger.warning(
                "%d of %d %s nodes average unequal loss-edge probabilities over "
                "their locations (largest spread %.3g): their priors are not "
                "exact.",
                len(spreads),
                diag.num_averages[kind],
                kind,
                max(spreads),
            )
    if diag.multi_patch:
        logger.warning(
            "%d pairs of wires share two or more correlation patches: the "
            "patches close a cycle between the two wires.",
            len(diag.multi_patch),
        )
    if diag.shared_cells:
        logger.warning(
            "%d locations hold the ends of two or more correlated pairs: their "
            "pairs' factors are not exact there.",
            len(diag.shared_cells),
        )


__all__ = [
    "AVERAGE_KINDS",
    "Degenerate",
    "Diagnostics",
    "InexactAverage",
    "diagnose",
    "warn",
]
