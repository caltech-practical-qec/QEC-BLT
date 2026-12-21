"""
Correlated two-atom loss (`II_ERROR`) on the factor graph, and the round split
it needs.

A correlated gate g between two wires is a 3 x 3 factor between the wires'
positions relative to g: lost before g, at g (in g's cell), after g
(arithmetic in `cpu/kernels/patch.h`). `correlate` addresses each pair's ends
by their locations (`corr_loc`), splitting a chain's rounds at the ends' cells
(`_split_round` gives the pieces' numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.context import DemContext, cell_logF, ladder_index

#: `patch.h` MAX_ANC_ATOMS: the most locations of a one-round wire a pair ends
#: on (the patched kernels keep each atom on the stack).
MAX_ANC_ATOMS = 32
#: `map_to_context.members`' floor on a round's empty probability.
P_EMPTY_FLOOR = 1e-12

Int32Array = npt.NDArray[np.int32]
Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Correlation:
    """
    The correlated pairs on a factor graph, as the patched kernels read them
    (`patch.h` `PatchGraph`). Each pair has two ends, side 0 the gate's first
    atom; an end's id is `2 * pair + side`.

    Attributes:
        logF: float32 `[n_pair, 3, 3]` each pair's log factor F~, rows side 0
            before / at (in g's cell) / after (`corr_logF_cell`, or
            recomputed where an end's cell was cut).
        wire: int32 `[n_pair, 2]` each end's wire.
        round: int32 `[n_pair, 2]` a chain end's round within its wire (its
            cell's round after the split, 0 included); -1 for an atom end.
        atom: int32 `[n_pair, 2]` a one-round end's atom (its location's
            place among its wire's); -1 for a chain end.
        atom_ptr: int32 `[n_wire + 1]` CSR of each wire's atoms: the
            locations of the one-round wires a pair ends on, none elsewhere.
        atom_share: float32 `[n_atom]` P(lost there | wire lost).
        atom_member: int32 `[n_atom]` the member a loss there may enable, by
            its place in its round, or -1.
        atom_q: float32 `[n_atom]` P(that member fires | lost there): the
            edge's probability for a single mechanism, 1 for a dummy (whose
            edges are its own factors); 0 without a member.

    """

    logF: Float32Array
    wire: Int32Array
    round: Int32Array
    atom: Int32Array
    atom_ptr: Int32Array
    atom_share: Float32Array
    atom_member: Int32Array
    atom_q: Float32Array

    @property
    def num_pairs(self) -> int:
        """Number of pairs, `n_pair`."""
        return int(self.logF.shape[0])

    def restrict(self, wire_new: npt.ArrayLike) -> Correlation:
        """
        Restrict the pairs to a sub-graph that keeps whole wires (a CPU shot
        view). A pair survives when both its wires are kept; the ends' rounds
        and atoms are unchanged.

        Args:
            wire_new: int `[n_wire]` each wire's index in the sub-graph, -1
                where it is not kept.

        Returns:
            The pairs on the sub-graph's wires.

        """
        new = np.asarray(wire_new, dtype=np.int64)
        kept = np.flatnonzero(new >= 0)
        keep = (new[self.wire] >= 0).all(axis=1)
        counts = np.diff(self.atom_ptr)[kept]
        ptr = np.zeros(kept.size + 1, dtype=np.int32)
        np.cumsum(counts, out=ptr[1:])
        take = np.concatenate(
            [np.arange(self.atom_ptr[w], self.atom_ptr[w + 1]) for w in kept]
            or [np.zeros(0, np.int64)]
        ).astype(np.int64)
        return Correlation(
            logF=self.logF[keep],
            wire=new[self.wire[keep]].astype(np.int32),
            round=self.round[keep],
            atom=self.atom[keep],
            atom_ptr=ptr,
            atom_share=self.atom_share[take],
            atom_member=self.atom_member[take],
            atom_q=self.atom_q[take],
        )

    def kernel_csr(self) -> dict[str, Int32Array]:
        """
        Build the kernels' endpoint CSR (`patch.h` `PatchGraph`), by wire:
        the chain ends with their rounds (`lad_ep_*`), the atom ends with
        their atoms (`anc_ep_*`), each in pair order, side 0 first.

        Returns:
            int32 `lad_ep_ptr`, `lad_ep_id`, `lad_ep_rung`, `anc_ep_ptr`,
            `anc_ep_id` and `anc_ep_atom`; both pointers `[n_wire + 1]`. A
            `rung` is the round; `anc` is a one-round wire (an exclusion
            group), as the C struct names it.

        """
        n_wire = self.atom_ptr.size - 1
        ids = np.arange(2 * self.num_pairs, dtype=np.int64)
        wire, rnd, atom = (a.reshape(-1) for a in (self.wire, self.round, self.atom))
        out: dict[str, Int32Array] = {}
        for kind, on, pos in (("lad", rnd >= 0, rnd), ("anc", atom >= 0, atom)):
            order = np.argsort(wire[on], kind="stable")  # by wire, id order within
            ptr = np.zeros(n_wire + 1, dtype=np.int32)
            np.cumsum(np.bincount(wire[on], minlength=n_wire), out=ptr[1:])
            out[f"{kind}_ep_ptr"] = ptr
            out[f"{kind}_ep_id"] = ids[on][order].astype(np.int32)
            out[f"{kind}_ep_{'rung' if kind == 'lad' else 'atom'}"] = pos[on][
                order
            ].astype(np.int32)
        return out


class Ladder(NamedTuple):
    """
    A DEM's ladder after the correlation split, in `DemContext`'s names and
    index spaces (loss mechanisms by loss-block index); the graph builder
    reads it in place of the DEM's ladder.

    Attributes:
        round_ptr: int32 `[n_wire + 1]`.
        round_P: float64 `[n_round]`.
        round_p_empty: float64 `[n_round]`.
        common_round: int32 `[n_common]` each DEM common's round (the first
            piece of its DEM round).
        common_mech, common_p: int32 / float64 `[n_common]` the DEM's.
        member_ptr: int32 `[n_round + 1]`.
        member_loc_ptr: int32 `[n_member + 1]`.
        member_locs: int32 `[n_member_loc]`: each member's locations; a member
            cut across pieces has in each piece its locations there.
        member_mech_ptr: int32 `[n_member + 1]`.
        member_mechs: int32 `[n_member_mech]`: a member cut across pieces has
            its mechanisms in each.
        member_p: float64 `[n_member]`.
        member_mech_p: float64 `[n_member_mech]`.
        anti_round: int32 `[n_anti]` each DEM anti-common's round (the first
            piece of its DEM round, as a common's).
        anti_mech: int32 `[n_anti]` the DEM's.
        anti_p: float64 `[n_anti]` the DEM's.

    """

    round_ptr: Int32Array
    round_P: Float64Array
    round_p_empty: Float64Array
    common_round: Int32Array
    common_mech: Int32Array
    common_p: Float64Array
    member_ptr: Int32Array
    member_loc_ptr: Int32Array
    member_locs: Int32Array
    member_mech_ptr: Int32Array
    member_mechs: Int32Array
    member_p: Float64Array
    member_mech_p: Float64Array
    anti_round: Int32Array
    anti_mech: Int32Array
    anti_p: Float64Array


class _Part(NamedTuple):
    """A run of a round's locations: a cell (or the pre cell), or a cut of one."""

    locs: list[int]
    cut: bool  # its cell was cut at a gate
    pre: bool  # it is (a cut of) the pre cell


class _End(NamedTuple):
    """Where a chain end sits after the split."""

    round: int  # within its wire
    frac: float  # g's share of its cell
    recomputed: bool  # frac is not the DEM's corr_frac


def _edge_p(dem: DemContext, loc: int, mech: int) -> float:
    """P(mechanism `mech` fires | the wire is lost at `loc`): its edges' sum."""
    lo, hi = int(dem.loc_mech_start[loc]), int(dem.loc_mech_end[loc])
    on = np.asarray(dem.mech_of_edge[lo:hi]) == mech
    return float(np.asarray(dem.edge_probs[lo:hi], dtype=np.float64)[on].sum())


def _parts(dem: DemContext, r: int, gates: set[int], shared: set[int]) -> list[_Part]:
    """
    Round r's cells in time order (the pre cell, if the round holds it,
    first), each cut at the gates past its first location, and after each
    gate of `shared` (several ends on it).
    """
    cells: dict[int, list[int]] = {}  # slot -> locations, in first-seen order
    for loc in range(int(dem.round_lo[r]), int(dem.round_hi[r])):
        cells.setdefault(int(dem.loc_slot[loc]), []).append(loc)
    parts = []
    for slot, locs in cells.items():
        starts = [
            i
            for i, loc in enumerate(locs)
            if i > 0 and (loc in gates or locs[i - 1] in shared)
        ]
        bounds = [0, *starts, len(locs)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            parts.append(_Part(locs[a:b], bool(starts), slot < 0))
    return parts


def _pieces(
    parts: list[_Part], gates: set[int], starts: frozenset[int] = frozenset()
) -> list[list[_Part]]:
    """
    Group a round's parts into its pieces: each end's part alone, and a new
    piece at each part starting at a location of `starts` (an anti-common's
    t node, `_suffix_members`).
    """
    pieces: list[list[_Part]] = []
    run: list[_Part] = []
    for part in parts:
        if part.locs[0] in gates:
            if run:
                pieces.append(run)
                run = []
            pieces.append([part])
        elif part.locs[0] in starts:
            if run:
                pieces.append(run)
            run = [part]
        else:
            run.append(part)
    if run:
        pieces.append(run)
    return pieces


class _Builder:
    """The split ladder's arrays, appended round by round."""

    def __init__(self) -> None:
        self.round_ptr = [0]
        self.round_P: list[float] = []
        self.round_p_empty: list[float] = []
        self.member_ptr = [0]
        self.member_loc_ptr = [0]
        self.member_locs: list[int] = []
        self.member_mech_ptr = [0]
        self.member_mechs: list[int] = []
        self.member_p: list[float] = []
        self.member_mech_p: list[float] = []
        #: each DEM round's first new round
        self.first_of: dict[int, int] = {}
        #: the anti-commons the split makes: (round, mechanism, p)
        self.anti: list[tuple[int, int, float]] = []

    def round(self, dem_round: int, P: float, members: list[Any]) -> None:
        """
        Append a round: `members` is
        `[(member_p, [(mech, member_mech_p)], locations)]`.
        """
        self.first_of.setdefault(dem_round, len(self.round_P))
        self.round_P.append(P)
        total = 0.0
        for p, edges, locs in members:
            self.member_p.append(p)
            self.member_locs += locs
            self.member_loc_ptr.append(len(self.member_locs))
            total += p
            for mech, a in edges:
                self.member_mechs.append(mech)
                self.member_mech_p.append(a)
            self.member_mech_ptr.append(len(self.member_mechs))
        self.member_ptr.append(len(self.member_p))
        self.round_p_empty.append(max(1.0 - total, P_EMPTY_FLOOR))

    def keep(self, dem: DemContext, r: int) -> None:
        """Append DEM round r as it is: its own numbers."""
        self.first_of.setdefault(r, len(self.round_P))
        self.round_P.append(float(dem.round_P[r]))
        self.round_p_empty.append(float(dem.round_p_empty[r]))
        for m in range(int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])):
            self.member_p.append(float(dem.member_p[m]))
            lo, hi = int(dem.member_loc_ptr[m]), int(dem.member_loc_ptr[m + 1])
            self.member_locs += dem.member_locs[lo:hi].tolist()
            self.member_loc_ptr.append(len(self.member_locs))
            for j in range(
                int(dem.member_mech_ptr[m]), int(dem.member_mech_ptr[m + 1])
            ):
                self.member_mechs.append(int(dem.member_mechs[j]))
                self.member_mech_p.append(float(dem.member_mech_p[j]))
            self.member_mech_ptr.append(len(self.member_mechs))
        self.member_ptr.append(len(self.member_p))


def _split_round(
    dem: DemContext,
    r: int,
    pieces: list[list[_Part]],
    out: _Builder,
    to_anti: frozenset[int] = frozenset(),
) -> None:
    """
    Append the pieces of DEM round r with their numbers; each member of
    `to_anti` becomes, per mechanism, an anti-common on the t node before its
    first piece, at `sum_l s_l p_l / sum_l s_l`.

    With `S` a sum of `loc_share` over piece k or round r: `round_P_k =
    round_P[r] S_k / S_r`; a member wholly in piece k gets `member_p S_r / S_k`,
    edges unchanged; a member cut across pieces gets, per piece, `sum_l s_l p_l
    / S_k` (one mechanism) or `sum_l s_l / S_k` with edges `sum_l s_l p_l /
    sum_l s_l` (a dummy); `round_p_empty_k = max(1 - sum of member_p, 1e-12)`;
    the round's commons and anti-commons sit on its first piece.
    """
    share = np.asarray(dem.loc_share, dtype=np.float64)
    piece_of = {
        loc: k for k, pc in enumerate(pieces) for part in pc for loc in part.locs
    }
    S = [float(sum(share[loc] for part in pc for loc in part.locs)) for pc in pieces]
    S_r = sum(S)
    if S_r <= 0 and dem.round_P[r] > 0:
        raise ValueError(
            f"round {r} has P = {dem.round_P[r]} but its locations no share of "
            "their wire's loss: the correlation split cannot weigh its pieces"
        )
    members: list[list[Any]] = [[] for _ in pieces]
    first_round = len(out.round_P)  # this round's first piece, once appended
    for m in range(int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])):
        j0, j1 = int(dem.member_mech_ptr[m]), int(dem.member_mech_ptr[m + 1])
        mechs = [int(c) for c in dem.member_mechs[j0:j1]]
        locs = dem.member_locs[dem.member_loc_ptr[m] : dem.member_loc_ptr[m + 1]]
        if m in to_anti:  # P(r)-weighted p over its suffix, as a common's
            s = [float(share[loc]) for loc in locs]
            k = piece_of[int(locs[0])]
            for c in mechs:
                fired = sum(si * _edge_p(dem, int(loc), c) for si, loc in zip(s, locs))
                out.anti.append((first_round + k, c, fired / sum(s) if sum(s) else 0.0))
            continue
        by_piece: dict[int, list[int]] = {}
        for loc in locs.tolist():
            by_piece.setdefault(piece_of[loc], []).append(loc)
        if len(by_piece) == 1:  # wholly in one piece: its share of the piece
            (k,) = by_piece
            p = float(dem.member_p[m]) * S_r / S[k] if S[k] > 0 else 0.0
            edges = list(zip(mechs, dem.member_mech_p[j0:j1].tolist()))
            members[k].append((p, edges, locs.tolist()))
            continue
        for k, mlocs in by_piece.items():  # cut: from its locations in the piece
            s = [float(share[loc]) for loc in mlocs]
            q = [[_edge_p(dem, loc, c) for loc in mlocs] for c in mechs]
            if len(mechs) == 1:
                fired = sum(si * qi for si, qi in zip(s, q[0]))
                members[k].append(
                    (fired / S[k] if S[k] > 0 else 0.0, [(mechs[0], 1.0)], mlocs)
                )
            else:
                mass = sum(s)
                edges = [
                    (
                        c,
                        sum(si * qi for si, qi in zip(s, qc)) / mass
                        if mass > 0
                        else 0.0,
                    )
                    for c, qc in zip(mechs, q)
                ]
                members[k].append((mass / S[k] if S[k] > 0 else 0.0, edges, mlocs))
    for k in range(len(pieces)):
        P = float(dem.round_P[r]) * S[k] / S_r if S_r > 0 else 0.0
        out.round(r, P, members[k])


def _suffix_members(
    dem: DemContext, r: int, pieces: list[list[_Part]], locs_of: dict[int, list[int]]
) -> dict[int, int]:
    """
    Find the suffix members of DEM round r that the pieces cut, each with its
    first location. A suffix member's locations are a tail of its wire, and
    each of its mechanisms is enabled there and nowhere else.
    """
    piece_of = {
        loc: k for k, pc in enumerate(pieces) for part in pc for loc in part.locs
    }
    w = int(np.searchsorted(dem.round_ptr, r, side="right") - 1)
    wire_lo = int(dem.round_lo[dem.round_ptr[w]])
    wire_hi = int(dem.round_hi[dem.round_ptr[w + 1] - 1])
    out = {}
    for m in range(int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])):
        locs = dem.member_locs[
            dem.member_loc_ptr[m] : dem.member_loc_ptr[m + 1]
        ].tolist()
        mechs = dem.member_mechs[dem.member_mech_ptr[m] : dem.member_mech_ptr[m + 1]]
        cut = len({piece_of[loc] for loc in locs}) > 1
        tail = locs == list(range(locs[0], wire_hi)) and locs[0] > wire_lo
        if cut and tail and all(locs_of[int(c)] == locs for c in mechs):
            out[m] = locs[0]
    return out


def _atoms(dem: DemContext, w: int) -> tuple[list[float], list[int], list[float]]:
    """A one-round wire's atoms: its locations' shares, members and q."""
    r = int(dem.round_ptr[w])
    member_at: dict[int, int] = {}
    for m in range(int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])):
        for loc in dem.member_locs[dem.member_loc_ptr[m] : dem.member_loc_ptr[m + 1]]:
            if int(loc) in member_at:
                raise ValueError(f"location {int(loc)} enables two members of wire {w}")
            member_at[int(loc)] = m
    locs = range(int(dem.round_lo[r]), int(dem.round_hi[r]))
    if len(locs) > MAX_ANC_ATOMS:
        raise ValueError(
            f"wire {w} has {len(locs)} locations a correlated pair reads, over "
            f"the patched kernels' MAX_ANC_ATOMS ({MAX_ANC_ATOMS}, patch.h)"
        )
    share, member, q = [], [], []
    for loc in locs:
        m = member_at.get(loc, -1)
        share.append(float(dem.loc_share[loc]))
        member.append(m - int(dem.member_ptr[r]) if m >= 0 else -1)
        if m < 0:
            q.append(0.0)
        elif dem.member_mech_ptr[m + 1] - dem.member_mech_ptr[m] == 1:
            q.append(_edge_p(dem, loc, int(dem.member_mechs[dem.member_mech_ptr[m]])))
        else:
            q.append(1.0)  # a dummy fires with the loss; its edges are its own
    return share, member, q


def correlate(dem: DemContext) -> tuple[Ladder, Correlation]:
    """
    Put a DEM's correlated pairs on its factor graph: split its chains'
    rounds at the pairs' cells, and address every end.

    An end on a chain (two or more rounds) reads g's cell, so each end's cell
    becomes a round of its own; a round no end touches keeps the DEM's numbers.
    A cell holding g past its first location is cut at g (F~ recomputed from
    g's share), a gate with two or more ends is also cut after g, a member cut
    across pieces becomes one member per piece (degenerate copies in the
    graph), and the pre cell becomes a leading memberless round. An end on a
    one-round wire addresses a location variable over the wire's locations. A
    pair with an end on no wire is a constant ("after") and is left out.

    Args:
        dem: The DEM's general context, ladder model.

    Returns:
        The split ladder (`Ladder`) and the pairs on it (`Correlation`).

    Raises:
        ValueError: If a pair or wire cannot be put on the graph.

    """
    n_wire = len(dem.wire_meas)
    rounds_of = np.diff(np.asarray(dem.round_ptr, dtype=np.int64))
    ix = ladder_index(dem, len(dem.loc_meas))
    corr_wire = np.asarray(dem.corr_wire, dtype=np.int64).reshape(-1, 2)
    corr_loc = np.asarray(dem.corr_loc, dtype=np.int64).reshape(-1, 2)
    # a pair with an end on no wire is a constant: that atom is never lost
    pairs = np.flatnonzero((corr_wire >= 0).all(axis=1))
    for p in pairs.tolist():
        w0, w1 = corr_wire[p]
        if w0 == w1:
            raise ValueError(f"pair {p} has both ends on wire {w0}")
        for w, loc in zip(corr_wire[p], corr_loc[p]):
            r = int(ix.loc_round[loc])
            if r < 0 or ix.round_wire[r] != w:
                raise ValueError(
                    f"pair {p}'s end at location {loc} is on no round of wire {w}"
                )
    gates: dict[int, set[int]] = {}
    ends_at: dict[int, int] = {}
    for w, loc in zip(corr_wire[pairs].ravel(), corr_loc[pairs].ravel()):
        if rounds_of[w] >= 2:
            gates.setdefault(int(w), set()).add(int(loc))
            ends_at[int(loc)] = ends_at.get(int(loc), 0) + 1
    shared = {loc for loc, n in ends_at.items() if n >= 2}

    # the split, wire by wire; a round no end touches is the DEM's
    share = np.asarray(dem.loc_share, dtype=np.float64)
    locs_of: dict[int, list[int]] = {}  # loss mechanism -> its locations
    if dem.anti_commons:
        for loc in range(len(dem.loc_meas)):
            for e in range(int(dem.loc_mech_start[loc]), int(dem.loc_mech_end[loc])):
                locs_of.setdefault(int(dem.mech_of_edge[e]), []).append(loc)
    out, ends = _Builder(), {}
    for w in range(n_wire):
        lo = len(out.round_P)
        for r in range(int(dem.round_ptr[w]), int(dem.round_ptr[w + 1])):
            parts = _parts(dem, r, gates.get(w, set()), shared)
            pieces = _pieces(parts, gates.get(w, set()))
            to_anti: dict[int, int] = {}
            while dem.anti_commons and len(pieces) > 1:  # until no new cut
                found = _suffix_members(dem, r, pieces, locs_of)
                if found.keys() <= to_anti.keys():
                    break
                to_anti |= found
                pieces = _pieces(
                    parts, gates.get(w, set()), frozenset(to_anti.values())
                )
            if len(pieces) == 1:
                out.keep(dem, r)
            else:
                _split_round(dem, r, pieces, out, frozenset(to_anti))
            for k, pc in enumerate(pieces):
                g = pc[0].locs[0]
                if g not in gates.get(w, set()):
                    continue
                part = pc[0]
                total = float(sum(share[loc] for loc in part.locs))
                frac = float(share[g]) / total if total > 0 else 1.0
                ends[g] = _End(out.first_of[r] + k - lo, frac, part.cut or part.pre)
        out.round_ptr.append(len(out.round_P))
    ladder = Ladder(
        round_ptr=np.asarray(out.round_ptr, np.int32),
        round_P=np.asarray(out.round_P, np.float64),
        round_p_empty=np.asarray(out.round_p_empty, np.float64),
        common_round=np.asarray(
            [out.first_of[int(r)] for r in dem.common_round], np.int32
        ).reshape(-1),
        common_mech=np.asarray(dem.common_mech, np.int32),
        common_p=np.asarray(dem.common_p, np.float64),
        member_ptr=np.asarray(out.member_ptr, np.int32),
        member_loc_ptr=np.asarray(out.member_loc_ptr, np.int32),
        member_locs=np.asarray(out.member_locs, np.int32),
        member_mech_ptr=np.asarray(out.member_mech_ptr, np.int32),
        member_mechs=np.asarray(out.member_mechs, np.int32),
        member_p=np.asarray(out.member_p, np.float64),
        member_mech_p=np.asarray(out.member_mech_p, np.float64),
        # the DEM's anti-commons (on their round's first piece), then the
        # split's own (`_suffix_members`)
        anti_round=np.asarray(
            [out.first_of[int(r)] for r in dem.anti_round] + [a[0] for a in out.anti],
            np.int32,
        ).reshape(-1),
        anti_mech=np.asarray(
            list(dem.anti_mech) + [a[1] for a in out.anti], np.int32
        ).reshape(-1),
        anti_p=np.asarray(
            list(dem.anti_p) + [a[2] for a in out.anti], np.float64
        ).reshape(-1),
    )

    # the atoms of every one-round wire a pair ends on
    one_round = sorted({int(w) for w in corr_wire[pairs].ravel() if rounds_of[w] == 1})
    atom_ptr = np.zeros(n_wire + 1, np.int32)
    atoms: dict[int, tuple[list[float], list[int], list[float]]] = {}
    for w in one_round:
        atoms[w] = _atoms(dem, w)
        atom_ptr[w + 1] = len(atoms[w][0])
    np.cumsum(atom_ptr, out=atom_ptr)

    # the ends
    logF = np.zeros((pairs.size, 3, 3))
    rnd = np.full((pairs.size, 2), -1, np.int32)
    atom = np.full((pairs.size, 2), -1, np.int32)
    for i, p in enumerate(pairs.tolist()):
        frac, recompute = [0.0, 0.0], False  # type: ignore[assignment]
        for side in (0, 1):
            w, loc = int(corr_wire[p, side]), int(corr_loc[p, side])
            frac[side] = float(dem.corr_frac[p, side])  # type: ignore[index]
            if rounds_of[w] >= 2:
                end = ends[loc]
                rnd[i, side] = end.round
                if end.recomputed:
                    frac[side], recompute = end.frac, True  # type: ignore[index]
            else:
                atom[i, side] = loc - int(dem.round_lo[dem.round_ptr[w]])
        logF[i] = (
            cell_logF(np.asarray(dem.corr_logF[p], np.float64), frac[0], frac[1])  # type: ignore[index]
            if recompute
            else dem.corr_logF_cell[p]
        )
    flat = [atoms[w] for w in one_round]
    return ladder, Correlation(
        logF=logF.astype(np.float32),
        wire=corr_wire[pairs].astype(np.int32).reshape(-1, 2),
        round=rnd,
        atom=atom,
        atom_ptr=atom_ptr,
        atom_share=np.asarray([s for a in flat for s in a[0]], np.float32),
        atom_member=np.asarray([m for a in flat for m in a[1]], np.int32),
        atom_q=np.asarray([q for a in flat for q in a[2]], np.float32),
    )


__all__ = ["MAX_ANC_ATOMS", "Correlation", "Ladder", "correlate"]
