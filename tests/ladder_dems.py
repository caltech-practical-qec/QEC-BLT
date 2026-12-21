"""
Hand-built general `DemContext`s: wires of any number of rounds, with commons,
dummies and mechanisms on several nodes.

`general_dem` takes the ladder node by node. A wire is a list of `Round`s. A
mechanism is named by a string; the same name on two nodes is one mechanism of
the DEM (a gapped or degenerate support, `loss.graph`) and must stay on one wire.
Each wire also gets one all-round mechanism (`all_p`). Locations are
placeholders, one per member: the sweep and the masking read none of them.

`location_dem` builds a DEM from its locations instead, for correlation on
locations (`loss.correlation`): each wire's locations with first-loss priors,
grouped into cells, rounds and a chain's pre cell, plus correlated pairs between
locations. The ladder's numbers are computed from them as the DEM tools do
(`map_to_context.rounds`, `members`, `pairs`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

#: A member: `(P(member | round), [(mechanism, P(mechanism | member)), ...])`.
#: One mechanism at 1 is a plain member; anything else is a dummy.
Member = tuple[float, Sequence[tuple[str, float]]]


@dataclass
class Round:
    """
    One round of a wire.

    Attributes:
        P: P(round | wire lost); 1 for a one-round wire.
        members: its exclusion's members.
        commons: `[(mechanism, common_p), ...]` on the t node it opens (none
            on a wire's first round).

    """

    P: float
    members: Sequence[Member] = ()
    commons: Sequence[tuple[str, float]] = field(default_factory=list)


def plain(p: float, mech: str) -> Member:
    """A single-mechanism member at P(member | round) = p."""
    return (p, [(mech, 1.0)])


def general_dem(
    wires: Sequence[Sequence[Round]],
    *,
    n_P: int = 3,
    all_p: float = 0.5,
    H: Any = None,
    L: Any = None,
    names: list[str] | None = None,
) -> Any:
    """
    Build the `DemContext` of the given wires.

    Args:
        wires: The wires, each heralded by its own measurement (wire w by
            measurement w).
        n_P: Pauli mechanisms before the loss block.
        all_p: Every all-round mechanism's P(mechanism | wire lost).
        H: `[n_det, n_mech]` the check matrix; None: one detector on every
            mechanism (the sweep reads none of it).
        L: `[n_obs, n_mech]` the observable matrix; None: one observable on
            none.
        names: Filled with the loss mechanisms' names, in loss-block order
            (the all-round ones are `all<w>`).

    Returns:
        The context.

    """
    from alg_decoder.dem_tools.context import DemContext

    loss: dict[str, int] = {}
    mech_meas: list[int] = []

    def mech(name: str, w: int) -> int:
        if name not in loss:
            loss[name] = len(mech_meas)
            mech_meas.append(w)
        assert mech_meas[loss[name]] == w, f"{name} on two wires"
        return loss[name]

    round_ptr, member_ptr, mm_ptr = [0], [0], [0]
    round_P, p_empty, member_p, member_mechs, member_mech_p = [], [], [], [], []
    common_round, common_mech, common_p = [], [], []
    all_mech, all_meas = [], []
    for w, rounds in enumerate(wires):
        for rd in rounds:
            r = len(round_P)
            round_P.append(rd.P)
            p_empty.append(1.0 - sum(p for p, _ in rd.members))
            for name, p in rd.commons:
                common_round.append(r)
                common_mech.append(mech(name, w))
                common_p.append(p)
            for p, edges in rd.members:
                member_p.append(p)
                for name, a in edges:
                    member_mechs.append(mech(name, w))
                    member_mech_p.append(a)
                mm_ptr.append(len(member_mechs))
            member_ptr.append(len(member_p))
        round_ptr.append(len(round_P))
        all_mech.append(mech(f"all{w}", w))
        all_meas.append(w)
    if names is not None:
        names[:] = sorted(loss, key=loss.__getitem__)
    n_loss, n_round, n_member = len(mech_meas), len(round_P), len(member_p)
    n_mech = n_P + n_loss
    n_loc = n_member  # one location per member, its own cell
    i32, f64 = np.int32, np.float64
    empty_i, empty_f = np.zeros(0, i32), np.zeros(0, f64)
    if H is None:
        H = np.ones((1, n_mech), np.uint8)
    if L is None:
        L = np.zeros((1, n_mech), np.uint8)
    loc_slot = np.concatenate(
        [np.arange(member_ptr[r + 1] - member_ptr[r]) for r in range(n_round)]
        or [empty_i]
    ).astype(i32)
    return DemContext(
        num_mech_pauli=n_P,
        num_mech=n_mech,
        num_measurements=len(wires),
        num_detectors=int(np.shape(H)[0]),
        num_observables=int(np.shape(L)[0]),
        H_csr=sp.csr_matrix(np.asarray(H, np.uint8)),
        L_csr=sp.csr_matrix(np.asarray(L, np.uint8)),
        pauli_p=np.full(n_P, 1e-3),
        pauli_llr=np.full(n_P, np.log(999.0), np.float32),
        cond_llr=np.linspace(1.0, 5.0, n_loss).astype(np.float32),
        mech_meas=np.asarray(mech_meas, np.int64),
        mech_kind=np.ones(n_loss, np.int8),
        num_unheralded_loss=0,
        loc_meas=np.repeat(
            np.arange(len(wires)),
            [
                member_ptr[round_ptr[w + 1]] - member_ptr[round_ptr[w]]
                for w in range(len(wires))
            ],
        ).astype(np.int64),
        loc_mech_start=np.zeros(n_loc, i32),
        loc_mech_end=np.zeros(n_loc, i32),
        mech_of_edge=empty_i,
        edge_probs=empty_f,
        loc_slot=loc_slot,
        loc_prior=np.zeros(n_loc, np.float32),
        loc_hazard=np.zeros(n_loc),
        loc_share=np.zeros(n_loc),
        wire_meas=np.arange(len(wires), dtype=np.int64),
        round_ptr=np.asarray(round_ptr, i32),
        round_lo=np.asarray(member_ptr[:-1], i32),
        round_hi=np.asarray(member_ptr[1:], i32),
        wire_pre_prior=np.zeros(len(wires)),
        round_prior=np.asarray(round_P, f64),
        round_P=np.asarray(round_P, f64),
        cell_ptr=np.asarray(member_ptr, i32),
        cell_prior=np.zeros(n_loc),
        round_p_empty=np.asarray(p_empty, f64),
        common_round=np.asarray(common_round, i32),
        common_mech=np.asarray(common_mech, i32),
        common_p=np.asarray(common_p, f64),
        member_ptr=np.asarray(member_ptr, i32),
        member_loc_ptr=np.arange(n_member + 1, dtype=i32),
        member_locs=np.arange(n_loc, dtype=i32),
        member_mech_ptr=np.asarray(mm_ptr, i32),
        member_mechs=np.asarray(member_mechs, i32),
        member_p=np.asarray(member_p, f64),
        member_mech_p=np.asarray(member_mech_p, f64),
        all_mech=np.asarray(all_mech, i32),
        all_meas=np.asarray(all_meas, np.int64),
        all_p=np.full(len(all_mech), all_p),
        corr_loc=np.zeros((0, 2), i32),
        corr_wire=np.zeros((0, 2), i32),
        corr_p3=empty_f,
        corr_logF=np.zeros((0, 3, 3)),
        corr_frac=np.zeros((0, 2)),
        corr_logF_cell=np.zeros((0, 3, 3)),
    )


@dataclass
class Cell:
    """
    One cell of a round: a member's locations, or a run of dead ones.

    Attributes:
        priors: Its locations' first-loss priors, in time order.
        member: `()`: dead; one `(mechanism, q)`: a single-mechanism member
            that a loss at each location fires at q; several: a dummy (a loss
            here is the dummy), each mechanism fired at its q.

    """

    priors: Sequence[float]
    member: Sequence[tuple[str, float]] = ()


@dataclass
class LocRound:
    """
    One round of a location-built wire.

    Attributes:
        cells: Its cells, in time order.
        commons: `[(mechanism, common_p), ...]` on the t node it opens (none
            on a wire's first round).

    """

    cells: Sequence[Cell]
    commons: Sequence[tuple[str, float]] = ()


@dataclass
class LocWire:
    """
    A wire of `location_dem`: its rounds, and a chain's pre cell (dead
    locations before its first round's cells).

    Attributes:
        rounds: Its rounds; one round is a one-round wire.
        pre: The pre cell's location priors, in time order.

    """

    rounds: Sequence[LocRound]
    pre: Sequence[float] = ()

    def locations(self) -> list[tuple[int, int, float]]:
        """
        Its locations in time order, as `(round, cell, prior)`; the pre cell's
        cell is -1.
        """
        out = [(0, -1, float(p)) for p in self.pre]
        for r, rd in enumerate(self.rounds):
            for c, cell in enumerate(rd.cells):
                out += [(r, c, float(p)) for p in cell.priors]
        return out


#: A correlated pair: `(wire_a, location_a, wire_c, location_c, (pA, pC, p3))`,
#: each location by its place among its wire's (`LocWire.locations`), the
#: hazards and pair probability of `map_to_context.pairs`' table.
Pair = tuple[int, int, int, int, tuple[float, float, float]]


def location_dem(
    wires: Sequence[LocWire],
    pairs: Sequence[Pair] = (),
    *,
    n_P: int = 3,
    names: list[str] | None = None,
) -> Any:
    """
    Build the `DemContext` of wires given by their locations.

    Each wire is heralded by its own measurement and has an all-round mechanism
    of its own at 1/2.

    Args:
        wires: The wires.
        pairs: The correlated pairs.
        n_P: Pauli mechanisms before the loss block.
        names: Filled with the loss mechanisms' names, in loss-block order.

    Returns:
        The context.

    """
    from alg_decoder.dem_tools.context import DemContext, cell_logF
    from alg_decoder.dem_tools.map_to_context.pairs import _logF

    loss: dict[str, int] = {}
    mech_meas: list[int] = []

    def mech(name: str, w: int) -> int:
        if name not in loss:
            loss[name] = len(mech_meas)
            mech_meas.append(w)
        return loss[name]

    loc_meas, loc_slot, loc_prior, loc_share = [], [], [], []
    loc_start, loc_end, mech_of_edge, edge_probs = [], [], [], []
    round_ptr, round_lo, round_hi, round_P, round_prior = [0], [], [], [], []
    cell_ptr, cell_prior, wire_pre, p_empty = [0], [], [], []
    member_ptr, member_loc_ptr, member_locs = [0], [0], []
    mm_ptr, member_mechs, member_p, member_mech_p = [0], [], [], []
    common_round, common_mech, common_p = [], [], []
    all_mech, all_meas, first_loc = [], [], []
    for w, wire in enumerate(wires):
        locs = wire.locations()
        first_loc.append(len(loc_meas))
        total = sum(p for _, _, p in locs)
        pre = sum(wire.pre)
        wire_pre.append(pre)
        one = len(wire.rounds) == 1
        masses = [
            sum(sum(c.priors) for c in rd.cells) + (pre if r == 0 else 0.0)
            for r, rd in enumerate(wire.rounds)
        ]
        next_loc = len(loc_meas)
        for r, rd in enumerate(wire.rounds):
            rnd = len(round_P)
            round_lo.append(next_loc)
            if r == 0:
                for p in wire.pre:
                    loc_meas.append(w)
                    loc_slot.append(-1)
                    loc_prior.append(p)
                    loc_share.append(p / total)
                    loc_start.append(len(mech_of_edge))
                    loc_end.append(len(mech_of_edge))
                next_loc += len(wire.pre)
            for name, p in rd.commons:
                common_round.append(rnd)
                common_mech.append(mech(name, w))
                common_p.append(p)
            empty = 1.0
            for c, cell in enumerate(rd.cells):
                cell_prior.append(float(sum(cell.priors)))
                here = list(range(next_loc, next_loc + len(cell.priors)))
                for loc, p in zip(here, cell.priors):
                    loc_meas.append(w)
                    loc_slot.append(c)
                    loc_prior.append(p)
                    loc_share.append(p / total)
                    loc_start.append(len(mech_of_edge))
                    for name, q in cell.member:
                        mech_of_edge.append(mech(name, w))
                        edge_probs.append(q)
                    loc_end.append(len(mech_of_edge))
                next_loc += len(cell.priors)
                if not cell.member:
                    continue
                weight = (
                    [p / total for p in cell.priors]
                    if one
                    else [p / masses[r] for p in cell.priors]
                )
                if len(cell.member) == 1:  # the mechanism itself
                    name, q = cell.member[0]
                    member_p.append(sum(x * q for x in weight))
                    member_mechs.append(mech(name, w))
                    member_mech_p.append(1.0)
                else:  # the dummy: its cell, each edge at its q
                    member_p.append(sum(weight))
                    for name, q in cell.member:
                        member_mechs.append(mech(name, w))
                        member_mech_p.append(q)
                empty -= member_p[-1]
                mm_ptr.append(len(member_mechs))
                member_locs.extend(here)
                member_loc_ptr.append(len(member_locs))
            round_hi.append(next_loc)
            cell_ptr.append(len(cell_prior))
            member_ptr.append(len(member_p))
            p_empty.append(max(empty, 1e-12))
            round_prior.append(masses[r] - (pre if r == 0 else 0.0))
            round_P.append(1.0 if one else masses[r] / total)
        round_ptr.append(len(round_P))
        all_mech.append(mech(f"all{w}", w))
        all_meas.append(w)

    corr_loc, corr_wire, corr_p3, corr_logF, corr_frac, corr_cell = (
        [] for _ in range(6)
    )
    for wa, la, wc, lc, (pa, pc, p3) in pairs:
        ends = [(wa, first_loc[wa] + la), (wc, first_loc[wc] + lc)]
        frac = []
        for w, loc in ends:
            slot = loc_slot[loc]
            chain = len(wires[w].rounds) >= 2
            cell = (
                cell_prior[cell_ptr[_round_of(round_lo, round_hi, loc)] + slot]
                if chain and slot >= 0
                else 0.0
            )
            frac.append(min(loc_prior[loc] / cell, 1.0) if cell > 0 else 1.0)
        F = _logF(pa, pc, p3)
        corr_loc.append([loc for _, loc in ends])
        corr_wire.append([w for w, _ in ends])
        corr_p3.append(p3)
        corr_logF.append(F)
        corr_frac.append(frac)
        corr_cell.append(cell_logF(F, frac[0], frac[1]))

    if names is not None:
        names[:] = sorted(loss, key=loss.__getitem__)
    n_loss = len(mech_meas)
    n_mech = n_P + n_loss
    i32, f64 = np.int32, np.float64
    return DemContext(
        num_mech_pauli=n_P,
        num_mech=n_mech,
        num_measurements=len(wires),
        num_detectors=1,
        num_observables=1,
        H_csr=sp.csr_matrix(np.ones((1, n_mech), np.uint8)),
        L_csr=sp.csr_matrix(np.zeros((1, n_mech), np.uint8)),
        pauli_p=np.full(n_P, 1e-3),
        pauli_llr=np.full(n_P, np.log(999.0), np.float32),
        cond_llr=np.linspace(1.0, 5.0, n_loss).astype(np.float32),
        mech_meas=np.asarray(mech_meas, np.int64),
        mech_kind=np.ones(n_loss, np.int8),
        num_unheralded_loss=0,
        loc_meas=np.asarray(loc_meas, np.int64),
        loc_mech_start=np.asarray(loc_start, i32),
        loc_mech_end=np.asarray(loc_end, i32),
        mech_of_edge=np.asarray(mech_of_edge, i32),
        edge_probs=np.asarray(edge_probs, f64),
        loc_slot=np.asarray(loc_slot, i32),
        loc_prior=np.asarray(loc_prior, np.float32),
        loc_hazard=np.zeros(len(loc_meas)),
        loc_share=np.asarray(loc_share, f64),
        wire_meas=np.arange(len(wires), dtype=np.int64),
        round_ptr=np.asarray(round_ptr, i32),
        round_lo=np.asarray(round_lo, i32),
        round_hi=np.asarray(round_hi, i32),
        wire_pre_prior=np.asarray(wire_pre, f64),
        round_prior=np.asarray(round_prior, f64),
        round_P=np.asarray(round_P, f64),
        cell_ptr=np.asarray(cell_ptr, i32),
        cell_prior=np.asarray(cell_prior, f64),
        round_p_empty=np.asarray(p_empty, f64),
        common_round=np.asarray(common_round, i32),
        common_mech=np.asarray(common_mech, i32),
        common_p=np.asarray(common_p, f64),
        member_ptr=np.asarray(member_ptr, i32),
        member_loc_ptr=np.asarray(member_loc_ptr, i32),
        member_locs=np.asarray(member_locs, i32),
        member_mech_ptr=np.asarray(mm_ptr, i32),
        member_mechs=np.asarray(member_mechs, i32),
        member_p=np.asarray(member_p, f64),
        member_mech_p=np.asarray(member_mech_p, f64),
        all_mech=np.asarray(all_mech, i32),
        all_meas=np.asarray(all_meas, np.int64),
        all_p=np.full(len(all_mech), 0.5),
        corr_loc=np.asarray(corr_loc, i32).reshape(-1, 2),
        corr_wire=np.asarray(corr_wire, i32).reshape(-1, 2),
        corr_p3=np.asarray(corr_p3, f64),
        corr_logF=np.asarray(corr_logF, f64).reshape(-1, 3, 3),
        corr_frac=np.asarray(corr_frac, f64).reshape(-1, 2),
        corr_logF_cell=np.asarray(corr_cell, f64).reshape(-1, 3, 3),
    )


def _round_of(lo: list[int], hi: list[int], loc: int) -> int:
    """The round whose locations hold `loc`."""
    return next(r for r, (a, b) in enumerate(zip(lo, hi)) if a <= loc < b)


__all__ = [
    "Cell",
    "LocRound",
    "LocWire",
    "Member",
    "Pair",
    "Round",
    "general_dem",
    "location_dem",
    "plain",
]
