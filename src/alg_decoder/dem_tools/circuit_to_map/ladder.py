"""
Build the ladder of every wire from its loss mechanisms' supports.

A wire's positions are its locations in time order, 1 to n; a mechanism's
support is the set of positions enabling it. Only structure is built here; the
probabilities come with the noise (`map_to_context.rounds`, `members`).

A mechanism enabled at every position is an all-round error, outside the
ladder. One whose support is a prefix {1, ..., m}, 2 <= m < n, is a common
error on the t node before position m+1: it fires iff the wire was lost before
it. Every other mechanism is an exact-round error at each position of its
support. Rounds are the maximal runs between non-empty t nodes; within a round,
positions enabling the same set of exact-round errors form one member of the
round's mutual-exclusion factor (a single error or a dummy node's set).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import LossMechanisms


class Ladder(NamedTuple):
    """
    Every wire's ladder, CSR over wires -> rounds -> members.

    All indices are global; a wire with no loss mechanism has no entry.

    Attributes:
        wire_meas: int64 `[n_wire]`: per wire, its heralding measurement.
        wire_structured: bool `[n_wire]`: at most one common per t node, only
            single-mechanism members, no mechanism on two members, no anti-common.
        round_ptr: int32 `[n_wire + 1]`: its rounds.
        round_lo: int32 `[n_round]`: per round, its first location.
        round_hi: int32 `[n_round]`: one past its last.
        common_round: int32 `[n_common]`: per common error, the round its t opens.
        common_mech: int32 `[n_common]`: its mechanism.
        member_ptr: int32 `[n_round + 1]`: per round, its members.
        member_loc_ptr: int32 `[n_member + 1]`: per member, its locations.
        member_locs: int32: those locations.
        member_mech_ptr: int32 `[n_member + 1]`: per member, its mechanisms.
        member_mechs: int32: those mechanisms: one, or a dummy's set.
        all_mech: int32 `[n_all]`: the all-round mechanisms.
        all_meas: int64 `[n_all]`: their wire's measurement.
        loc_slot: int32 `[n_loc]`: per location, its slot (-1: pre cell / none).
        anti_round: int32 `[n_anti]`: per anti-common, the round its t opens
            (empty without `anti_commons`).
        anti_mech: int32 `[n_anti]`: its mechanism.

    """

    wire_meas: npt.NDArray[np.int64]
    wire_structured: npt.NDArray[np.bool_]
    round_ptr: npt.NDArray[np.int32]
    round_lo: npt.NDArray[np.int32]
    round_hi: npt.NDArray[np.int32]
    common_round: npt.NDArray[np.int32]
    common_mech: npt.NDArray[np.int32]
    member_ptr: npt.NDArray[np.int32]
    member_loc_ptr: npt.NDArray[np.int32]
    member_locs: npt.NDArray[np.int32]
    member_mech_ptr: npt.NDArray[np.int32]
    member_mechs: npt.NDArray[np.int32]
    all_mech: npt.NDArray[np.int32]
    all_meas: npt.NDArray[np.int64]
    loc_slot: npt.NDArray[np.int32]
    anti_round: npt.NDArray[np.int32] = np.zeros(0, np.int32)
    anti_mech: npt.NDArray[np.int32] = np.zeros(0, np.int32)

    @classmethod
    def empty(cls, n_loc: int) -> Ladder:
        """
        Build the empty ladder over `n_loc` locations (the linear model's).

        Args:
            n_loc: Number of locations.

        Returns:
            The empty ladder, `loc_slot` -1 everywhere.

        """
        i32, i64 = np.zeros(0, np.int32), np.zeros(0, np.int64)
        start = np.zeros(1, np.int32)  # a CSR pointer over nothing
        return cls(
            wire_meas=i64,
            wire_structured=np.zeros(0, bool),
            round_ptr=start,
            round_lo=i32,
            round_hi=i32,
            common_round=i32,
            common_mech=i32,
            member_ptr=start,
            member_loc_ptr=start,
            member_locs=i32,
            member_mech_ptr=start,
            member_mechs=i32,
            all_mech=i32,
            all_meas=i64,
            loc_slot=np.full(n_loc, -1, np.int32),
        )


#: The `Ladder` fields only `anti_commons` fills; a saved map holds them only
#: when they are not empty.
OPTIONAL = ("anti_round", "anti_mech")


class _Wire(NamedTuple):
    """
    One wire's ladder (`_wire`). Locations are global indices.

    Attributes:
        rounds: (first location, one past the last) per round, in time order.
        commons: (round the common error's t node opens, mechanism).
        members: Per round: [(its locations, its mechanisms as a sorted tuple)].
        alls: The all-round mechanisms, sorted.
        structured: Memory-structured (`Ladder.wire_structured`).
        slots: Per position of the wire: its slot in its round (-1: pre cell).
        antis: (round the anti-common error's t node opens, mechanism).

    """

    rounds: list[tuple[int, int]]
    commons: list[tuple[int, int]]
    members: list[list[tuple[list[int], tuple[int, ...]]]]
    alls: list[int]
    structured: bool
    slots: list[int]
    antis: list[tuple[int, int]]


def _supports(edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    """
    Map each mechanism to the positions enabling it, in increasing order.

    `edges` lists (position, mechanism) in position order, with at most one
    edge per (location, mechanism); the dict keeps first-appearance order.
    """
    support: dict[int, list[int]] = defaultdict(list)
    for position, mech in edges:
        support[mech].append(position)
    return support


def _assign(
    support: dict[int, list[int]], n: int, anti_commons: bool
) -> tuple[list[int], dict[int, list[int]], dict[int, int], dict[int, list[int]]]:
    """
    Apply the assignment rule: return `(alls, commons, suffixes, r_errors)`.

    Positions are 0-based here. alls: mechanisms enabled at all n positions.
    commons: prefix length m >= 2 -> mechanisms with support {0, ..., m-1}.
    suffixes (empty without `anti_commons`): mechanism -> k for a support
    {k, ..., n-1}, the anti-common candidates `_wire` decides on. r_errors:
    position -> the other mechanisms enabled there.
    """
    alls: list[int]
    commons: dict[int, list[int]]
    suffixes: dict[int, int]
    r_errors: dict[int, list[int]]
    alls, commons, suffixes, r_errors = [], {}, {}, defaultdict(list)
    for mech, positions in support.items():
        m = len(positions)
        is_prefix = positions == list(range(m))  # exactly {0, 1, ..., m-1}
        is_suffix = positions == list(range(n - m, n))  # exactly {n-m, ..., n-1}
        if m == n:
            alls.append(mech)
        elif is_prefix and m >= 2:
            commons.setdefault(m, []).append(mech)
        elif anti_commons and is_suffix and m >= 2:
            suffixes[mech] = n - m
        else:
            for position in positions:
                r_errors[position].append(mech)
    return alls, commons, suffixes, r_errors


def _round_cuts(
    commons: dict[int, list[int]], antis: dict[int, list[int]], n: int
) -> list[int]:
    """
    List the round boundaries: 0, each non-empty t node's position, and n.
    """
    return [0, *sorted(set(commons) | set(antis)), n]


def _members_and_slots(
    lo: int, a: int, b: int, r_errors: dict[int, list[int]], slots: list[int]
) -> list[tuple[list[int], tuple[int, ...]]]:
    """
    Return the members of the round `[a, b)` and write each position's slot.

    `lo` is the wire's first location. Slots lay a round out in cells, in time
    order: a member's positions share a slot, a run of member-less positions is
    one dead slot, and a member-less first position of the wire is the pre cell
    (-1).
    """
    # r-error set (sorted mechanisms) -> its positions' locations
    locations_of: dict[tuple[int, ...], list[int]] = {}
    # r-error set -> its slot; () is the current dead run's
    slot_of: dict[tuple[int, ...], int] = {}
    n_slots = 0
    in_dead_run = False
    for position in range(a, b):
        errors = tuple(sorted(r_errors[position]))
        if errors:
            locations_of.setdefault(errors, []).append(lo + position)
            if errors not in slot_of:
                slot_of[errors] = n_slots
                n_slots += 1
            in_dead_run = False
        elif position == 0:
            continue  # the pre cell: no slot (and no run starts here)
        else:
            if not in_dead_run:  # a new run of member-less positions
                slot_of[()] = n_slots
                n_slots += 1
            in_dead_run = True
        slots[position] = slot_of[errors]
    return [(locations, errors) for errors, locations in locations_of.items()]


def _lay_out(
    lo: int,
    n: int,
    commons: dict[int, list[int]],
    antis: dict[int, list[int]],
    r_errors: dict[int, list[int]],
) -> tuple[list[int], list[tuple[int, int]], list[Any], list[int]]:
    """
    Lay out a wire of n positions: return `(cuts, rounds, members, slots)`.
    """
    cuts = _round_cuts(commons, antis, n)
    rounds: list[tuple[int, int]]
    members: list[list[tuple[list[int], tuple[int, ...]]]]
    rounds, members, slots = [], [], [-1] * n
    for a, b in zip(cuts[:-1], cuts[1:]):
        rounds.append((lo + a, lo + b))
        members.append(_members_and_slots(lo, a, b, r_errors, slots))
    return cuts, rounds, members, slots


def _wire(
    lo: int, hi: int, edges: list[tuple[int, int]], anti_commons: bool = False
) -> _Wire:
    """
    Build one wire's ladder from its (position, mechanism) edges.

    With `anti_commons`, suffix errors start as exact-round errors; each that
    lands on two or more members becomes an anti-common, and the wire is laid
    out again until none does.
    """
    n = hi - lo
    alls, commons, suffixes, r_base = _assign(_supports(edges), n, anti_commons)
    as_anti: set[int] = set()
    while True:
        antis: dict[int, list[int]] = {}
        r_errors = defaultdict(list, {k: list(v) for k, v in r_base.items()})
        for mech, k in sorted(suffixes.items()):
            if mech in as_anti:
                antis.setdefault(k, []).append(mech)
            else:
                for position in range(k, n):
                    r_errors[position].append(mech)
        cuts, rounds, members, slots = _lay_out(lo, n, commons, antis, r_errors)
        on_members = Counter(
            mech for ms in members for _, mechs in ms for mech in mechs
        )
        new = {c for c in suffixes if c not in as_anti and on_members[c] >= 2}
        if not new:
            break
        as_anti |= new

    # common errors, by the round their t node opens (round i starts at cut i)
    common_list: list[tuple[int, int]] = []
    anti_list: list[tuple[int, int]] = []
    for i, m in enumerate(cuts[1:-1], start=1):
        for mech in commons.get(m, []):
            common_list.append((i, mech))
        for mech in antis.get(m, []):
            anti_list.append((i, mech))

    seen: set[int]
    seen, on_two_members = set(), False
    for round_members in members:
        for _, mechs in round_members:
            if seen & set(mechs):
                on_two_members = True
            seen |= set(mechs)
    one_common_per_t = all(len(mechs) == 1 for mechs in commons.values())
    single_mech = all(
        len(mechs) == 1 for round_members in members for _, mechs in round_members
    )
    structured = not on_two_members and one_common_per_t and single_mech and not antis
    return _Wire(
        rounds, common_list, members, sorted(alls), structured, slots, anti_list
    )


def ladder(
    locs: Locations, loss_mechs: LossMechanisms, anti_commons: bool = False
) -> Ladder:
    """
    Build the general per-wire ladder description.

    Args:
        locs: The circuit's locations.
        loss_mechs: Its loss mechanisms and edges.
        anti_commons: Put a suffix-support error {k, ..., n}, 2 <= k <= n-1,
            that would land on two or more members on an anti-common: the t
            node before position k, firing iff the wire was not lost before k.

    Returns:
        The ladder, CSR over wires, rounds and members, with global indices.

    """
    out: dict[str, Any]
    loc_meas = locs.loc_meas
    cs, ce, coe = (
        loss_mechs.loc_mech_start,
        loss_mechs.loc_mech_end,
        loss_mechs.mech_of_edge,
    )
    out, loc_slot = defaultdict(list), np.full(len(loc_meas), -1, np.int32)
    for k in ("round_ptr", "member_ptr", "member_loc_ptr", "member_mech_ptr"):
        out[k].append(0)
    bounds = np.flatnonzero(np.diff(loc_meas, prepend=-1, append=-1))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        edges = [
            (li - lo, int(c)) for li in range(lo, hi) for c in coe[cs[li] : ce[li]]
        ]
        if not edges:
            continue  # a wire with no loss mechanism has no ladder
        w = _wire(int(lo), int(hi), edges, anti_commons)
        loc_slot[lo:hi] = w.slots
        r0 = len(out["round_lo"])
        out["wire_meas"].append(int(loc_meas[lo]))
        out["wire_structured"].append(w.structured)
        out["all_mech"] += w.alls
        out["all_meas"] += [int(loc_meas[lo])] * len(w.alls)
        out["common_round"] += [r0 + i for i, _ in w.commons]
        out["common_mech"] += [c for _, c in w.commons]
        out["anti_round"] += [r0 + i for i, _ in w.antis]
        out["anti_mech"] += [c for _, c in w.antis]
        for (a, b), ms in zip(w.rounds, w.members):
            out["round_lo"].append(a)
            out["round_hi"].append(b)
            for ls, cl in ms:
                out["member_locs"] += ls
                out["member_mechs"] += cl
                out["member_loc_ptr"].append(len(out["member_locs"]))
                out["member_mech_ptr"].append(len(out["member_mechs"]))
            out["member_ptr"].append(len(out["member_loc_ptr"]) - 1)
        out["round_ptr"].append(len(out["round_lo"]))
    dtypes = {"wire_structured": bool, "wire_meas": np.int64, "all_meas": np.int64}
    keys = (
        "wire_meas wire_structured round_ptr round_lo round_hi common_round "
        "common_mech member_ptr member_loc_ptr member_locs member_mech_ptr "
        "member_mechs all_mech all_meas anti_round anti_mech"
    ).split()
    out = {k: np.asarray(out[k], dtypes.get(k, np.int32)) for k in keys}
    return Ladder(**out, loc_slot=loc_slot)
