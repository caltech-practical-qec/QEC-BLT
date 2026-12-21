"""
The loss sweep's logic, counted on the decoder's factor graph.

Two kinds of step are counted, read off the decoder's message rules
(`src/alg_decoder/cpu/kernels/ladder_rules.h` and `patch.h`):

- a COMPARE-SELECT UNIT: a two-input log-sum, log(e^a + e^b), of two values
  that both change from sweep to sweep (`logaddexp_f`; the max* rule).
- a TABLE: a step whose result depends on one changing value and constants of
  the graph (`hard_cond_to_var`, `cond_to_mech`, `bsc_llr`): a 64-entry lookup
  on the sweep's 6-bit words.

Sums, differences and constants are not counted. Each ladder is counted with
all loss mechanisms live and all correlation patch factors active. Exclusions
are counted SHARED (the leave-one-out sums from one chain of partial sums from
each end; the paper's count) and DIRECT (each sum its own chain, as the
reference kernels evaluate them); the script prints both.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from alg_decoder.loss.graph import FactorGraph
from alg_decoder.loss.soft_merge import FullMerge

#: Compare-select units of one correlation patch factor: each end's three
#: states are a log-sum over the other end's three (`corr_to_endpoint`).
PAIR_UNITS = 12
#: The rules, in the order they are printed.
RULES = ("hop", "to_rung", "link", "exclusion", "twin", "dummy", "location")


def leave_one_out(n: int, *, shared: bool) -> int:
    """
    Count the log-sums of "for each of n terms, the log-sum of the others".

    Args:
        n: the number of terms.
        shared: partial sums from each end are reused (3 n - 6); otherwise
            each of the n sums is a chain of its own (n (n - 2)).

    Returns:
        The compare-select units; 0 for n < 3 (the other term is the sum).

    """
    if n < 3:
        return 0
    return 3 * n - 6 if shared else n * (n - 2)


def rung_exclusion(n: int, *, shared: bool) -> tuple[int, int]:
    """
    Count an exclusion under a rung (`excl_messages` with its rung variable).

    To the rung: the log-sum of all n terms, then with the empty share, a
    constant (1 table). To the members: the rung's message with the empty
    share (1 table), the leave-one-out sums, and one more log-sum a member (n
    units). The sum of all terms is n - 1 units direct; shared, it is one
    unit, the forward chain of partial sums and the last term.

    Args:
        n: the rung's members.
        shared: as `leave_one_out`.

    Returns:
        `(units, tables)`: (0, 0) without a member, (0, 2) for one member
        (the hard conditional both ways), else (4 n - 5, 2) shared and
        (n^2 - 1, 2) direct.

    """
    if n == 0:
        return 0, 0
    if n == 1:
        return 0, 2
    all_terms = 1 if shared else n - 1
    return all_terms + leave_one_out(n, shared=shared) + n, 2


def one_rung_exclusion(n: int, *, patched: bool, shared: bool) -> tuple[int, int]:
    """
    Count the exclusion of a one-rung ladder (`excl_messages` without a rung
    variable): the leave-one-out sums and one log-sum a member with the empty
    share.

    Args:
        n: the ladder's members.
        patched: patch factors end on the ladder, so its empty share is a
            value of the sweep (the location model's) and not a constant.
        shared: as `leave_one_out`.

    Returns:
        `(units, tables)`: (0, 0) for fewer than two members (one member is
        its prior factor).

    """
    if n < 2:
        return 0, 0
    loo = leave_one_out(n, shared=shared)
    return (loo + n, 0) if patched else (loo, n)


def location_units(
    atom_member: npt.ArrayLike, end_atoms: npt.ArrayLike, *, shared: bool
) -> tuple[int, int]:
    """
    Count the location model of a one-rung ladder that patch factors end on
    (`patch.h` `patch_atoms_in`, `patch_atoms_out`).

    In: a member's weight is the log-sum over its locations, and the empty
    weight the log-sum over all locations. Out: each location with a member
    takes its member's message through one table (`excl_to_atom`), and each
    patch end at location t takes the log-sum of the locations before t and
    of those after it.

    Args:
        atom_member: int `[n_loc]` each location's member, -1 for none.
        end_atoms: int `[n_end]` the location of each patch end.
        shared: the "before" and "after" sums of all ends come from one
            chain from each end of the ladder; otherwise each end has its own.

    Returns:
        `(units, tables)`.

    """
    member = np.asarray(atom_member, dtype=np.int64)
    ends = np.asarray(end_atoms, dtype=np.int64)
    n_loc = member.size
    if n_loc == 0:
        return 0, 0
    per_member = Counter(member[member >= 0].tolist())
    units = sum(k - 1 for k in per_member.values()) + (n_loc - 1)
    tables = int((member >= 0).sum())
    if ends.size == 0:
        return units, tables
    if shared:
        units += max(int(ends.max()) - 1, 0) + max(n_loc - int(ends.min()) - 2, 0)
    else:
        units += sum(max(t - 1, 0) + max(n_loc - t - 2, 0) for t in ends.tolist())
    return units, tables


@dataclass(frozen=True)
class WireUnits:
    """
    The steps of every ladder of a graph, by rule.

    Attributes:
        rungs: int `[n_wire]` each ladder's rungs (its positions).
        units: rule name to int `[n_wire]` compare-select units.
        tables: rule name to int `[n_wire]` tables.
        pairs: the graph's correlation patch factors.

    """

    rungs: npt.NDArray[np.int64]
    units: dict[str, npt.NDArray[np.int64]]
    tables: dict[str, npt.NDArray[np.int64]]
    pairs: int

    @property
    def wire_units(self) -> npt.NDArray[np.int64]:
        """Each ladder's compare-select units, the patch factors' own left out."""
        total: npt.NDArray[np.int64] = np.stack(list(self.units.values())).sum(axis=0)
        return total

    @property
    def wire_tables(self) -> npt.NDArray[np.int64]:
        """Each ladder's tables."""
        total: npt.NDArray[np.int64] = np.stack(list(self.tables.values())).sum(axis=0)
        return total

    @property
    def total_units(self) -> int:
        """Every ladder's compare-select units and the patch factors'."""
        return int(self.wire_units.sum()) + PAIR_UNITS * self.pairs

    @property
    def total_tables(self) -> int:
        """Every ladder's tables."""
        return int(self.wire_tables.sum())


def wire_units(g: FactorGraph, *, shared: bool = True) -> WireUnits:
    """
    Count the steps of every ladder of a factor graph.

    On rungs 1 .. R - 2, the backward hop and (with members) the message to the
    rung cost 1 unit at a patch end, else 1 table; the forward hop costs 1 unit.
    Each common of a multi-rung ladder costs 2 tables; a one-mechanism member at
    p = 1 costs 2 tables if it may merge with a Pauli twin; any other member
    costs 2 tables an edge.

    Args:
        g: the decoder's factor graph (with or without correlation patches).
        shared: as `leave_one_out`.

    Returns:
        The counts by ladder and rule.

    """
    rp = np.asarray(g.round_ptr, dtype=np.int64)
    mp = np.asarray(g.member_ptr, dtype=np.int64)
    mmp = np.asarray(g.member_mech_ptr, dtype=np.int64)
    cp = np.asarray(g.common_ptr, dtype=np.int64)
    edge_p = np.asarray(g.member_mech_p, dtype=np.float64)
    soft_x = np.asarray(FullMerge.of(g).tables(g)["p1x"]) > 0
    n_wire = rp.size - 1
    rungs = np.diff(rp)
    units: dict[str, npt.NDArray[np.int64]] = {
        k: np.zeros(n_wire, dtype=np.int64) for k in RULES
    }
    tables: dict[str, npt.NDArray[np.int64]] = {
        k: np.zeros(n_wire, dtype=np.int64) for k in RULES
    }
    corr = g.corr
    atom_ends: dict[int, list[int]] = {}
    rung_ends: dict[int, set[int]] = {}
    if corr is not None:
        flat = zip(
            corr.wire.reshape(-1).tolist(),
            corr.round.reshape(-1).tolist(),
            corr.atom.reshape(-1).tolist(),
        )
        for w, i, a in flat:
            if a >= 0:
                atom_ends.setdefault(w, []).append(a)
            else:
                rung_ends.setdefault(w, set()).add(i)
    for w in range(n_wire):
        r0, n_r = int(rp[w]), int(rungs[w])
        chain = n_r >= 2
        patched = rung_ends.get(w, set())
        for i in range(n_r):
            r = r0 + i
            n = int(mp[r + 1] - mp[r])
            inner = chain and 1 <= i <= n_r - 2
            if inner:
                # forward: two values; backward: a constant unless a patch
                # factor weights this rung
                units["hop"][w] += 1 + int(i in patched)
                tables["hop"][w] += int(i not in patched)
                if n > 0:
                    units["to_rung"][w] += int(i in patched)
                    tables["to_rung"][w] += int(i not in patched)
            if chain:
                u, t = rung_exclusion(n, shared=shared)
                tables["link"][w] += 2 * int(cp[r + 1] - cp[r])
            else:
                u, t = one_rung_exclusion(n, patched=w in atom_ends, shared=shared)
            units["exclusion"][w] += u
            tables["exclusion"][w] += t
            for m in range(int(mp[r]), int(mp[r + 1])):
                j0, j1 = int(mmp[m]), int(mmp[m + 1])
                if j1 - j0 == 1 and edge_p[j0] == 1.0:
                    tables["twin"][w] += 2 * int(soft_x[j0])
                else:
                    tables["dummy"][w] += 2 * (j1 - j0)
        if corr is not None and not chain:
            a0, a1 = int(corr.atom_ptr[w]), int(corr.atom_ptr[w + 1])
            u, t = location_units(
                corr.atom_member[a0:a1], atom_ends.get(w, []), shared=shared
            )
            units["location"][w], tables["location"][w] = u, t
    return WireUnits(rungs, units, tables, 0 if corr is None else corr.num_pairs)


def on_grid(*probabilities: float) -> tuple[int, ...]:
    """
    Put probabilities on the fixed-point sweep's grid: their logs as 6-bit
    words of step 0.5. Two steps whose constants agree there are one table.

    Args:
        *probabilities: the constants of a step.

    Returns:
        Each one's log in half units, clipped to the word.

    """
    logs = np.log(np.maximum(np.asarray(probabilities, dtype=np.float64), 1e-30))
    return tuple(np.clip(np.round(logs / 0.5), -31, 31).astype(int).tolist())


def table_steps(g: FactorGraph) -> list[dict[tuple[object, ...], tuple[int, ...]]]:
    """
    List every ladder's tables with the constants each is built from.

    A shared engine holds, for each table, one copy for each distinct set of
    constants among the ladders it serves. The keys name a step by its place
    on the ladder (rule, rung, member), so the same step of two ladders of
    one shape has the same key.

    Args:
        g: the decoder's factor graph.

    Returns:
        For each ladder, step key to the step's constants on the sweep's
        grid; as many steps as `wire_units` counts tables.

    """
    rp = np.asarray(g.round_ptr, dtype=np.int64)
    mp = np.asarray(g.member_ptr, dtype=np.int64)
    mmp = np.asarray(g.member_mech_ptr, dtype=np.int64)
    cp = np.asarray(g.common_ptr, dtype=np.int64)
    edge_p = np.asarray(g.member_mech_p, dtype=np.float64)
    soft = FullMerge.of(g).tables(g)
    p1c, p1x = np.asarray(soft["p1c"]), np.asarray(soft["p1x"])
    corr = g.corr
    rung_ends: dict[int, set[int]] = {}
    has_atoms: npt.NDArray[np.bool_] = np.zeros(rp.size - 1, dtype=np.bool_)
    if corr is not None:
        has_atoms = np.diff(np.asarray(corr.atom_ptr, dtype=np.int64)) > 0
        ends = zip(corr.wire.reshape(-1).tolist(), corr.round.reshape(-1).tolist())
        for w, i in ends:
            if i >= 0:
                rung_ends.setdefault(w, set()).add(i)
    out: list[dict[tuple[object, ...], tuple[int, ...]]] = []
    for w in range(rp.size - 1):
        steps: dict[tuple[object, ...], tuple[int, ...]] = {}
        r0, n_r = int(rp[w]), int(rp[w + 1] - rp[w])
        chain = n_r >= 2
        patched = rung_ends.get(w, set())
        for i in range(n_r):
            r = r0 + i
            n = int(mp[r + 1] - mp[r])
            if chain and 1 <= i <= n_r - 2 and i not in patched:
                steps["hop", i] = on_grid(g.round_P[r])
                if n > 0:
                    steps["to_rung", i] = on_grid(g.round_P[r])
            if chain:
                for j, k in enumerate(range(int(cp[r]), int(cp[r + 1]))):
                    const = on_grid(g.common_p[k], *([p1c[k]] if p1c[k] > 0 else []))
                    steps["link", i, j, "in"] = steps["link", i, j, "out"] = const
                if n >= 1:
                    const = on_grid(g.member_p[mp[r]] if n == 1 else g.round_p_empty[r])
                    steps["excl", i, "in"] = steps["excl", i, "out"] = const
            elif n >= 2 and not has_atoms[w]:
                for m in range(n):
                    steps["excl", i, m] = on_grid(g.round_p_empty[r])
            for k, m in enumerate(range(int(mp[r]), int(mp[r + 1]))):
                j0, j1 = int(mmp[m]), int(mmp[m + 1])
                if j1 - j0 == 1 and edge_p[j0] == 1.0:
                    if p1x[j0] > 0:
                        const = on_grid(p1x[j0])
                        steps["twin", i, k, "in"] = steps["twin", i, k, "out"] = const
                    continue
                for j in range(j0, j1):
                    const = on_grid(edge_p[j], *([p1x[j]] if p1x[j] > 0 else []))
                    steps["dummy", i, k, j - j0, "in"] = const
                    steps["dummy", i, k, j - j0, "out"] = const
        if corr is not None and not chain:
            a0, a1 = int(corr.atom_ptr[w]), int(corr.atom_ptr[w + 1])
            for a in range(a0, a1):
                if corr.atom_member[a] >= 0:
                    q = float(corr.atom_q[a])
                    steps["location", a - a0] = on_grid(q, 1.0 - q)
        out.append(steps)
    return out


def report(g: FactorGraph, label: str) -> list[str]:
    """
    Describe a graph's ladders and their steps.

    Args:
        g: the factor graph.
        label: what the graph is, for the first line.

    Returns:
        The report's lines.

    """
    rp = np.asarray(g.round_ptr, dtype=np.int64)
    rungs = np.diff(rp)
    members = np.diff(np.asarray(g.member_ptr, dtype=np.int64))
    links = np.diff(np.asarray(g.common_ptr, dtype=np.int64))
    wire_of = np.repeat(np.arange(rungs.size), rungs)
    mem_w = np.bincount(wire_of, weights=members, minlength=rungs.size).astype(int)
    link_w = np.bincount(wire_of, weights=links, minlength=rungs.size).astype(int)
    data, anc = rungs >= 2, rungs == 1
    lines = [
        f"== {label}",
        f"ladders {rungs.size:,}: {int(data.sum()):,} of data atoms (two or more "
        f"rungs), {int(anc.sum()):,} of ancilla atoms (one rung)",
        f"rungs a ladder: {sorted(Counter(rungs.tolist()).items())}; longest "
        f"{int(rungs.max())}",
        f"loss mechanisms under exclusions {int(members.sum()):,}, link variables "
        f"{int(links.sum()):,}; most on one data-atom ladder "
        f"{int((mem_w + link_w)[data].max())}, on one ancilla ladder "
        f"{int((mem_w + link_w)[anc].max())}",
        f"members of one exclusion: {sorted(Counter(members.tolist()).items())}",
    ]
    if g.corr is not None:
        w = np.asarray(g.corr.wire)
        both = data[w[:, 0]] & data[w[:, 1]]
        mixed = data[w[:, 0]] ^ data[w[:, 1]]
        lines.append(
            f"correlation patch factors {g.corr.num_pairs:,}: {int(mixed.sum()):,} "
            f"join a data-atom and an ancilla ladder, {int(both.sum()):,} two "
            f"data-atom ladders, {int((~both & ~mixed).sum()):,} two ancilla ladders"
        )
    for shared in (True, False):
        c = wire_units(g, shared=shared)
        wu, wt = c.wire_units, c.wire_tables
        how = "shared leave-one-out sums" if shared else "direct leave-one-out sums"
        by_u = ", ".join(f"{k} {int(v.sum()):,}" for k, v in c.units.items())
        by_t = ", ".join(f"{k} {int(v.sum()):,}" for k, v in c.tables.items())
        lines += [
            f"-- {how}",
            f"   compare-select units by rule: {by_u}, pair {PAIR_UNITS * c.pairs:,}",
            f"   tables by rule: {by_t}",
            f"   own logic for every ladder: {c.total_units:,} compare-select "
            f"units ({int(wu.sum()):,} on the ladders, {PAIR_UNITS * c.pairs:,} "
            f"in the patch factors) and {c.total_tables:,} tables",
            f"   largest data-atom ladder: {int(wu[data].max())} units, "
            f"{int(wt[data].max())} tables; largest ancilla ladder: "
            f"{int(wu[anc].max())} units, {int(wt[anc].max())} tables",
        ]
    return lines


def full_report() -> list[str]:
    """
    Describe the body window's ladders and their steps, without and with the
    correlation patch factors.

    Returns:
        The report's lines.

    """
    from scripts.fpga_estimates import window

    lines: list[str] = []
    for patches, label in (
        (False, "body window, no correlation patch factors"),
        (True, "body window, with correlation patch factors (the tuned decoder)"),
    ):
        lines += report(window.body_graph(patches=patches), label)
    return lines


if __name__ == "__main__":
    print("\n".join(full_report()))
