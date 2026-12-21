"""
Factor graphs for the GPU sweep's tests, and an exact reference for its soft
merge.

- `general_wires`: random wires of the general ladder (any number of rounds,
  several commons on a t node, dummies, a mechanism on two nodes, one-round
  wires, rounds without members), for `ladder_dems.general_dem`.
- `location_wires`: random location-built wires with correlated pairs, for
  `ladder_dems.location_dem` (pre cells, dead cells, dummies, memberless
  one-round wires).
- `twinned_dem`: a general DEM whose H and L make some loss mechanisms twins
  of Pauli mechanisms (several per Pauli: plain, common and member ones).
- `exact_soft_wire`: one wire's exact messages with the merged Pauli bits of
  its soft edges, by float64 enumeration (one sweep is exact on a wire's tree;
  a soft edge's merged variable is its mechanism XOR the Pauli).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from ladder_dems import Cell, LocRound, LocWire, Pair, Round, general_dem, plain


def general_wires(rng: np.random.Generator, n_wire: int, big: bool = True) -> list:
    """
    Random general wires; `big=False` keeps them small enough to enumerate
    (at most 3 rounds, 2 members of 2 edges, 2 commons).
    """
    k = itertools.count()
    wires = []
    for _ in range(n_wire):
        R = int(rng.choice([1, 1, 2, 3, 4, 6] if big else [1, 2, 3]))
        Ps = rng.dirichlet(np.ones(R)) if R > 1 else [1.0]
        names: list[str] = []
        rounds = []
        for i in range(R):
            n_mem = int(rng.integers(0, 4 if big else 3))
            ps = rng.dirichlet(np.ones(n_mem + 1)) * 0.9 if n_mem else []
            members: list[Any] = []
            for m in range(n_mem):
                if big and names and rng.random() < 0.2:  # on a second node
                    members.append(plain(float(ps[m]), str(rng.choice(names))))
                elif rng.random() < 0.5:
                    members.append(plain(float(ps[m]), f"m{next(k)}"))
                else:
                    n_edge = int(rng.integers(1, 4 if big else 3))
                    edges = [
                        (f"m{next(k)}", float(rng.uniform(0.1, 0.9)))
                        for _ in range(n_edge)
                    ]
                    members.append((float(ps[m]), edges))
                names += [e for e, _ in members[-1][1]]
            commons = []
            if i > 0:
                for _ in range(int(rng.integers(0, 3))):
                    commons.append((f"c{next(k)}", float(rng.uniform(0.1, 0.9))))
            rounds.append(Round(float(Ps[i]), members, commons))
        wires.append(rounds)
    return wires


def location_wires(
    rng: np.random.Generator, n_wire: int
) -> tuple[list[LocWire], list[Pair]]:
    """Random location-built wires and one correlated pair per wire."""
    k = itertools.count()
    wires = []
    for _ in range(n_wire):
        R = int(rng.choice([1, 1, 2, 3, 4]))
        rounds = []
        for i in range(R):
            cells = []
            for _ in range(int(rng.integers(1, 4))):
                priors = list(rng.uniform(1e-3, 1e-2, int(rng.integers(1, 3))))
                kind = rng.random()
                member: tuple[tuple[str, float], ...] = ()
                if 0.3 <= kind < 0.7:
                    member = ((f"m{next(k)}", float(rng.uniform(0.2, 1.0))),)
                elif kind >= 0.7:
                    member = tuple(
                        (f"m{next(k)}", float(rng.uniform(0.2, 0.9)))
                        for _ in range(int(rng.integers(2, 4)))
                    )
                cells.append(Cell(priors, member))
            commons = (
                []
                if i == 0
                else [
                    (f"c{next(k)}", float(rng.uniform(0.2, 0.8)))
                    for _ in range(int(rng.integers(0, 3)))
                ]
            )
            rounds.append(LocRound(cells, commons))
        pre = list(rng.uniform(1e-3, 1e-2, int(rng.integers(0, 2)))) if R >= 2 else []
        wires.append(LocWire(rounds, pre))
    n_loc = [len(w.locations()) for w in wires]
    pairs: list[Pair] = []
    for _ in range(n_wire):
        a, c = (int(x) for x in rng.choice(n_wire, 2, replace=False))
        p = tuple(float(x) for x in rng.uniform(1e-3, 1e-2, 3))
        pairs.append(
            (a, int(rng.integers(n_loc[a])), c, int(rng.integers(n_loc[c])), p)
        )
    return wires, pairs


def twinned_dem(rng: np.random.Generator, n_wire: int = 6, n_P: int = 4) -> Any:
    """
    A small general DEM in which 3 * n_P loss mechanisms are each the twin of
    a random Pauli: every mechanism a distinct H column, a twin its Pauli's
    H and L.
    """
    wires = general_wires(rng, n_wire, big=False)
    n = general_dem(wires, n_P=n_P).num_mech
    n_det = 24
    H = np.zeros((n_det, n), np.uint8)
    L = np.zeros((2, n), np.uint8)
    seen: set[bytes] = set()
    for j in range(n):
        while True:
            col = rng.integers(0, 2, n_det).astype(np.uint8)
            if col.any() and col.tobytes() not in seen:
                seen.add(col.tobytes())
                H[:, j] = col
                break
    for c in rng.choice(np.arange(n_P, n), size=min(n - n_P, 3 * n_P), replace=False):
        j = int(rng.integers(n_P))
        H[:, c], L[:, c] = H[:, j], L[:, j]
    return general_dem(wires, n_P=n_P, H=H, L=L)


def exact_soft_wire(
    g: Any, w: int, lam: np.ndarray, soft: dict[int, float]
) -> dict[int, float]:
    """
    Wire w's exact messages to its node columns, float64, unclipped.

    Args:
        g: the factor graph.
        w: the wire.
        lam: float64 `[num_mech]` the check-side evidence per column.
        soft: column -> the p1 of the Pauli merged into it (its soft edges).

    Returns:
        column -> log Z(m = 0) / Z(m = 1) - lam, m the column's variable (its
        mechanism, XOR its Pauli on a soft edge).

    """
    r0, R = int(g.round_ptr[w]), int(g.round_ptr[w + 1] - g.round_ptr[w])

    def rng_of(ptr: Any, i: int) -> range:
        return range(int(ptr[i]), int(ptr[i + 1]))

    members = [(i, m) for i in range(R) for m in rng_of(g.member_ptr, r0 + i)]
    nodes: list[tuple[str, int, Any, int]] = []  # (kind, round, index, column)
    for i in range(R):
        for k in rng_of(g.common_ptr, r0 + i):
            nodes.append(("c", i, k, int(g.common_mech[k])))
        for m in rng_of(g.member_ptr, r0 + i):
            for j in rng_of(g.member_mech_ptr, m):
                nodes.append(("e", i, (m, j), int(g.member_mechs[j])))
    if not nodes:
        return {}
    softs = [k for k, n in enumerate(nodes) if n[3] in soft]
    n_m, n_n = len(members), len(nodes)
    bits = np.array(list(itertools.product([0, 1], repeat=n_m + n_n + len(softs))))
    bits = bits.astype(bool)
    d = {mem: bits[:, k] for k, mem in enumerate(members)}
    e = bits[:, n_m : n_m + n_n]
    var = e.copy()  # each column's variable: a soft edge's is e XOR its Pauli
    weight = np.ones(bits.shape[0])
    for s_k, k in enumerate(softs):
        pi = bits[:, n_m + n_n + s_k]
        var[:, k] ^= pi
        p1 = soft[nodes[k][3]]
        weight *= np.where(pi, p1, 1.0 - p1)
    weight *= np.exp(-(var * np.array([lam[n[3]] for n in nodes])).sum(axis=1))
    Z = np.zeros(bits.shape[0])
    for lost in range(R):  # the round the wire is lost in
        wk = np.full(bits.shape[0], float(g.round_P[r0 + lost]) if R >= 2 else 1.0)
        for i in range(R):
            ms = list(rng_of(g.member_ptr, r0 + i))
            fired = [d[(i, m)] for m in ms]
            n_fired = np.sum(fired, axis=0) if fired else np.zeros(bits.shape[0])
            excl = np.where(n_fired == 0, float(g.round_p_empty[r0 + i]), 0.0)
            for f, m in zip(fired, ms):
                excl = np.where((n_fired == 1) & f, float(g.member_p[m]), excl)
            wk *= excl if (R == 1 or i == lost) else (n_fired == 0)
        for k, (kind, i, idx, _) in enumerate(nodes):
            x = e[:, k]
            if kind == "c":  # on t_i: fires only when lost before round i
                p = float(g.common_p[idx])
                wk *= np.where(x, p, 1.0 - p) if lost < i else ~x
            else:
                m, j = idx
                a = float(g.member_mech_p[j])
                wk *= np.where(d[(i, m)], np.where(x, a, 1.0 - a), ~x)
        Z += wk
    Z *= weight
    return {
        n[3]: float(np.log(Z[~var[:, k]].sum() / Z[var[:, k]].sum()) - lam[n[3]])
        for k, n in enumerate(nodes)
    }


__all__ = ["exact_soft_wire", "general_wires", "location_wires", "twinned_dem"]
