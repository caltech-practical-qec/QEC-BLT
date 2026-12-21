"""
Sweep engines shared by fixed groups of ladders: how many a group needs.

Only the ladders of atoms whose loss is heralded are live in a window. An
engine serves one live ladder, and a group of `GROUP` ladders shares a few
engines; a window runs short when some group has more live ladders than
engines.

The groups are `GROUP` consecutive ladders in the decoder's own order, the
data-atom ladders and the ancilla ladders apart. No two ladders of a group
meet in a two-qubit gate (`pairs_inside_groups` counts the correlation patch
factors that would say otherwise), and the error model loses atoms together
only at a two-qubit gate, so the ladders of a group are independent and the
chance that more than m of them are live is exact for their own
probabilities. Over a window's groups the chances are added (the union
bound), which needs no independence between groups.

A ladder's chance to be live is the sum of the error model's prior
probabilities of its loss locations, which is at least its true value. The
chance to run short is compared with the failure rate of a 12-round shot, the
rounds one window commits (`failure_rates`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from alg_decoder.loss.correlation import Correlation
from scripts.fpga_estimates import window

#: Ladders that share a set of engines.
GROUP = 24
#: Engines a group, the paper's choice: data-atom ladders, ancilla ladders.
ENGINES = {"data": 9, "ancilla": 7}
#: A window may run short at most this often against a failed shot.
MARGIN = 100
COUNTS = Path(__file__).resolve().parent / "failure_counts.json"

Float64Array = npt.NDArray[np.float64]


def wire_chances(p: float) -> tuple[Float64Array, npt.NDArray[np.int64]]:
    """
    Give every ladder's chance to be live in a body window at rate `p`.

    Args:
        p: the paper's physical error rate.

    Returns:
        `(chance, rungs)`: float64 `[n_wire]` and each ladder's rungs in the
        DEM (two or more: a data atom's), in the decoder's wire order.

    """
    c = window.body_context(p)
    rp = np.asarray(c.round_ptr, dtype=np.int64)
    lo = np.asarray(c.round_lo, dtype=np.int64)
    hi = np.asarray(c.round_hi, dtype=np.int64)
    prior = np.asarray(c.loc_prior, dtype=np.float64)
    pre = np.asarray(c.wire_pre_prior, dtype=np.float64)
    first, last = lo[rp[:-1]], hi[rp[1:] - 1]
    chance = np.array(
        [pre[w] + prior[a:b].sum() for w, (a, b) in enumerate(zip(first, last))]
    )
    return chance, np.diff(rp)


def live(p: float) -> dict[str, Float64Array]:
    """
    Split the ladders' chances to be live by kind of atom.

    Args:
        p: the paper's physical error rate.

    Returns:
        "data" and "ancilla" to float64 `[n]`, in the decoder's wire order.

    """
    chance, rungs = wire_chances(p)
    return {"data": chance[rungs >= 2], "ancilla": chance[rungs == 1]}


def more_than(chances: Float64Array, m: int) -> float:
    """
    Give the chance that more than `m` of some independent events happen.

    Args:
        chances: float `[n]` each event's probability.
        m: the count that must be exceeded.

    Returns:
        P(at least m + 1 events).

    """
    dist = np.zeros(chances.size + 1)
    dist[0] = 1.0
    for q in chances:
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    return float(dist[m + 1 :].sum())


def short(chances: Float64Array, m: int) -> float:
    """
    Bound the chance that a group of a window runs short of engines.

    Args:
        chances: float `[n]` the ladders' chances to be live, one kind.
        m: the engines a group.

    Returns:
        The sum over the groups of `GROUP` consecutive ladders of the chance
        that more than `m` are live.

    """
    return sum(
        more_than(chances[i : i + GROUP], m) for i in range(0, chances.size, GROUP)
    )


def patch_factors(p: float = window.SHAPE_RATE) -> Correlation:
    """
    Return the body window's correlation patch factors.

    Args:
        p: the paper's physical error rate.

    Returns:
        The graph's correlated pairs.

    Raises:
        ValueError: If the graph was built without them.

    """
    corr = window.body_graph(p).corr
    if corr is None:
        raise ValueError("the body window's graph has no correlation patch factors")
    return corr


def pairs_inside_groups() -> tuple[int, int]:
    """
    Count the correlation patch factors whose two ladders share a group.

    Returns:
        `(inside, pairs)`: the patch factors that join two ladders of one
        group, and all patch factors of the body window.

    """
    g = window.body_graph()
    rungs = np.diff(np.asarray(g.round_ptr, dtype=np.int64))
    group = np.full(rungs.size, -1, dtype=np.int64)
    for kind, sel in enumerate((rungs >= 2, rungs == 1)):
        ids = np.flatnonzero(sel)
        group[ids] = kind * rungs.size + np.arange(ids.size) // GROUP
    wires = np.asarray(patch_factors().wire, dtype=np.int64)
    return int((group[wires[:, 0]] == group[wires[:, 1]]).sum()), int(wires.shape[0])


def active_pairs(p: float) -> float:
    """
    Give the expected number of patch factors with both ladders live.

    A patch factor is one two-qubit gate of two atoms; both are lost at it
    with probability p3. With a and c the atoms' chances to be live,
    P(both live) = a c + (1 - a)(1 - c) p3 / (1 - p3).

    Args:
        p: the paper's physical error rate.

    Returns:
        The expectation over the body window's patch factors.

    """
    corr = patch_factors(p)
    chance, _ = wire_chances(p)
    wires = np.asarray(corr.wire, dtype=np.int64)
    if np.unique(np.sort(wires, axis=1), axis=0).shape[0] != wires.shape[0]:
        raise ValueError("two patch factors on one pair of ladders")
    p3 = 1.0 - np.exp(np.asarray(corr.logF, dtype=np.float64)[:, 2, 2])
    a, b = chance[wires[:, 0]], chance[wires[:, 1]]
    return float((a * b + (1 - a) * (1 - b) * p3 / (1 - p3)).sum())


def failure_rates() -> tuple[float, float, dict[float, float]]:
    """
    Read the failure rate of a 12-round shot the engines are sized against.

    Returns:
        `(slope, intercept, measured)`: the least-squares line through the
        four fit points of `failure_counts.json` in log failure rate against
        log p, and the paper evaluation's failure rate at each of its rates.

    """
    data = json.loads(COUNTS.read_text())
    fit = np.array(data["fit_points"]["points"], dtype=np.float64)
    slope, icpt = np.polyfit(np.log(fit[:, 0]), np.log(fit[:, 1] / fit[:, 2]), 1)
    measured = {row[0]: row[1] / row[2] for row in data["paper_eval"]["points"]}
    return float(slope), float(icpt), measured


def report() -> list[str]:
    """
    Size the engines and say how often a window runs short.

    Returns:
        The report's lines.

    """
    slope, icpt, measured = failure_rates()
    inside, pairs = pairs_inside_groups()
    lines = [
        f"== groups of {GROUP} consecutive ladders; engines a group: "
        f"{ENGINES['data']} data-atom, {ENGINES['ancilla']} ancilla",
        f"correlation patch factors that join two ladders of one group: {inside} "
        f"of {pairs:,}",
        f"failure of a 12-round shot, fit through four points: p^{slope:.2f}",
        "== by physical error rate",
    ]
    for p in sorted(measured):
        q = live(p)
        fit = float(np.exp(icpt + slope * np.log(p)))
        need = {
            k: next(m for m in range(1, GROUP + 1) if short(v, m) <= fit / MARGIN)
            for k, v in q.items()
        }
        s = sum(short(q[k], ENGINES[k]) for k in q)
        lines.append(
            f"p {p * 100:.2f}%: live data-atom ladders {q['data'].mean() * 100:.2f}%, "
            f"ancilla {q['ancilla'].mean() * 100:.2f}%; window short {s:.2e}; "
            f"failure by the fit {fit:.2e}, short/failure {s / fit * 100:.2f}%; "
            f"measured failure {measured[p]:.2e}, short/failure "
            f"{s / measured[p] * 100:.2f}%; fewest engines for short <= "
            f"failure/{MARGIN} by the fit: data {need['data']}, ancilla "
            f"{need['ancilla']}; patch factors with both ladders live, expected "
            f"{active_pairs(p):.1f}"
        )
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
