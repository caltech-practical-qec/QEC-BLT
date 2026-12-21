"""
The soft-conditional merge's plan on the factor graph (`loss.soft_merge`):
its census on the headline gross r12 DEM, its per-shot choice against a
reference loop, and the full merge's freeze and prior XOR.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.loss.soft_merge import SoftPlan

#: the committed headline DEM: gross r12, one-bit teleportation every 4 rounds
HEADLINE = "gross144_z_r12_onebit4_dep0.001_ls0.0005_l20.001_c0.5_li0.0001"


@pytest.fixture(scope="module")
def graph() -> FactorGraph:
    from decode_contexts import committed_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(committed_dem(HEADLINE))


def test_the_twins_on_the_headline_dem(graph: FactorGraph) -> None:
    """
    The census of `soft_plan` on the committed DEM: every pair a role the
    plan handles; erase_determined's readout flips are plain twins (all-round
    mechanisms).
    """
    from alg_decoder.loss.soft_merge import COMMON, GAUGE, soft_plan

    plan = soft_plan(graph, graph.twin_pairs)
    k = plan.kind[plan.twin >= 0]
    assert plan.skipped == 0
    assert (plan.twin >= 0).sum() == len(graph.twin_pairs) == 17219
    assert plan.pauli.size == 13470
    assert (k == GAUGE).sum() == 2160 and (k == COMMON).sum() == 586
    # the plain twins are first in each Pauli's preference order
    first_plain = plan.kind[:, 0] == GAUGE
    plain = (plan.kind == GAUGE) & (plan.twin >= 0)
    assert (plain.any(axis=1) == first_plain).all()
    live = np.zeros((1, graph.num_mech - graph.num_mech_pauli), dtype=bool)
    r = int(np.flatnonzero(first_plain)[0])

    def plain_merged(live: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        merged, kind, _ = plan.choose(live)
        return cast("npt.NDArray[np.bool_]", merged & (kind == GAUGE))

    live[0, plan.twin[r, 0] - plan.n_P] = True
    assert plain_merged(live)[0, r]
    assert not plain_merged(np.zeros_like(live)).any()


def test_the_prior_xor_merge_groups_twin_pairs_in_any_order(graph: FactorGraph) -> None:
    """
    `PriorXorMerge.of` reads each Pauli's plain twins as one run. The DEM
    tools hand the pairs sorted by Pauli; pairs in another order give the
    same merge, not runs cut wherever a Pauli repeats.
    """
    from alg_decoder.loss.soft_merge import PriorXorMerge

    def twins(pairs: npt.NDArray[np.int64]) -> dict[int, list[int]]:
        g = PriorXorMerge.of(graph, pairs)
        return {
            int(p): sorted(g.mechs[g.ptr[i] : g.ptr[i + 1]].tolist())
            for i, p in enumerate(g.pauli)
        }

    pairs = np.asarray(graph.twin_pairs, dtype=np.int64)
    want = twins(pairs)
    assert len(want) > 1 and all(want.values())
    order = np.random.default_rng(0).permutation(len(pairs))
    assert twins(pairs[order]) == want


def _choose_by_loop(
    plan: SoftPlan, live: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    """`choose` as an unvectorized loop: the reference the fast path must equal."""
    n_shots = live.shape[0]
    n_c, K = plan.twin.shape
    first = np.full((n_shots, n_c), K, dtype=np.int16)
    loss, r_of, k_of = plan._by_loss
    b_idx, c_idx = np.nonzero(live)
    lo = np.searchsorted(loss, c_idx, side="left")
    hi = np.searchsorted(loss, c_idx, side="right")
    cnt = hi - lo
    if cnt.sum():
        pos = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        bb = np.repeat(b_idx, cnt)
        np.minimum.at(first, (bb, r_of[pos]), k_of[pos].astype(np.int16))
    merged = first < K
    k = np.minimum(first, K - 1).astype(np.int64)
    rows = np.broadcast_to(np.arange(n_c), (n_shots, n_c))
    kind = np.where(merged, plan.kind[rows, k], -1)
    return merged, kind, np.where(merged, plan.edge[rows, k], -1)


@pytest.mark.parametrize("frac", [0.0, 0.02, 0.3])
def test_the_vectorized_choice_and_the_full_merge_are_the_loop_s(
    graph: FactorGraph, frac: float
) -> None:
    """
    `choose` bit for bit against the reference loop, and `FullMerge.apply`
    against its definition (each merged Pauli frozen; a plain first twin at
    the XOR of the two priors), on random liveness (none, sparse, dense).
    """
    from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR
    from alg_decoder.loss.soft_merge import GAUGE, FullMerge

    fm = FullMerge.of(graph)
    plan = fm.plan
    assert np.unique(plan.pauli).size == plan.pauli.size  # the freeze's scatter
    rng = np.random.default_rng(7)
    n_loss = graph.num_mech - graph.num_mech_pauli
    live = rng.random((6, n_loss)) < frac
    got: Any
    want: Any
    for got, want in zip(plan.choose(live), _choose_by_loop(plan, live)):
        assert got.dtype == want.dtype and np.array_equal(got, want)

    llr = rng.normal(0, 5, (6, graph.num_mech)).astype(np.float32)
    llr[:, plan.n_P :] = np.where(live, rng.normal(0, 2, live.shape), BIG_LLR)
    merged, kind, _edge = _choose_by_loop(plan, llr[:, plan.n_P :] < FROZEN_THR)
    assert merged.any() == (frac > 0)  # the scatter is exercised
    want = llr.astype(np.float64)
    first = plan.first_live(llr[:, plan.n_P :] < FROZEN_THR)
    for b, r in zip(*np.nonzero(merged)):
        j = plan.pauli[r]
        if kind[b, r] == GAUGE:  # the plain twin carries both: P(one fires)
            t = plan.twin[r, first[b, r]]
            p1, p2 = (1.0 / (1.0 + np.exp(float(llr[b, c]))) for c in (j, t))
            p = p1 * (1 - p2) + p2 * (1 - p1)
            want[b, t] = np.log((1 - p) / p)
        want[b, j] = BIG_LLR
    got, merges = fm.apply(llr)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-4)
    assert (got[:, plan.pauli][merged] == np.float32(BIG_LLR)).all()
    assert np.array_equal(merges, merged.sum(axis=1))


@pytest.mark.parametrize("density", [0.0, 0.002, 0.2, 1.0])
def test_first_entries_are_the_nonzero_of_first_live(
    graph: FactorGraph, density: float
) -> None:
    """
    `SoftPlan.first_entries` finds each Pauli's first live twin from the live
    entries alone: the pairs `np.nonzero(first < K)` lists, in its order, and
    their positions, of `first_live` on the dense liveness.
    """
    from alg_decoder.loss.soft_merge import FullMerge

    plan = FullMerge.of(graph).plan
    rng = np.random.default_rng(4)
    live = rng.random((7, int(graph.num_mech) - plan.n_P)) < density
    first = plan.first_live(live)
    b, c = np.nonzero(first < plan.twin.shape[1])
    got_b, got_c, got_k = plan.first_entries(*np.nonzero(live))
    assert got_b.tolist() == b.tolist() and got_c.tolist() == c.tolist()
    assert got_k.tolist() == first[b, c].tolist()
    assert bool(b.size) == bool(density)
