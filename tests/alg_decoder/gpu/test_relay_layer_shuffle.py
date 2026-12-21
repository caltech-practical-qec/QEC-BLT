"""
The relay's `layer_shuffle`: one cut, its layers visited in a new sequence each
captured iteration.

No layer ever holds other checks than the cut's; only the sequence changes. The
engine holds the cut once and a sequence per iteration, which decodes as the
same orders written out in full.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

pytestmark = pytest.mark.gpu

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph

#: Leg 0's and a later leg's iterations: few, so a test builds few orders.
GAMMA0_ITERS, LEG_ITERS = 6, 4


def _layers(m: int) -> int:
    """Return a layer count above 2 that cuts `m` checks into equal layers."""
    return next(k for k in (24, 16, 12, 8, 6, 4, 3) if m % k == 0)


def _relay(ctx: FactorGraph, K: int, **order: Any) -> GpuRelayBP:
    """Build a relay on `ctx` as `stages.gpu.build_tier` does, the ladder off."""
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import DEFAULT_PHASE, GpuRelayBP

    dc_pad, dv_pad = compute_degree_padding(ctx.H_csr)
    phase = replace(
        DEFAULT_PHASE,
        num_sets=2,
        quorum=1,
        gamma0_iters=GAMMA0_ITERS,
        leg_max_iter=LEG_ITERS,
    )
    return GpuRelayBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        dc_pad=dc_pad,
        dv_pad=dv_pad,
        phase=phase,
        K=K,
        batch_size=64,
        ladder_ctx=ctx,
        blend_alpha=0.0,
        **order,
    )


def _orders(relay: GpuRelayBP) -> list[npt.NDArray[np.int32]]:
    """Return the check order of every captured iteration, leg 0's first."""
    from relay_orders import iteration_orders

    return iteration_orders(relay)


@pytest.mark.parametrize("check_order", [0, 7, -2, -3])
def test_every_iteration_visits_the_layers_of_the_one_cut(
    dem_graph: FactorGraph, check_order: int
) -> None:
    from alg_decoder.gpu.kernels.common import schedule_order

    m = int(dem_graph.H_csr.shape[0])
    K = _layers(m)
    cut = schedule_order(dem_graph.H_csr, K, check_order)
    cut = np.arange(m, dtype=np.int32) if cut is None else cut
    layers = {tuple(row) for row in cut.reshape(K, -1).tolist()}

    orders = _orders(_relay(dem_graph, K, check_order=check_order, layer_shuffle=5))

    assert len(orders) == GAMMA0_ITERS + LEG_ITERS
    for order in orders:
        # each layer of the iteration is a whole layer of the cut, checks in
        # the cut's order, and every layer of the cut is visited once
        visited = [tuple(row) for row in order.reshape(K, -1).tolist()]
        assert set(visited) == layers
        assert len(visited) == len(layers)
    sequences = {tuple(order.reshape(K, -1)[:, 0].tolist()) for order in orders}
    assert len(sequences) > 1, "every iteration visited the layers in one sequence"


def test_the_sequences_are_drawn_one_a_captured_iteration(
    dem_graph: FactorGraph,
) -> None:
    # the draws a decode is a function of: one permutation of the K layers a
    # captured iteration from the seed's generator, leg 0's first
    K = _layers(int(dem_graph.H_csr.shape[0]))
    relay = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    assert relay._seq0 is not None and relay._seqN is not None
    rng = np.random.default_rng(5)
    for seq in (*relay._seq0, *relay._seqN):
        assert np.array_equal(seq, rng.permutation(K))


def test_the_sequences_are_the_seed_s(dem_graph: FactorGraph) -> None:
    K = _layers(int(dem_graph.H_csr.shape[0]))
    a = _orders(_relay(dem_graph, K, check_order=-2, layer_shuffle=5))
    b = _orders(_relay(dem_graph, K, check_order=-2, layer_shuffle=5))
    c = _orders(_relay(dem_graph, K, check_order=-2, layer_shuffle=6))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_the_cut_is_on_the_device_once(dem_graph: FactorGraph) -> None:
    import cupy as cp

    from alg_decoder.gpu.kernels.common import schedule_order

    K = _layers(int(dem_graph.H_csr.shape[0]))
    relay = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    # one order for both legs, and a sequence of its K layers per iteration
    assert relay._orders0 is relay._ordersN and len(relay._orders0) == 1
    cut = schedule_order(dem_graph.H_csr, K, -2)
    assert np.array_equal(cp.asnumpy(relay._orders0[0][0]), cut)
    assert relay._seq0 is not None and relay._seqN is not None
    assert (len(relay._seq0), len(relay._seqN)) == (GAMMA0_ITERS, LEG_ITERS)
    for seq in (*relay._seq0, *relay._seqN):
        assert sorted(seq.tolist()) == list(range(K))
    # without it, no sequences: an order per iteration, or one for all
    assert _relay(dem_graph, K, check_order=-2)._seq0 is None
    assert _relay(dem_graph, K, reshuffle=5)._seq0 is None


@pytest.mark.parametrize("equal_layers", [True, False])
def test_a_decode_is_that_of_the_orders_written_out(
    dem_graph: FactorGraph, equal_layers: bool
) -> None:
    """
    A relay handed each iteration's order written out in full (a copy of the
    cut per iteration, with its own touched variables) decodes every shot as
    the one that holds the cut once, bit for bit.
    """
    import cupy as cp

    from alg_decoder.gpu.kernels.common import layer_touched_vars

    m = int(dem_graph.H_csr.shape[0])
    K = _layers(m) if equal_layers else next(k for k in range(5, 40) if m % k)
    once = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    full = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    written = []
    for order in _orders(full):
        flat, offsets = layer_touched_vars(dem_graph.H_csr, K, order)
        written.append((cp.asarray(order), cp.asarray(flat), offsets))
    full._orders0, full._ordersN = written[:GAMMA0_ITERS], written[GAMMA0_ITERS:]
    full._seq0 = full._seqN = None

    rng = np.random.default_rng(20261121)
    llr = dem_graph.channel_llr_base.astype(np.float64)
    p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
    err = (rng.random((96, p.size)) < p).astype(np.uint8)
    det = ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8)
    a, b = once.run(det), full.run(det)

    assert 0.2 < np.asarray(a["converged"], dtype=bool).mean()
    assert set(a) == set(b)
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


def test_off_is_the_one_fixed_order(dem_graph: FactorGraph) -> None:
    from alg_decoder.gpu.kernels.common import schedule_order

    K = _layers(int(dem_graph.H_csr.shape[0]))
    relay = _relay(dem_graph, K, check_order=-2)
    (order,) = {tuple(o.tolist()) for o in _orders(relay)}
    assert order == tuple(schedule_order(dem_graph.H_csr, K, -2).tolist())


def test_a_decode_on_shuffled_layers_reproduces_its_syndromes(
    dem_graph: FactorGraph,
) -> None:
    rng = np.random.default_rng(20261120)
    llr = dem_graph.channel_llr_base.astype(np.float64)
    p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
    err = (rng.random((256, p.size)) < p).astype(np.uint8)
    det = ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8)
    K = _layers(int(dem_graph.H_csr.shape[0]))

    out = _relay(dem_graph, K, check_order=-2, layer_shuffle=5).run(det)

    accepted = np.asarray(out["converged"], dtype=bool)
    assert accepted.mean() > 0.5
    found = np.asarray(out["correction"], dtype=np.uint8)[accepted]
    assert np.array_equal((dem_graph.H_csr @ found.T).T % 2, det[accepted])


@pytest.mark.parametrize(
    ("order", "match"),
    [
        ({"layer_shuffle": -1}, "layer_shuffle"),
        ({"layer_shuffle": 5, "reshuffle": 5}, "one of them"),
    ],
)
def test_settings_that_name_no_order_are_refused(
    dem_graph: FactorGraph, order: dict[str, int], match: str
) -> None:
    K = _layers(int(dem_graph.H_csr.shape[0]))
    with pytest.raises(ValueError, match=match):
        _relay(dem_graph, K, **order)


def test_layers_of_two_sizes_keep_positions_of_their_size(
    dem_graph: FactorGraph,
) -> None:
    from alg_decoder.gpu.kernels.common import layer_ranges, schedule_order

    m = int(dem_graph.H_csr.shape[0])
    K = next(k for k in range(5, 40) if m % k)
    ranges = layer_ranges(m, K)
    cut = schedule_order(dem_graph.H_csr, K, -2)
    layers = {tuple(cut[ls:le].tolist()) for ls, le in ranges}

    orders = _orders(_relay(dem_graph, K, check_order=-2, layer_shuffle=5))

    assert len({tuple(o.tolist()) for o in orders}) > 1
    for order in orders:
        # the schedule cuts every order at the same positions: each must hold
        # a whole layer of the cut, so a longer layer stays among the first
        assert {tuple(order[ls:le].tolist()) for ls, le in ranges} == layers


def test_relays_that_run_one_pass_share_its_orders_and_free_them(
    dem_graph: FactorGraph,
) -> None:
    import gc

    from alg_decoder.gpu import relay as relay_mod

    K = _layers(int(dem_graph.H_csr.shape[0]))
    gc.collect()  # earlier tests' relays: a relay is freed by the collector
    before = len(relay_mod._ORDER_SETS)
    a = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    b = _relay(dem_graph, K, check_order=-2, layer_shuffle=5)
    other = _relay(dem_graph, K, check_order=-2, layer_shuffle=6)

    # one pass, one set of orders on the card; another seed is another pass
    assert a._orders0 is b._orders0 and a._ordersN is b._ordersN
    assert other._orders0 is not a._orders0
    assert len(relay_mod._ORDER_SETS) == before + 2
    # a shared set is what a relay of its own would have drawn
    kept = [o.copy() for o in _orders(a)]
    del a, b, other
    gc.collect()
    assert len(relay_mod._ORDER_SETS) == before  # freed with their last relay
    again = _orders(_relay(dem_graph, K, check_order=-2, layer_shuffle=5))
    assert all(np.array_equal(x, y) for x, y in zip(kept, again, strict=True))
