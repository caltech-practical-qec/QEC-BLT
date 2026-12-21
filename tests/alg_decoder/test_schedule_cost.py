"""
The latency model (`alg_decoder.schedule_cost`): a stage's layers, the passes
an iteration takes on logic of a given size, and its two limits (the layers
when the logic holds each whole, the edges over the capacity when it is small);
a cascade's reads on a factor graph, and those of `loss_budget_stack_2026_11`
on the windows its budgets were placed on.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import local_configs
import numpy as np
import pytest
import scipy.sparse as sp

from alg_decoder import config
from alg_decoder import schedule_cost as SC
from alg_decoder.gpu.kernels.common import canonical_csr

if TYPE_CHECKING:
    from alg_decoder.contract import DecodeContext
    from alg_decoder.loss.graph import FactorGraph


def _H(m: int = 37, n: int = 90, seed: int = 3) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    return sp.csr_matrix((rng.random((m, n)) < 0.15).astype(np.uint8))


def test_layer_edges_are_the_rows_of_each_layer_in_schedule_order() -> None:
    H = _H()
    row = np.diff(H.indptr)
    e = SC.layer_edges(H, 5)
    # 37 checks in 5 layers: the first two hold 8, the rest 7
    sizes = [8, 8, 7, 7, 7]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    want = [int(row[a:b].sum()) for a, b in zip(starts[:-1], starts[1:], strict=True)]
    assert e.tolist() == want and int(e.sum()) == H.nnz
    # the reversed order walks the rows from the last
    rev = SC.layer_edges(H, 5, check_order=-1)
    want_rev = [
        int(row[::-1][a:b].sum()) for a, b in zip(starts[:-1], starts[1:], strict=True)
    ]
    assert rev.tolist() == want_rev and int(rev.sum()) == H.nnz
    # a seeded order moves edges between layers, never loses one
    assert int(SC.layer_edges(H, 5, check_order=7).sum()) == H.nnz
    # more layers than checks: one check per layer
    assert SC.layer_edges(H, 10_000).tolist() == row.tolist()


def test_colored_layers_are_priced_as_the_stage_runs_them() -> None:
    from alg_decoder.gpu.kernels.common import colored_check_order, layer_ranges

    H = _H()
    m = H.shape[0]
    nnz = np.diff(H.indptr)
    for k in (5, 9):
        ends = np.concatenate([[0], np.cumsum(nnz[colored_check_order(H, k)])])
        e = SC.layer_edges(H, k, check_order=-2)
        assert e.sum() == H.nnz
        assert e.tolist() == [ends[le] - ends[ls] for ls, le in layer_ranges(m, k)]


def test_passes_split_each_layer_over_what_the_logic_holds() -> None:
    edges = [10, 0, 25, 7]
    assert SC.n_passes(edges, None) == 4  # the layers: the schedule's depth
    assert SC.n_passes(edges, 1e9) == 4
    assert SC.n_passes(edges, 10) == 1 + 1 + 3 + 1  # an empty layer is a step
    assert SC.n_passes(edges, 1) == 10 + 1 + 25 + 7
    with pytest.raises(ValueError, match="positive"):
        SC.n_passes(edges, 0)


def test_capacity_scales_ibm_s_design_by_the_device_s_luts() -> None:
    assert SC.DEVICES["vu19p"].capacity == SC.IBM_EDGES
    ref = SC.DEVICES[SC.REFERENCE]
    assert ref.luts == max(d.luts for d in SC.DEVICES.values())
    assert ref.capacity == pytest.approx(SC.IBM_EDGES * 8_460_288 / 4_085_760)
    assert 63_000 < ref.capacity < 64_000


def test_a_stage_s_cap_is_what_a_shot_it_refuses_has_run() -> None:
    stages = [
        s
        for name in (
            "tuned",
            "loss_budget_stack_24_layers_2026_11",
            "loss_reliable_first_2026_11",
        )  # the last has CPU stages
        for s in config.named(name).decoder.stages
    ]
    assert {"gpu_bp", "gpu_relay", "gpu_relay_agree"} < {s.kind for s in stages}
    for st in stages:
        if st.kind in ("gpu_bp", "gpu_bp_split"):
            assert SC.cap_iters(st) == st.knobs.iters
        elif st.kind in SC.RELAY_KINDS:
            kn = st.knobs
            assert SC.cap_iters(st) == kn.gamma0_iters + kn.num_sets * kn.leg_max_iter
        else:
            with pytest.raises(ValueError, match="no schedule"):
                SC.cap_iters(st)


def test_the_staircase_passes_stages_between_the_two_limits(
    dem_ctx: DecodeContext,
) -> None:
    # whole-window stages only
    H = canonical_csr(dem_ctx.H_csr)
    cfg = local_configs.named("loss_staircase_passes_2026_11")
    costs = SC.cascade_costs(H, cfg, max_rounds=0)
    gpu = [s for s in cfg.decoder.stages if s.kind in ("gpu_bp", "gpu_relay")]
    assert [c.name for c in costs] == [s.name for s in gpu] and costs
    m = H.shape[0]
    for c, st in zip(costs, gpu, strict=True):
        assert c.layers == min(st.knobs.k, m) and c.edges == H.nnz
        assert c.engines == getattr(st.knobs, "consensus", 1)
        assert all(sum(o) == H.nnz and len(o) == c.layers for o in c.orders)
        # unlimited logic: the layers
        assert c.passes_per_iter() == c.layers
        assert c.passes_per_iter(1e12) == c.layers
        # a growing device never adds a pass
        caps = [8.0, 64.0, 512.0, 4096.0, 1e12]
        p = [c.passes_per_iter(x) for x in caps]
        assert all(a >= b for a, b in zip(p[:-1], p[1:], strict=True))
        # small logic: the edges over the capacity, within a pass per layer
        assert H.nnz / 8.0 <= p[0] <= H.nnz / 8.0 + c.layers
        # prices: passes, seconds on a device, operations; no accept stays out
        iters = np.array([-1, 0, 10, c.cap_iters])
        ref = SC.DEVICES[SC.REFERENCE]
        per = c.passes_per_iter(ref.capacity)
        np.testing.assert_allclose(
            c.passes(iters, ref.capacity), [-1, 0, 10 * per, c.cap_iters * per]
        )
        np.testing.assert_allclose(
            c.seconds(iters), [-1, 0, 10 * per * SC.STEP_S, c.cap_iters * per * 24e-9]
        )
        np.testing.assert_allclose(
            c.seconds(iters, step_s=SC.DEEP_STEP_S)[2:],
            [10 * per * 36e-9, c.cap_iters * per * 36e-9],
        )
        assert c.flops(iters)[0] == -1 and c.flops(iters)[2] > 0
        # a smaller device is never faster
        assert float(c.seconds(c.cap_iters, "u55c")) >= float(c.seconds(c.cap_iters))


def test_a_reshuffling_relay_is_priced_over_drawn_orders(
    dem_ctx: DecodeContext,
) -> None:
    from dataclasses import replace

    relay = next(
        s
        for s in config.named("loss_budget_stack_24_layers_2026_11").decoder.stages
        if s.kind == "gpu_relay"
    )
    kn = replace(relay.knobs, reshuffle=5, check_order=0, pass_check_perm=False)
    c = SC.stage_cost(dem_ctx.H_csr, replace(relay, knobs=kn), max_rounds=0)
    assert len(c.orders) == SC.RESHUFFLE_DRAWS and len(set(c.orders)) > 1
    assert c.passes_per_iter() == c.layers
    # beside a check_order the seed reshuffles that one cut's layers: the
    # layers are the cut's in every iteration, so the cut is what is priced
    kept = replace(kn, check_order=-2)
    fixed = replace(kn, reshuffle=0, check_order=-2)
    c_kept = SC.stage_cost(dem_ctx.H_csr, replace(relay, knobs=kept), max_rounds=0)
    c_fixed = SC.stage_cost(dem_ctx.H_csr, replace(relay, knobs=fixed), max_rounds=0)
    assert c_kept.orders == c_fixed.orders and len(c_kept.orders) == 1


def test_a_relay_on_a_colored_cut_is_read_at_six_cycles_a_layer(
    dem_graph: FactorGraph,
) -> None:
    cfg = config.named("loss_budget_stack_24_layers_2026_11")
    costs = SC.graph_costs(dem_graph, cfg)
    cap = SC.DEVICES[SC.REFERENCE].capacity
    # its relays run colored cuts, its one-basis stages time slices
    assert [c.colored for c in costs] == [
        st.kind != "gpu_bp_split" for st in cfg.decoder.stages
    ]
    reads = SC.read_seconds(costs)
    placed = SC.read_seconds(costs, colored_step_s=SC.DEEP_STEP_S)
    for c, t, t0 in zip(costs, reads, placed, strict=True):
        step = 72e-9 if c.colored else 24e-9
        held = c.sweeps(c.cap_iters) * SC.sweep_seconds(c.max_rounds)
        assert t == pytest.approx(c.cap_iters * c.passes_per_iter(cap) * step + held)
        # the placement: 36 ns for the same passes
        assert (t0 < t) == c.colored
    # no stage of the budget stack before it is on a colored cut
    old = SC.graph_costs(dem_graph, config.named("loss_budget_stack_2026_11"))
    assert not any(c.colored for c in old)


def test_a_ladder_sweep_is_a_clock_cycle_a_hop_of_the_longest_wire() -> None:
    assert SC.CLOCK_S == 12e-9 and SC.STEP_S == 24e-9 and SC.DEEP_STEP_S == 36e-9
    assert SC.COLORED_STEP_S == 72e-9
    # 8 rounds: 9 hops, 108 ns, 4.5 passes' worth at 24 ns a pass
    assert SC.sweep_seconds(8) == pytest.approx(108e-9)
    assert SC.sweep_seconds(1) == pytest.approx(24e-9)
    assert SC.sweep_seconds(0) == 0.0  # no wire, no sweep
    with pytest.raises(ValueError, match="not negative"):
        SC.sweep_seconds(-1)
    # an iteration from what it is made of, broadcast over kinds and stages
    t = SC.iteration_seconds([[20.0, 56.0]], [[8], [0]], [1, 2])
    np.testing.assert_allclose(
        t, [[20 * 24e-9 + 108e-9, 56 * 24e-9 + 54e-9], [20 * 24e-9, 56 * 24e-9]]
    )
    # the pass at 36 ns leaves the sweep at 12 ns a hop
    np.testing.assert_allclose(
        SC.iteration_seconds(20.0, 8, 1, step_s=SC.DEEP_STEP_S), 20 * 36e-9 + 108e-9
    )
    np.testing.assert_allclose(SC.iteration_seconds(20.0, 8, 1, sweep=False), 480e-9)
    np.testing.assert_allclose(SC.iteration_seconds(20.0, 8, 0), 480e-9)
    for bad in ((20.0, -1, 1), (20.0, 8, -1)):
        with pytest.raises(ValueError, match="count from 0"):
            SC.iteration_seconds(*bad)
    with pytest.raises(ValueError, match="count from 0"):
        SC.iteration_seconds(20.0, 8, 1, step_s=0.0)


def test_a_sweep_adds_its_time_to_the_iterations_that_run_one(
    dem_ctx: DecodeContext,
) -> None:
    from dataclasses import replace

    # a cascade every stage of which sweeps each iteration (the budget
    # stack's front decodes each check type alone, two of its stages with one
    # sweep)
    cfg = local_configs.named("loss_staircase_passes_2026_11")
    assert cfg.decoder.blend_alpha > 0
    ref = SC.DEVICES[SC.REFERENCE]
    for c, st in zip(
        SC.cascade_costs(dem_ctx.H_csr, cfg, max_rounds=8),
        cfg.decoder.stages,
        strict=True,
    ):
        assert c.sweep_every == st.knobs.ladder_every == 1 and c.max_rounds == 8
        base = c.passes_per_iter(ref.capacity) * SC.STEP_S
        # the setting a time is priced at unless another is named
        assert c.iter_seconds() == pytest.approx(base + 108e-9)
        assert c.iter_seconds(sweep=False) == pytest.approx(base)
        assert c.iter_seconds(step_s=SC.DEEP_STEP_S) == pytest.approx(
            1.5 * base + 108e-9
        )
        np.testing.assert_allclose(c.seconds([-1, 10]), [-1, 10 * (base + 108e-9)])
        np.testing.assert_allclose(c.seconds([-1, 10], sweep=False), [-1, 10 * base])
        # a sweep every second iteration is half its time an iteration, on
        # the mean (a relay's leg of an odd length holds one more: each leg
        # begins with a sweep); a count of iterations holds the first one's
        kn = replace(st.knobs, ladder_every=2)
        half = SC.stage_cost(dem_ctx.H_csr, replace(st, knobs=kn), max_rounds=8)
        share = -(-c.leg // 2) / c.leg if c.leg else 0.5
        assert half.iter_seconds() == pytest.approx(base + share * 108e-9)
        assert half.sweeps([-1, 0, 1, 2, 3, 4]).tolist() == [0, 0, 1, 1, 2, 2]
        np.testing.assert_allclose(half.seconds(3), 3 * base + 2 * 108e-9)
        # one whose sweeps are further apart than its cap still runs the
        # first of each run: one for a BP stage, one a leg more for a relay
        kn = replace(st.knobs, ladder_every=10 * c.cap_iters)
        once = SC.stage_cost(dem_ctx.H_csr, replace(st, knobs=kn), max_rounds=8)
        runs = 1 + (c.cap_iters - c.first_run) // c.leg if c.leg else 1
        assert once.sweeps(c.cap_iters) == runs
        np.testing.assert_allclose(
            once.seconds(c.cap_iters), c.cap_iters * base + runs * 108e-9
        )
        assert float(once.seconds(c.cap_iters, sweep=False)) == pytest.approx(
            c.cap_iters * base
        )
        # a graph without wires has no sweep to time
        none = SC.stage_cost(dem_ctx.H_csr, st, max_rounds=0)
        assert none.sweep_every == 0 and none.iter_seconds() == pytest.approx(base)
        assert none.sweeps(c.cap_iters) == 0
        with pytest.raises(ValueError, match="a pass takes time"):
            c.seconds(10, step_s=0.0)
        with pytest.raises(ValueError, match="not negative"):
            SC.stage_cost(dem_ctx.H_csr, st, max_rounds=-1)
    # nor has a decoder that runs no ladder, whatever the graph's wires
    lossless = local_configs.named("lossfree_items_2026_10_q3")
    assert lossless.decoder.blend_alpha == 0
    costs = SC.cascade_costs(dem_ctx.H_csr, lossless, max_rounds=8)
    assert costs and all(c.sweep_every == 0 and c.max_rounds == 0 for c in costs)


def test_accepts_are_usable_once_the_stages_before_have_run_out() -> None:
    assert SC.usable_from([1.0, 3.0, 2.0, 8.0]).tolist() == [1.0, 3.0, 3.0, 8.0]


def test_every_gpu_kind_has_a_schedule_in_the_latency_model() -> None:
    """
    `cap_iters` gives a schedule for every GPU kind of the registry: a GPU kind
    the model does not cost would drop out of a cascade's reads silently
    (`cascade_costs` skips the kinds it does not name).
    """
    from types import SimpleNamespace

    from alg_decoder.stages.registry import KINDS

    gpu = {name for name, kind in KINDS.items() if kind.device == "gpu"}
    assert gpu, "the registry lists no GPU kind"
    knobs = SimpleNamespace(iters=1, gamma0_iters=1, num_sets=1, leg_max_iter=1)
    for name in sorted(gpu):
        stage = SimpleNamespace(name=name, kind=name, knobs=knobs)
        assert SC.cap_iters(stage) >= 1, name  # type: ignore[arg-type]


def test_a_cascade_s_costs_are_read_from_its_factor_graph(
    dem_graph: FactorGraph,
) -> None:
    from dataclasses import replace

    from alg_decoder.gpu.split import pair_graph

    cfg = config.named("loss_budget_stack_2026_11")
    stages = cfg.decoder.stages
    costs = SC.graph_costs(dem_graph, cfg)
    assert [c.name for c in costs] == [s.name for s in stages]
    # a stage on one check type at a time is priced on the two side by side
    pair, rounds = pair_graph(dem_graph)
    whole = canonical_csr(dem_graph.H_csr).nnz
    assert {c.kind for c in costs} == {"gpu_bp", "gpu_bp_split", "gpu_relay"}
    for c in costs:
        one_type = c.kind == "gpu_bp_split"
        assert c.edges == (pair.nnz if one_type else whole)
        assert c.max_rounds == (rounds if one_type else dem_graph.max_rounds)
    assert pair.nnz < whole
    # without check types such a stage has no graph, and the others still do
    bare = replace(dem_graph, det_check_type=None)
    with pytest.raises(ValueError, match="no detector check types"):
        SC.graph_costs(bare, cfg)
    stair = local_configs.named("loss_staircase_passes_2026_11")
    assert len(SC.graph_costs(bare, stair)) == len(stair.decoder.stages)


def test_a_relay_counts_its_sweeps_from_the_first_iteration_of_each_run(
    dem_ctx: DecodeContext,
) -> None:
    from dataclasses import replace

    # Arrange: the nine-pass relay's last stage (`loss_relay_vote_8ms_2026_11`), a
    # plain start of 80 iterations and legs of 20, its sweeps every few
    # iterations
    cfg = config.named("loss_relay_vote_8ms_2026_11")
    st = cfg.decoder.stages[-1]
    assert st.kind in SC.RELAY_KINDS
    assert (st.knobs.gamma0_iters, st.knobs.leg_max_iter) == (80, 20)

    def kernel_sweeps(iters: int, every: int) -> int:
        # the relay kernels' rule (gpu/relay_graph.py `_capture_bp_iters`):
        # `it % ladder_every == 0`, `it` from 0 in the plain start and in
        # every leg
        if iters <= 80:
            return -(-iters // every)
        runs = [80] + [20] * ((iters - 80) // 20) + [(iters - 80) % 20]
        return sum(-(-n // every) for n in runs)

    for every in (1, 2, 3, 4, 7, 1000):
        # Act
        kn = replace(st.knobs, ladder_every=every)
        c = SC.stage_cost(dem_ctx.H_csr, replace(st, knobs=kn), max_rounds=27)

        # Assert: the kernels' count at every iteration count, and the plain
        # count over the whole stage only where the interval divides the runs
        assert (c.first_run, c.leg) == (80, 20)
        its = np.arange(0, c.cap_iters + 1)
        want = [kernel_sweeps(int(n), every) for n in its]
        assert c.sweeps(its).tolist() == want
        whole = int(np.ceil(c.cap_iters / every))
        assert (c.sweeps(c.cap_iters) == whole) == (every in (1, 2, 4))

    # a leg of 20 at every 3rd holds 7 sweeps, so 540 iterations hold 188 and
    # not 180, and the mean iteration of a leg is priced with 7 / 20 of one
    kn = replace(st.knobs, ladder_every=3)
    third = SC.stage_cost(dem_ctx.H_csr, replace(st, knobs=kn), max_rounds=27)
    assert third.sweeps([80, 100, 540]).tolist() == [27, 34, 188]
    layers = third.iter_seconds(sweep=False)
    assert third.iter_seconds() == pytest.approx(layers + 28 * 12e-9 * 7 / 20)
    np.testing.assert_allclose(
        third.seconds(540), 540 * layers + 188 * SC.sweep_seconds(27)
    )
    # a read of the plain start alone runs no leg: its mean iteration is the
    # plain start's, 14 sweeps in the 40 iterations of the read at 40
    first = cfg.decoder.stages[1]
    assert (first.knobs.gamma0_iters, first.knobs.num_sets) == (40, 0)
    kn = replace(first.knobs, ladder_every=3)
    plain = SC.stage_cost(dem_ctx.H_csr, replace(first, knobs=kn), max_rounds=27)
    assert plain.sweeps(40) == 14
    assert plain.iter_seconds() == pytest.approx(
        plain.iter_seconds(sweep=False) + 28 * 12e-9 * 14 / 40
    )
    assert 40 * plain.iter_seconds() == pytest.approx(float(plain.seconds(40)))


def test_a_read_is_the_cap_at_the_pass_of_the_stage_s_kind(
    dem_graph: FactorGraph,
) -> None:
    cfg = config.named("loss_budget_stack_2026_11")
    costs = SC.graph_costs(dem_graph, cfg)
    cap = SC.DEVICES[SC.REFERENCE].capacity
    reads = SC.read_seconds(costs)
    assert reads.shape == (len(costs),) and (reads > 0).all()
    for c, st, t in zip(costs, cfg.decoder.stages, reads, strict=True):
        # 36 ns a pass on the whole window, 24 ns on one check type, and the
        # sweeps the cap holds: one where the sweeps are further apart than it
        step = 24e-9 if c.kind == "gpu_bp_split" else 36e-9
        held = -(-c.cap_iters // int(st.knobs.ladder_every))
        assert c.sweeps(c.cap_iters) == held >= 1
        assert t == pytest.approx(
            c.cap_iters * c.passes_per_iter(cap) * step
            + held * SC.sweep_seconds(c.max_rounds)
        )
    assert {int(c.sweeps(c.cap_iters)) for c in costs if c.sweep_every > 1} == {1}
    # one pass time for every stage and no sweep: the caps' passes
    flat = SC.read_seconds(
        costs, whole_step_s=30e-9, one_type_step_s=30e-9, sweep=False
    )
    np.testing.assert_allclose(
        flat, [c.cap_iters * c.passes_per_iter(cap) * 30e-9 for c in costs]
    )
    # a smaller device is never faster, and an accept waits for the reads ahead
    assert (SC.read_seconds(costs, "ve2802") >= reads).all()
    usable = SC.usable_from(reads)
    assert (usable >= reads).all() and (np.diff(usable) >= 0).all()


#: a stage note of a budget stack config: its budget, and its read time
NOTE = re.compile(r"^(1/\d+|\d+) ms budget: .*\((\d+\.\d+) ms\)$")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "last_read", "unused", "first_read", "last_default"),
    [
        # its first stage's passes fit their budget and its one sweep puts the
        # read past it, by less than 1% on a BODY window; no stage of it is on
        # a colored cut, so its reads are the default's
        ("loss_budget_stack_2026_11", 3.982e-3, (), 7.884e-6, 3.982e-3),
        # placed at 24 layers of 36 ns and the sweep: 972 ns an iteration, to
        # 4040; its 9 stages lie on the 1/32, 1/16, 1/8, 1/4, 1/2, 1, 2, 4 ms
        # budgets, every read within its own. At the default its relays, on
        # colored cuts, take 72 ns a layer: 1,836 ns an iteration, the last
        # read at 7.417 ms
        ("loss_budget_stack_24_layers_2026_11", 3.927e-3, (-7, -6), None, 7.417e-3),
    ],
)
def test_every_stage_of_the_budget_stack_is_read_within_its_budget(
    name: str,
    last_read: float,
    unused: tuple[int, ...],
    first_read: float | None,
    last_default: float,
) -> None:
    # Arrange: the template windows of gross [[144,12,12]], one-bit
    # teleportation every 4 rounds, 3 + 3 units, where the budgets were placed
    from problems import template_plan, window_context
    from qec_atom.data.window_data import WindowKind

    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.window import ALL_KINDS

    cfg = config.named(name)
    budgets, stated = [], []
    for st in cfg.decoder.stages:
        m = NOTE.match(st.note)
        assert m, st.note
        num, _, den = m.group(1).partition("/")
        budgets.append(int(num) / int(den or 1) * 1e-3)
        stated.append(float(m.group(2)) * 1e-3)
    plan = template_plan(
        window_context("gross_144_12_12", rounds=52), commit_units=3, buffer_units=3
    )
    kinds = [int(s.kind) for s in plan.window_specs()]

    # Act: every stage's read on each window kind
    costs = [
        SC.graph_costs(factor_graph(c, cfg.decoder.loss_model), cfg)
        for c in plan.kind_ctxs
    ]
    # the budgets were placed with every whole-window stage at one pass time
    reads = np.array([SC.read_seconds(c, colored_step_s=SC.DEEP_STEP_S) for c in costs])
    default = np.array([SC.read_seconds(c) for c in costs])

    # Assert: no read is past its budget on any kind, but (where `first_read`
    # says so) the first stage's: its passes fit, and the one ladder sweep it
    # runs puts it past by less than 1% on a BODY window. The notes state the
    # BODY window's reads; the budgets are the powers of two from 1/128 ms to
    # 4 ms (but `unused`) and never fall
    # a template plan holds one window of each kind, in the stream's order
    assert kinds == list(range(len(ALL_KINDS)))
    limits = np.array(budgets)[None, :]
    body = reads[ALL_KINDS.index(WindowKind.BODY)]
    if first_read is None:
        assert (reads <= limits).all()
    else:
        assert (reads[:, 1:] <= limits[:, 1:]).all()
        assert body[0] == pytest.approx(first_read, abs=1e-12)
        assert budgets[0] < body[0] < 1.01 * budgets[0]
        no_sweep = [SC.read_seconds(c[:1], sweep=False)[0] for c in costs]
        assert max(no_sweep) <= budgets[0]
    np.testing.assert_allclose(body, stated, atol=6e-7)
    powers = [k for k in range(-7, 3) if k not in unused]
    assert sorted(set(budgets)) == [2.0**k * 1e-3 for k in powers]
    assert (np.diff(budgets) >= 0).all()
    assert SC.usable_from(body)[-1] == pytest.approx(last_read, abs=1e-6)
    # at the model's default a relay on a colored cut is priced at 72 ns a
    # layer: every such read moves by the same factor, no other read moves,
    # and the cascade still ends inside 8 ms on every window kind
    colored = np.array([c.colored for c in costs[0]])
    assert colored.any() == (last_default > last_read)
    assert np.array_equal(default[:, ~colored], reads[:, ~colored])
    assert (default[:, colored] > reads[:, colored]).all()
    body_default = default[ALL_KINDS.index(WindowKind.BODY)]
    assert SC.usable_from(body_default)[-1] == pytest.approx(last_default, abs=1e-6)
    assert default.max() <= 8e-3
