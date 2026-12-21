"""
GPU knobs: T2 check orders and reshuffle, the consensus wrapper and its build,
T1's cost veto and Pauli jitter.

The wrappers are tested on stub tiers (no GPU); the T2 schedules on the r04
DEM (cupy).
"""

from __future__ import annotations

import functools
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

from alg_decoder.gpu.stage import Consensus, CostVeto, PauliJitter
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.stages.gpu import RelayKnobs


class _Stub:
    """
    A tier returning scripted converged flags and corrections, recording
    what it was handed.
    """

    cost_lane_iters = cost_real_lane_iters = 0

    def __init__(self, converged: npt.ArrayLike, correction: npt.ArrayLike) -> None:
        self.converged = np.asarray(converged, dtype=bool)
        self.correction = np.asarray(correction, dtype=np.uint8)
        self.seen: list[
            tuple[npt.NDArray[Any], npt.NDArray[np.float32] | None, dict[str, Any]]
        ] = []

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.NDArray[np.float32] | None = None,
        **kw: Any,
    ) -> dict[str, npt.NDArray[Any]]:
        self.seen.append((np.asarray(det_values), channel_llr, kw))
        # the shot id rides in bit-col 0
        idx = np.asarray(det_values)[:, 0].astype(int)
        return {
            "converged": self.converged[idx].copy(),
            "correction": self.correction[idx].copy(),
        }


def _ids(n: int) -> npt.NDArray[np.int64]:
    det_values = np.zeros((n, 3), dtype=np.int64)
    det_values[:, 0] = np.arange(n)
    return det_values


# Consensus.


def test_consensus_accepts_only_agreeing_passes() -> None:
    L = sp.csr_matrix(np.array([[1, 0, 0, 0]], dtype=np.uint8))
    c0 = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]])
    c1 = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    p0 = _Stub([1, 1, 0, 1], c0)
    p1 = _Stub([1, 1, 1, 0], c1)
    # `[n_wire, n_shots]` masks ride along
    wa = np.arange(4)[None, :].repeat(2, axis=0)
    out = Consensus([p0, p1], L).run(_ids(4), np.zeros((4, 4)), wire_active=wa)
    # shot 0 agrees (obs 1 = 1); shot 1 disagrees; shot 2 never passed pass 0;
    # shot 3 fails pass 1
    assert out["converged"].tolist() == [True, False, False, False]
    # pass 1 saw only pass 0's accepts, with their masks
    syn1, _llr, kw1 = p1.seen[0]
    assert syn1[:, 0].tolist() == [0, 1, 3]
    assert kw1["wire_active"].tolist() == [[0, 1, 3], [0, 1, 3]]
    # the reported correction is pass 0's
    assert np.array_equal(out["correction"][0], c0[0])


def test_consensus_counts_every_pass_work() -> None:
    a, b = _Stub([1], [[0]]), _Stub([1], [[0]])
    a.cost_lane_iters, b.cost_lane_iters = 5, 7
    assert Consensus([a, b], None).cost_lane_iters == 12


def _built_passes(
    monkeypatch: pytest.MonkeyPatch, knobs: dict[str, Any]
) -> tuple[RelayKnobs, list[RelayKnobs]]:
    """
    The stage's knobs (a full `RelayKnobs` of `knobs` over the
    `legacy_specs` defaults) and the knobs `build_consensus` hands each
    pass's tier, on stub tiers.
    """
    from types import SimpleNamespace

    from legacy_specs import stage_of

    from alg_decoder.stages import gpu

    stage, execution = stage_of({"kind": "gpu_relay", "name": "t2c", "knobs": knobs})
    seen: list[tuple[RelayKnobs, object, float, object]] = []

    def fake_build_tier(
        ctx: object,
        kn: RelayKnobs,
        ex: object,
        *,
        blend_alpha: float,
        soft: object = None,
    ) -> _Stub:
        seen.append((kn, ex, blend_alpha, soft))
        return _Stub([1], [[0]])

    monkeypatch.setattr(gpu, "build_tier", fake_build_tier)
    soft = object()
    ctx = SimpleNamespace(L_csr=sp.csr_matrix(np.ones((1, 1), dtype=np.uint8)))
    cons = gpu.build_consensus(
        ctx,
        stage.knobs,
        execution,
        blend_alpha=1.0,
        # a sentinel: build_consensus must hand it on untouched
        soft=soft,  # type: ignore[arg-type]
    )
    assert isinstance(cons, Consensus)
    assert len(cons.passes) == knobs["consensus"]
    assert all(
        isinstance(kn, gpu.RelayKnobs) and ex is execution and a == 1.0 and t is soft
        for kn, ex, a, t in seen
    )
    return stage.knobs, [kn for kn, _, _, _ in seen]


def test_each_consensus_pass_draws_its_own_gammas_and_gamma_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from legacy_specs import KINDS

    base: dict[str, Any] = {
        "consensus": 3,
        "gamma_center": 0.65,
        "pass_gamma_center": 0.45,
    }
    own, (p0, p1, p2) = _built_passes(monkeypatch, {**base, "seed": 7})
    assert p0 == own  # pass 0 is the stage's own T2
    assert (p1.seed, p2.seed) == (1007, 2007)
    assert p1.gamma_center == p2.gamma_center == 0.45
    assert (p1.check_order, p1.reshuffle) == (own.check_order, own.reshuffle) == (0, 0)
    _, (_, q1, _) = _built_passes(monkeypatch, base)  # the default seed
    assert q1.seed == cast("dict[str, Any]", KINDS["gpu_relay"])["knobs"]["seed"] + 1000


def test_a_later_consensus_pass_gets_its_own_check_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, (p0, p1, p2) = _built_passes(
        monkeypatch, {"consensus": 3, "pass_check_perm": True}
    )
    assert p0.check_order == 0
    assert (p1.check_order, p2.check_order) == (1001, 1002)
    _, (r0, r1, r2) = _built_passes(monkeypatch, {"consensus": 3, "reshuffle": 5})
    assert r0.reshuffle == 5 and (r1.reshuffle, r2.reshuffle) == (6, 7)
    assert r1.check_order == 0


def test_a_pass_that_reshuffles_a_cut_s_layers_gets_its_own_seed_and_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # beside a colored check_order, reshuffle keeps that cut: every pass its
    # own seed, and with pass_check_perm its own cut (the next coloring)
    knobs = {"consensus": 3, "reshuffle": 5, "check_order": -2}
    _, (c0, c1, c2) = _built_passes(monkeypatch, knobs)
    assert (c0.reshuffle, c1.reshuffle, c2.reshuffle) == (5, 6, 7)
    assert c0.check_order == c1.check_order == c2.check_order == -2
    _, (d0, d1, d2) = _built_passes(monkeypatch, {**knobs, "pass_check_perm": True})
    assert (d0.reshuffle, d1.reshuffle, d2.reshuffle) == (5, 6, 7)
    assert (d0.check_order, d1.check_order, d2.check_order) == (-2, -3, -4)


def test_reshuffle_beside_a_check_order_reshuffles_that_cut_s_layers(
    cupy: ModuleType,
) -> None:
    from legacy_specs import tier_of

    ctx = _ctx()
    small = {"gamma0_iters": 8, "leg_max_iter": 6, "reshuffle": 5}
    cut = tier_of(ctx, "gpu_relay", {**small, "check_order": -2}, blend_alpha=0.0)
    redrawn = tier_of(ctx, "gpu_relay", small, blend_alpha=0.0)
    assert (cut.reshuffle, cut.layer_shuffle, cut.check_order) == (0, 5, -2)
    assert (redrawn.reshuffle, redrawn.layer_shuffle) == (5, 0)
    from alg_decoder.gpu.kernels.common import layer_ranges, schedule_order

    m = int(ctx.H_csr.shape[0])
    fixed = schedule_order(ctx.H_csr, cut.K, -2)
    layers = {tuple(fixed[ls:le].tolist()) for ls, le in layer_ranges(m, cut.K)}
    from relay_orders import iteration_orders

    orders = iteration_orders(cut)
    assert len({tuple(o.tolist()) for o in orders}) > 1
    for order in orders:
        got = {tuple(order[ls:le].tolist()) for ls, le in layer_ranges(m, cut.K)}
        assert got == layers


# T1 wrappers.


def test_cost_veto_rejects_only_expensive_accepts() -> None:
    llr = np.array([[2.0, 3.0, 20.0, 9.0]] * 3, dtype=np.float32)
    # costs 5, 11, 9
    corr = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]])
    inner = _Stub([1, 1, 0], corr)
    out = CostVeto(inner, 9.0).run(_ids(3), llr)
    assert out["converged"].tolist() == [True, False, False]


def test_pauli_jitter_moves_only_live_pauli_columns() -> None:
    n_P = 50
    rng = np.random.default_rng(0)
    llr = rng.uniform(-9, 9, size=(4, n_P + 10)).astype(np.float32)
    llr[:, 3] = 20.0  # frozen Pauli
    llr[0, 7] = 16.5  # near the clip
    inner = _Stub([1] * 4, np.zeros((4, n_P + 10)))
    pj = PauliJitter(inner, n_P, 0.2, seed=20261001)
    pj.run(_ids(4), llr)
    got = inner.seen[0][1]
    assert got is not None
    assert np.array_equal(got[:, n_P:], llr[:, n_P:])  # loss block untouched
    assert np.all(got[:, 3] == 20.0)  # frozen untouched
    live = np.ones(n_P, dtype=bool)
    live[3] = False
    assert np.all(np.abs(got[:, :n_P][:, live]) < FROZEN_THR)
    want = np.clip(llr[:, :n_P] * pj.factor, -17.0, 17.0)
    assert np.allclose(got[:, :n_P][:, live], want[:, live])
    # one fixed factor: the same for every shot and every call, floored at 0.05
    assert pj.factor.min() >= 0.05
    again = PauliJitter(inner, n_P, 0.2, seed=20261001)
    assert np.array_equal(again.factor, pj.factor)


# T2 schedules (GPU).


@functools.lru_cache(maxsize=1)
def _ctx() -> FactorGraph:
    """The r04 DEM's factor graph (read-only: shared by the tests)."""
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _t2(
    *, leg_max_iter: int = 6, gamma0_iters: int = 8, **kw: Any
) -> tuple[FactorGraph, GpuRelayBP]:
    """
    The r04 factor graph and a small relay BP tier on it, with `kw` its other
    settings.
    """
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    ctx = _ctx()
    dc, dv = compute_degree_padding(ctx.H_csr)
    phase = RelayPhase(
        "test",
        [(1.0, 0.0)],
        num_sets=4,
        quorum=2,
        leg_max_iter=leg_max_iter,
        gamma0_iters=gamma0_iters,
    )
    return ctx, GpuRelayBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        dc_pad=dc,
        dv_pad=dv,
        phase=phase,
        K=8,
        batch_size=8,
        verbose=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
        **kw,
    )


def _layers_resync_their_checks(H: Any, K: int, orders: list[Any]) -> None:
    """
    Each `(order, flat, offsets)` schedule of `orders` (device arrays) is a
    permutation of the checks, and each layer's touched variables are those
    of its `K` checks.
    """
    from alg_decoder.gpu.kernels.common import layer_ranges

    H = sp.csr_matrix(H)
    for order_d, flat_d, offsets in orders:
        order, flat = order_d.get(), flat_d.get()
        assert sorted(order.tolist()) == list(range(H.shape[0]))
        for k, (ls, le) in enumerate(layer_ranges(H.shape[0], K)):
            want = np.unique(H[order[ls:le]].indices)
            assert np.array_equal(np.sort(flat[offsets[k] : offsets[k + 1]]), want)


def test_relay_default_schedule_is_the_identity(cupy: ModuleType) -> None:
    from alg_decoder.gpu.kernels.common import layer_touched_vars

    ctx, t2 = _t2()
    assert t2._orders0 is t2._ordersN and len(t2._orders0) == 1
    order_d, flat_d, offsets = t2._orders0[0]
    flat, off = layer_touched_vars(ctx.H_csr, 8)
    assert np.array_equal(order_d.get(), np.arange(ctx.H_csr.shape[0]))
    assert np.array_equal(flat_d.get(), flat) and np.array_equal(offsets, off)


@pytest.mark.parametrize("kw", [{"check_order": -1}, {"check_order": 7}])
def test_relay_fixed_order_resyncs_the_checks_each_layer_processed(
    cupy: ModuleType, kw: dict[str, Any]
) -> None:
    ctx, t2 = _t2(**kw)
    assert len(t2._orders0) == 1
    assert not np.array_equal(t2._orders0[0][0].get(), np.arange(ctx.H_csr.shape[0]))
    _layers_resync_their_checks(ctx.H_csr, 8, t2._orders0)


def test_relay_reshuffle_gives_every_iteration_its_own_order(cupy: ModuleType) -> None:
    ctx, t2 = _t2(reshuffle=3)
    assert len(t2._orders0) == 8 and len(t2._ordersN) == 6
    orders = [o[0].get().tobytes() for o in (*t2._orders0, *t2._ordersN)]
    assert len(set(orders)) == len(orders)
    _layers_resync_their_checks(ctx.H_csr, 8, [*t2._orders0, *t2._ordersN])


@pytest.mark.parametrize("kw", [{}, {"check_order": 7}, {"reshuffle": 3}])
def test_relay_accepts_satisfy_the_detector_values_in_any_order(
    cupy: ModuleType, kw: dict[str, Any]
) -> None:
    """
    A permuted or reshuffled schedule is still BP: what it accepts is a
    correction of the shot's detector values.
    """
    from alg_decoder.loss.masking import loss_masks

    # 30 iterations a leg: on the r04 DEM's detector order the identity
    # schedule converges slowly
    ctx, t2 = _t2(remove_frozen=True, leg_max_iter=30, gamma0_iters=30, **kw)
    n_shots = 8
    rng = np.random.default_rng(1)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    lad_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(lad_meas, size=2, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=0.0)
    err = np.zeros(cllr.shape, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(ctx.num_mech_pauli, size=3, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    out = t2.run(det_values, cllr, wire_active=wa)
    assert out["converged"].sum() >= n_shots // 2
    ok = out["converged"]
    assert np.array_equal((ctx.H_csr @ out["correction"][ok].T % 2).T, det_values[ok])


# Spec plumbing.


def test_the_knobs_validate_and_a_knob_nothing_reads_is_refused() -> None:
    from legacy_specs import stage_of

    def relay(**knobs: Any) -> object:
        return stage_of(
            {"kind": "gpu_relay", "name": "t2c", "knobs": {"consensus": 2, **knobs}}
        )

    relay(pass_check_perm=True, pass_gamma_center=0.45, gamma_center=0.65)
    relay(reshuffle=5, pass_gamma_center=0.45)
    stage_of(
        {"kind": "gpu_bp", "name": "t1v", "knobs": {"iters": 22, "cost_veto": 265.0}}
    )
    # a T2 that redraws its cut draws every pass's check orders from its own seed
    with pytest.raises(ValueError, match="drop pass_check_perm"):
        relay(reshuffle=5, pass_check_perm=True)
    # beside a colored check_order the seed reshuffles that cut's layers, a
    # pass its own; no other cut's, and a colored cut is not run without it
    relay(reshuffle=5, check_order=-2, pass_check_perm=True)
    with pytest.raises(ValueError, match="colored cut"):
        relay(reshuffle=5, check_order=7)
    with pytest.raises(ValueError, match="set reshuffle"):
        relay(check_order=-2)
    with pytest.raises(ValueError, match="consensus > 1"):
        relay(consensus=1, pass_check_perm=True)
    with pytest.raises(ValueError, match="must be >= 1"):
        relay(consensus=0)
