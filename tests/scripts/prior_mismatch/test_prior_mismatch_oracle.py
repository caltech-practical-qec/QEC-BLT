"""The oracle arms' per-shot priors (`scripts.prior_mismatch.oracle`)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import oracle
from scripts.prior_mismatch.model import xor_all


def _block(point, n=6, seed=2):
    rng = np.random.default_rng(seed)
    shots = [point.models(point.sites.draw(rng, 2.0)) for _ in range(n)]
    return shots, oracle.Block.of([oracle.entries(point, s) for s in shots])


def test_scale_class_reaches_the_target():
    p = np.array([0.01, 0.02, 0.004])
    for target in (0.001, 0.03, 0.2):
        scaled = oracle.scale_class(p, target)
        assert xor_all(scaled) == pytest.approx(target, rel=1e-12)
        assert scaled / p == pytest.approx(scaled[0] / p[0])
    assert oracle.scale_class(np.array([0.01]), 0.3).tolist() == [0.3]


def test_ours_is_m1_k1_and_only_true_locations_open(surface_point):
    _, point, ctx = surface_point
    shots, block = _block(point)
    n_p = ctx.num_mech_pauli
    llr = block.priors(ctx, 1, 1)
    assert llr.dtype == np.float32 and llr.shape == (len(shots), ctx.num_mech)
    assert np.array_equal(llr[:, :n_p], np.tile(ctx.pauli_llr, (len(shots), 1)))
    for i, shot in enumerate(shots):
        opened = np.flatnonzero(llr[i, n_p:] < oracle.LIVE_MAX)
        mine = sorted({m - n_p for k in shot.locs for m in point.model.loc_mechs[k]})
        assert opened.tolist() == mine
        assert np.array_equal(llr[i, n_p + opened], ctx.cond_llr[opened])
        # nothing opens a mechanism whose measurement was not lost
        assert shot.meas_lost[ctx.mech_meas[opened]].all()


def test_exact_arm_gives_each_class_its_exact_probability(surface_point):
    _, point, ctx = surface_point
    shots, block = _block(point)
    exact = block.priors(ctx, 0, 0)
    assert any(len(s.locs) for s in shots)
    for i, shot in enumerate(shots):
        shift = point.shift(shot)
        p = 1 / (1 + np.exp(exact[i, : ctx.num_mech_pauli].astype(np.float64)))
        for r, (_, p_exact) in shift.changed.items():
            assert xor_all(p[shot.classes[r]]) == pytest.approx(p_exact, rel=1e-5)
        for r in shift.vanished:
            assert (exact[i, shot.classes[r]] == oracle.BIG_LLR).all()


def test_sweep_moves_linearly_and_phantoms_scale(surface_point):
    _, point, ctx = surface_point
    _, block = _block(point)
    rows = np.repeat(np.arange(block.num_shots), np.diff(block.shift_ptr))
    a0, a1, a2 = (
        block.priors(ctx, m, 1)[rows, block.shift_cols].astype(np.float64)
        for m in (0, 1, 2)
    )
    live = a2 < oracle.LIVE_MAX
    assert live.any() and np.allclose((a2 - a0)[live], 2 * (a1 - a0)[live], atol=1e-4)
    rows = np.repeat(np.arange(block.num_shots), np.diff(block.phantom_ptr))
    p4 = 1 / (
        1 + np.exp(block.priors(ctx, 0, 4)[rows, block.phantom_cols].astype(np.float64))
    )
    assert p4 == pytest.approx(4 * ctx.pauli_p[block.phantom_cols], rel=1e-5)


def test_take_and_select_cut_a_block(surface_point):
    _, point, ctx = surface_point
    _, block = _block(point)
    whole = block.priors(ctx, 2, 0)
    assert np.array_equal(block.take(2, 5).priors(ctx, 2, 0), whole[2:5])
    assert np.array_equal(block.take(4, 99).priors(ctx, 2, 0), whole[4:])
    rows = [5, 0, 3, 3]
    assert np.array_equal(block.select(rows).priors(ctx, 2, 0), whole[rows])
    assert block.select([]).num_shots == 0
    assert np.array_equal(oracle.Block.load(block.arrays()).priors(ctx, 2, 0), whole)
