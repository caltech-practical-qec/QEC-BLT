"""
GPU T2 over a call of several relay batches (`batch_size`-wide chunks).

Every chunk relays with the same gamma schedule, keyed by the prior entry and
the leg only, so the draw is made once per key and reused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph


def _ctx() -> FactorGraph:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _t2(ctx: FactorGraph, **kw: Any) -> GpuRelayBP:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=4, leg_max_iter=12, gamma0_iters=6
    )
    dc, dv = compute_degree_padding(ctx.H_csr)
    return GpuRelayBP(
        ctx.H_csr, ctx.channel_llr_base, obs_matrix=ctx.L_csr, dc_pad=dc,
        dv_pad=dv, phase=phase, K=8, verbose=False, ladder_ctx=ctx,
        blend_alpha=1.0, **kw,
    )  # fmt: skip


def _shots(
    ctx: FactorGraph, R: int, seed: int, scale: float = 1.0
) -> tuple[npt.NDArray[Any], ...]:
    """
    `R` shots with 3 lost ladder measurements each, their errors drawn at
    `scale` times twice each mechanism's prior probability (a hard draw at 1).
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((R, ctx.num_measurements), dtype=bool)
    lad = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(R):
        meas_lost[b, rng.choice(lad, size=3, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=0.0)
    p = np.clip(2.0 / (1.0 + np.exp(np.asarray(cllr, np.float64))), 0.0, 0.5)
    err = (rng.random(p.shape) < scale * p).astype(np.uint8)
    det_values = ((ctx.H_csr @ err.T).T % 2).astype(np.uint8)
    return det_values, cllr, wa


def test_every_chunk_reads_one_gamma_draw(cupy: Any) -> None:
    ctx = _ctx()
    t2 = _t2(ctx, batch_size=16)
    det_values, cllr, wa = _shots(ctx, 40, seed=5)
    t2.run(det_values, cllr, wire_active=wa)  # three chunks
    (sched,) = t2._gamma_cache.values()
    assert sched is t2._sample_gamma_sched(0, t2.phase.n_runs)
    fresh = _t2(ctx, batch_size=16)._sample_gamma_sched(0, t2.phase.n_runs)
    assert np.array_equal(sched[1:].get(), fresh[1:].get())
    other = _t2(ctx, batch_size=16, base_seed=99)._sample_gamma_sched(
        0, t2.phase.n_runs
    )
    assert not np.array_equal(sched[1:].get(), other[1:].get())


def test_a_partial_last_chunk_decodes_as_one_batch(cupy: Any) -> None:
    """
    40 shots at batch 16 (chunks of 16, 16 and 8, rebatching inside each)
    return every per-shot output bit for bit as one 64-wide batch does.
    """
    ctx = _ctx()
    det_values, cllr, wa = _shots(ctx, 40, seed=7)
    kw: dict[str, Any] = dict(wire_active=wa)
    chunked = _t2(ctx, batch_size=16).run(det_values, cllr, **kw)
    whole = _t2(ctx, batch_size=64).run(det_values, cllr, **kw)
    keys = [k for k, v in whole.items() if isinstance(v, np.ndarray)]
    assert {"converged", "correction", "posterior_llr", "n_conv"} <= set(keys)
    for k in keys:
        np.testing.assert_array_equal(chunked[k], whole[k], err_msg=k)
    assert 0 < int(whole["converged"].sum()) < 40  # the relay had work left


@pytest.mark.parametrize(
    "priors", [[(0.7, 0.0)], [(1.0, 0.2)], [(1.0, 0.0), (0.7, 0.2)], []]
)
def test_relay_refuses_every_prior_entry_but_the_identity(
    priors: list[tuple[float, float]],
) -> None:
    """
    The constructor refuses `phase.priors` other than `[(1.0, 0.0)]`, before
    any device work: the noise seeds of a second entry are not keyed per shot.
    """
    pytest.importorskip("cupy")  # the constructor asks for cupy first; no card needed
    import scipy.sparse as sp

    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    H = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    with pytest.raises(ValueError, match="identity"):
        GpuRelayBP(
            H, np.ones(3), obs_matrix=H, dc_pad=2, dv_pad=2,
            phase=RelayPhase("t", priors), allow_no_ladder=True, blend_alpha=0.0,
        )  # fmt: skip


def test_a_mask_of_the_wrong_shape_is_refused(cupy: Any) -> None:
    ctx = _ctx()
    t2 = _t2(ctx, batch_size=16)
    det_values, cllr, wa = _shots(ctx, 4, seed=1)
    with pytest.raises(ValueError, match="wire_active shape"):
        t2.run(det_values, cllr, wire_active=wa[:, :3])
    with pytest.raises(ValueError, match="wire_active shape"):
        t2.run(det_values, cllr, wire_active=wa[:-1])


def _relay(
    ctx: FactorGraph, num_sets: int, quorum: int, *, record_legs: bool = False
) -> GpuRelayBP:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=num_sets, leg_max_iter=6, gamma0_iters=6,
        gamma_center=0.25, gamma_width=0.8, quorum=quorum,
    )  # fmt: skip
    dc, dv = compute_degree_padding(ctx.H_csr)
    return GpuRelayBP(
        ctx.H_csr, ctx.channel_llr_base, obs_matrix=ctx.L_csr, dc_pad=dc,
        dv_pad=dv, phase=phase, K=8, verbose=False, ladder_ctx=ctx,
        blend_alpha=1.0, batch_size=16, latch_every=1, record_legs=record_legs,
    )  # fmt: skip


@pytest.mark.parametrize("quorum", [1, 3])
def test_accept_leg_is_where_a_shorter_relay_stops(cupy: Any, quorum: int) -> None:
    """
    `accept_leg` reads every shorter relay off one long one.

    A relay of `j` legs accepts exactly the shots with `accept_leg <= j`, with
    the same observables; a shot not accepted reads -1.
    """
    ctx = _ctx()
    # a milder draw than `_shots`' default, so that many shots are accepted
    det_values, cllr, wa = _shots(ctx, 64, seed=11, scale=0.25)
    longest = 8
    full = _relay(ctx, longest, quorum).run(det_values, cllr, wire_active=wa)
    leg = full["accept_leg"]
    assert leg.dtype == np.int32 and leg.shape == (64,)
    np.testing.assert_array_equal(leg >= 0, full["converged"])
    # the shots stop at several legs, so the prefixes below differ
    assert len(set(leg[leg >= 0].tolist())) >= 3, np.bincount(leg[leg >= 0])
    for j in range(longest):
        short = _relay(ctx, j, quorum).run(det_values, cllr, wire_active=wa)
        took = (leg >= 0) & (leg <= j)
        np.testing.assert_array_equal(short["converged"], took, err_msg=f"j={j}")
        np.testing.assert_array_equal(short["accept_leg"][took], leg[took])
        np.testing.assert_array_equal(short["obs"][took], full["obs"][took])


def test_the_converged_legs_read_off_every_shorter_vanilla_relay(cupy: Any) -> None:
    """
    The converged-leg records of one long relay give every shorter relay's output.

    A relay of `j` legs records exactly the long relay's legs of at most `j`,
    and its kept correction is the one `vanilla_pick` picks among them.
    """
    from deploy.build import vanilla_pick

    ctx = _ctx()
    det_values, cllr, wa = _shots(ctx, 64, seed=11, scale=0.25)
    longest, quorum = 8, 3
    full = _relay(ctx, longest, quorum, record_legs=True).run(
        det_values, cllr, wire_active=wa
    )
    legs, weights, obs = full["conv_legs"], full["conv_weights"], full["conv_obs"]
    assert legs.shape == weights.shape == (64, quorum)
    assert obs.shape == (64, quorum, full["obs"].shape[1])
    n_rec = (legs >= 0).sum(axis=1)
    np.testing.assert_array_equal(n_rec, np.minimum(full["n_conv"], quorum))
    # shots below the quorum, which the vanilla relay still outputs
    assert np.any((n_rec >= 1) & (n_rec < quorum)), np.bincount(n_rec)
    for j in range(longest):
        short = _relay(ctx, j, quorum, record_legs=True).run(
            det_values, cllr, wire_active=wa
        )
        upto = (legs >= 0) & (legs <= j)
        np.testing.assert_array_equal(
            short["conv_legs"], np.where(upto, legs, -1), err_msg=f"j={j}"
        )
        pick = vanilla_pick(legs, weights, j)
        has = pick >= 0
        np.testing.assert_array_equal(short["n_conv"] >= 1, has, err_msg=f"j={j}")
        picked = obs[np.arange(64), np.maximum(pick, 0)]
        np.testing.assert_array_equal(short["obs"][has], picked[has], err_msg=f"j={j}")


def test_the_relay_records_its_legs_only_when_asked(cupy: Any) -> None:
    """
    Off by default, `record_legs` adds the converged-leg records and changes
    nothing else the relay returns.
    """
    ctx = _ctx()
    det_values, cllr, wa = _shots(ctx, 32, seed=11, scale=0.25)
    plain = _relay(ctx, 4, 3).run(det_values, cllr, wire_active=wa)
    rec = _relay(ctx, 4, 3, record_legs=True).run(det_values, cllr, wire_active=wa)
    extra = {"conv_legs", "conv_weights", "conv_obs"}
    assert not extra & set(plain) and set(rec) == set(plain) | extra
    for key, value in plain.items():
        if value is not None:
            np.testing.assert_array_equal(rec[key], value, err_msg=key)
