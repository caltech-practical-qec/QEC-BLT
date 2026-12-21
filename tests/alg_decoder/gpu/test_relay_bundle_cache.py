"""
GPU T2's bundle cache holds its standing widths only (`GpuRelayBP._get_bundle`).

A call with R <= batch_size pads to the smallest standing width (a rebatch
bucket or batch_size), and its dummy lanes never reach a shot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase
    from alg_decoder.loss.graph import FactorGraph


def _ctx() -> FactorGraph:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _t2(ctx: FactorGraph, phase: RelayPhase, **kw: Any) -> GpuRelayBP:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP

    dc, dv = compute_degree_padding(ctx.H_csr)
    return GpuRelayBP(
        ctx.H_csr, ctx.channel_llr_base, obs_matrix=ctx.L_csr, dc_pad=dc,
        dv_pad=dv, phase=phase, K=8, verbose=False, ladder_ctx=ctx,
        blend_alpha=1.0, **kw,
    )  # fmt: skip


def _shots(ctx: FactorGraph, R: int, seed: int) -> tuple[npt.NDArray[Any], ...]:
    """
    Errors drawn from the Pauli prior: most shots converge, some stay live.
    """
    from alg_decoder.loss.masking import loss_masks

    H, n_P = ctx.H_csr, ctx.num_mech_pauli
    llr = np.asarray(ctx.channel_llr_base)
    p = np.zeros(H.shape[1])
    p[:n_P] = 1.0 / (1.0 + np.exp(np.clip(llr[:n_P], -30, 30)))
    err = (np.random.default_rng(seed).random((R, H.shape[1])) < p).astype(np.uint8)
    det_values = ((np.asarray(H @ err.T) % 2).T).astype(np.uint8)
    cllr, wa = loss_masks(
        ctx, np.zeros((R, ctx.num_measurements), dtype=bool), blend_alpha=0.0
    )
    return det_values, cllr, wa


def _same(a: dict[str, Any], b: dict[str, Any]) -> None:
    for k in a:
        if isinstance(a[k], np.ndarray) and a[k].dtype != object:
            assert np.array_equal(a[k], b[k]), k


def test_the_cache_holds_the_standing_widths_only(cupy: Any) -> None:
    from alg_decoder.gpu.relay import RelayPhase

    ctx = _ctx()
    phase = RelayPhase("test", [(1.0, 0.0)], num_sets=1, leg_max_iter=2, gamma0_iters=2)
    t2 = _t2(ctx, phase, batch_size=16, rebatch_buckets=(4, 8))
    fixed = {t2.batch_size, *t2.rebatch_buckets}
    rng = np.random.default_rng(0)
    for R in (3, 5, 7, 5, 11):  # each call has R <= batch_size
        from alg_decoder.loss.masking import loss_masks

        cllr, wa = loss_masks(
            ctx, np.zeros((R, ctx.num_measurements), dtype=bool), blend_alpha=0.0
        )
        det_values = rng.integers(0, 2, size=(R, ctx.H_csr.shape[0])).astype(np.uint8)
        out = t2.run(det_values, cllr, wire_active=wa)
        assert np.asarray(out["converged"]).shape == (R,)
        other = [b for b in t2._graph_cache if b not in fixed]
        assert other == [], f"cache holds widths {other} after R={R}"


def test_the_default_buckets_shrink_a_padded_call_and_decode_alike(
    cupy: Any,
) -> None:
    """
    A call below 128 shots pads to a bucket and shrinks as its shots converge.

    It decodes as it does without rebatching, and each shot as it does in
    another call.
    """
    from alg_decoder.gpu.relay import RelayPhase

    ctx = _ctx()
    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=4, leg_max_iter=20, gamma0_iters=10
    )
    det_values, cllr, wa = _shots(ctx, 40, seed=1)
    outs = []
    for rebatch in (True, False):
        t2 = _t2(ctx, phase, batch_size=128, rebatch=rebatch)
        outs.append(t2.run(det_values, cllr, wire_active=wa))
        assert (t2.rebatch_events > 0) == rebatch
        assert set(t2._graph_cache) <= {t2.batch_size, *t2.rebatch_buckets}
    _same(outs[0], outs[1])
    assert 0 < int(np.sum(outs[0]["converged"])) < 40  # both kinds of lane ran
    t2 = _t2(ctx, phase, batch_size=128)
    parts = [  # 5 shots pad to 8, 35 to 64
        t2.run(det_values[s], cllr[s], wire_active=wa[:, s])
        for s in (slice(0, 5), slice(5, 40))
    ]
    for k in outs[0]:
        a = outs[0][k]
        if isinstance(a, np.ndarray) and a.dtype != object:
            assert np.array_equal(a, np.concatenate([p[k] for p in parts])), k
