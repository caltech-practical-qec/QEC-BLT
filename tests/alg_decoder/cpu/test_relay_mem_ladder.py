"""
The mem+ladder relay leg: equivalence gate, wiring, and validation.

`checkserial_relay_mem_ladder_decode` combines relay memory (gamma) on the
Pauli block with the ladder sweep on the loss block. With gamma zero and no
warm start the memory blend is skipped, so it must equal the plain ladder entry
bit for bit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from legacy_specs import UPSTREAM_CPU_KNOBS, config_of, engine

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.dem_tools.context import DemContext

EASY_COL = 0


def _decoder(ctx: DemContext, **tiers: Any) -> CpuEngine:
    base = {
        **UPSTREAM_CPU_KNOBS,
        "loss_mode": "ladder",
        **tiers,
    }
    dec: CpuEngine = engine(
        ctx.H_csr,
        np.full(ctx.H_csr.shape[1], 1e-3),
        base,
        L=ctx.L_csr,
        ladder_ctx=ctx,
    )
    return dec


def _shot(ctx: DemContext) -> npt.NDArray[np.uint8]:
    n_mech = ctx.H_csr.shape[1]
    err = np.zeros(n_mech, dtype=np.uint8)
    err[EASY_COL] = 1
    return np.ascontiguousarray(
        np.asarray((ctx.H_csr @ err.astype(np.int32)) % 2), dtype=np.uint8
    ).ravel()


def test_gamma_zero_is_bit_identical_to_the_ladder_leg(
    dem_ctx: DemContext, lossy_llr: Callable[..., npt.NDArray[Any]]
) -> None:
    dec = _decoder(dem_ctx, phase2_mem_ladder=True)
    cl = lossy_llr(dem_ctx, dtype=np.float32)
    view = dec.ladder_view(cl)
    assert view["wire_live"].size > 0, "fixture must exercise live wires"
    det_values = _shot(dem_ctx)
    alpha = dec._alpha_for(60, 0.9, 5.0)

    conv_l, res_l, llr_l = dec._call_ladder_bp(det_values, cl, 60, alpha, 12345, view)
    gamma = np.zeros(dec.num_mech, dtype=np.float32)
    conv_c, res_c, llr_c = dec._call_ladder_bp(
        det_values, cl, 60, alpha, 12345, view, gamma=gamma, m_init=None
    )
    assert conv_c == conv_l
    assert res_c == res_l
    assert np.array_equal(llr_c, llr_l)


def _p2_schedule(dec: CpuEngine) -> dict[str, Any]:
    """The mem relay's schedule and settings from the stack's own tier 2."""
    from alg_decoder.cpu.strategies import P2QuorumRelay

    (p2,) = [b for b in dec._stack if isinstance(b, P2QuorumRelay)]
    return {"alpha_max": p2.alpha_max, "tau": p2.tau, "mem": p2.mem}


def test_mem_ladder_leg_converges_and_matches_the_detector_values(
    dem_ctx: DemContext, lossy_llr: Callable[..., npt.NDArray[Any]]
) -> None:
    dec = _decoder(dem_ctx, phase2_mem_ladder=True)
    cl = lossy_llr(dem_ctx, dtype=np.float32)
    legs = dec._new_buffers()
    legs.view = dec.ladder_view(cl)
    det_values = _shot(dem_ctx)
    alpha = dec._alpha_for(100, 0.9, 5.0)
    conv, corr, res, _llr = dec._relay_bp_mem(
        det_values,
        1.0,
        4,
        100,
        alpha,
        dec.base_seed,
        0,
        legs,
        channel_llr=cl,
        **_p2_schedule(dec),
    )
    assert conv and res == 0
    assert corr is not None
    assert np.array_equal(dec._det_values_of(corr), det_values)


def test_mem_ladder_off_is_bit_identical_to_the_default(
    dem_ctx: DemContext, lossy_llr: Callable[..., npt.NDArray[Any]]
) -> None:
    """mem_ladder off equals the default path exactly."""
    cl = lossy_llr(dem_ctx, dtype=np.float32)
    det_values = _shot(dem_ctx)
    corrs: list[npt.NDArray[np.uint8] | None] = []
    tiers: dict[str, Any]
    for tiers in ({"phase2_mem_ladder": False}, {}):
        dec = _decoder(dem_ctx, **tiers)
        legs = dec._new_buffers()
        legs.view = dec.ladder_view(cl)
        alpha = dec._alpha_for(100, 0.9, 5.0)
        conv, corr, _res, _ = dec._relay_bp_mem(
            det_values,
            1.0,
            4,
            100,
            alpha,
            dec.base_seed,
            0,
            legs,
            channel_llr=cl,
            **_p2_schedule(dec),
        )
        assert conv
        corrs.append(corr)
    assert np.array_equal(
        cast("npt.NDArray[np.uint8]", corrs[0]), cast("npt.NDArray[np.uint8]", corrs[1])
    )


def test_mem_ladder_requires_ladder_and_mem() -> None:
    """
    The combined kernel exists only on a mem relay's legs with the ladder
    live: the engine refuses it under the mask, a config under either.
    """
    import scipy.sparse as sp

    H = sp.csr_matrix(np.eye(4, dtype=np.uint8))
    with pytest.raises(ValueError, match="needs the ladder policy"):
        engine(
            H,
            np.full(4, 1e-3),
            {
                "phase2_mem_ladder": True,
                "phase2_relay_kind": "mem",
                "loss_mode": "mask",
            },
        )
    for blend, relay in ((0.0, "mem"), (1.0, "remix")):
        policy = {"loss_mode": "ladder", "blend_alpha": blend} if blend else {}
        knobs = {**policy, "relay_kind": relay, "mem_ladder": True}
        with pytest.raises(ValueError, match="mem_ladder"):
            config_of(
                [{"kind": "cpu_quorum_relay", "name": "p2", "knobs": knobs}],
                blend_alpha=blend,
            )
