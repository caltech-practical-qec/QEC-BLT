"""
Fixed-point messages in the relay (`message_quant`, `gpu/kernels/quant.py`).

Off, nothing of it is compiled; with a step too fine to round, the relay decodes
as in float, bit for bit; with a real word every stored value is on the grid and
inside its word; rounding never freezes a live mechanism; and the two quant
kinds are their float kinds with that relay.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from cuda_ptx import entries, ptx

from alg_decoder import config
from alg_decoder.gpu.kernels import sources
from alg_decoder.gpu.kernels.quant import MessageQuant
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph

#: A step no stored value is finer than (every float32 of magnitude 2^-37 or
#: more is a multiple of 2^-60) in words whose top level (2^100) no message
#: reaches: rounding and saturation change nothing.
FINE = MessageQuant(bits=161, step=2.0**-60, posterior_bits=165)
EIGHT = MessageQuant(bits=8, step=20.0 / 127, posterior_bits=12)
FOUR = MessageQuant(bits=4, step=2.5, posterior_bits=8)
#: 4-bit messages of step 2, the mechanisms' own registers 3 binary places finer
SPLIT = MessageQuant(bits=4, step=2.0, posterior_bits=11, fraction_bits=3)


@functools.lru_cache(maxsize=1)
def _ctx() -> FactorGraph:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _shots(
    ctx: FactorGraph, n_shots: int, seed: int, n_lost: int = 3, n_err: int = 4
) -> tuple[npt.NDArray[Any], ...]:
    """Masked per-shot priors and detector values of a few Pauli errors."""
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    chain_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(chain_meas, size=n_lost, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    err = np.zeros(cllr.shape, dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(ctx.num_mech_pauli, size=n_err, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    return det_values, cllr, wa


def _relay(
    ctx: FactorGraph,
    n_shots: int,
    quant: MessageQuant | None,
    *,
    remove_frozen: bool = True,
    latch_every: int = 1,
) -> GpuRelayBP:
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    dc, dv = compute_degree_padding(ctx.H_csr)
    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=4, quorum=2, leg_max_iter=8, gamma0_iters=12
    )
    return GpuRelayBP(
        ctx.H_csr,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        dc_pad=dc,
        dv_pad=dv,
        phase=phase,
        K=8,
        batch_size=n_shots,
        verbose=False,
        rebatch=False,
        ladder_ctx=ctx,
        blend_alpha=1.0,
        remove_frozen=remove_frozen,
        latch_every=latch_every,
        message_quant=quant,
    )


def _strip_quant(src: str) -> str:
    """The source without its `#ifdef QUANT_STEP` blocks (their `#else` kept)."""

    def one(m: re.Match[str]) -> str:
        body = m.group(1)
        return body.split("#else\n", 1)[1] if "#else\n" in body else ""

    return re.sub(r"#ifdef QUANT_STEP\n(.*?)#endif\n", one, src, flags=re.S)


# ---- off: nothing compiled, nothing changed (no GPU)


def test_the_float_module_compiles_as_if_the_switch_did_not_exist() -> None:
    off = sources.relay_source(
        64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True
    )
    assert "QUANT_STEP" in off  # the guarded lines are in the text
    # neither the priors' rounding (`relay_quant.cuh`) nor a fixed-point macro
    # (`quant.cuh`, `MessageQuant.defines`): the switch is never defined
    assert "quant_prior_in" not in off
    assert "#define QUANT_" not in off
    assert entries(ptx(off)) == {
        "layered_check_compute_inplace",
        "layered_var_resync_subset",
        "memory_iter_init",
    }
    # the kernels NVRTC compiles are those of the text without the guarded lines
    assert ptx(off) == ptx(_strip_quant(off))
    # BP's module shares the check kernel and never defines the switch
    bp = sources.bp_source(64, 8, frozen_thr=FROZEN_THR, remove_frozen=False)
    assert ptx(bp) == ptx(_strip_quant(bp))


def test_the_quant_module_adds_the_priors_rounding_and_other_kernels() -> None:
    off = sources.relay_source(
        64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True
    )
    on = sources.relay_source(
        64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True, quant=EIGHT
    )
    assert entries(ptx(on)) == entries(ptx(off)) | {"quant_prior_in"}
    assert ptx(on) != ptx(off)
    # what the float module is checked to lack, this one holds
    assert "#define QUANT_STEP " in on and "#define QUANT_GRID(" in on


# ---- the format


def test_a_word_tops_out_one_level_short_of_its_power_of_two() -> None:
    assert EIGHT.message_max == pytest.approx(20.0)
    assert EIGHT.posterior_max == pytest.approx(2047 * 20.0 / 127)
    assert FOUR.message_max == 17.5 and FOUR.posterior_max == 127 * 2.5
    # the posterior word's fraction: a finer step, the same count of levels
    assert SPLIT.message_max == 14.0 and SPLIT.posterior_step == 0.25
    assert SPLIT.posterior_max == 1023 * 0.25
    assert SPLIT.live_max(FROZEN_THR) == 17.75


@pytest.mark.parametrize("step", [20.0 / 127, 1.0, 2.5, 3.0, 4.5, 6.0, 2.0**-60])
def test_rounding_never_freezes_a_live_prior(step: float) -> None:
    q = MessageQuant(bits=8, step=step, posterior_bits=12)
    live = q.live_max(FROZEN_THR)
    assert np.float32(live) < np.float32(FROZEN_THR)
    x = np.array(
        [-25.0, -3.3, 0.0, 6.9, 17.0, 17.99, FROZEN_THR, 20.0, 1e20], dtype=np.float32
    )
    r = q.round_prior(x, FROZEN_THR)
    was_live = x < FROZEN_THR
    assert (np.abs(r[was_live]) <= live).all()
    assert np.array_equal(r[~was_live], x[~was_live])  # a frozen prior is a flag
    if step > 1e-3:
        assert q.on_grid(r[was_live], posterior=True).all()


def test_a_coarse_step_keeps_a_live_prior_a_level_below_the_threshold() -> None:
    q = MessageQuant(bits=4, step=3.0, posterior_bits=8)
    assert q.message_max == 21.0 and q.live_max(FROZEN_THR) == 15.0
    assert q.round_prior(np.float32(17.0), FROZEN_THR) == 15.0
    # a live prior is a mechanism's own register: it may pass the message
    # word's top level (10.5 here), never the threshold
    q = MessageQuant(bits=4, step=1.5, posterior_bits=8)
    assert q.message_max == 10.5 and q.live_max(FROZEN_THR) == 16.5
    assert q.round_prior(np.float32(-17.0), FROZEN_THR) == -16.5


@pytest.mark.parametrize(
    "bad",
    [
        {"bits": 1, "step": 1.0, "posterior_bits": 4},
        {"bits": 8, "step": 1.0, "posterior_bits": 7},
        {"bits": 8, "step": 0.0, "posterior_bits": 12},
        {"bits": 8, "step": float("inf"), "posterior_bits": 12},
        {"bits": 4, "step": 2.0, "posterior_bits": 6, "fraction_bits": 3},
        {"bits": 4, "step": 2.0, "posterior_bits": 8, "fraction_bits": -1},
    ],
)
def test_a_format_that_is_none_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="message_bits|message_step|fraction"):
        MessageQuant(**bad)


# ---- the relay


@pytest.mark.parametrize("remove_frozen", [True, False])
def test_a_step_too_fine_to_round_decodes_as_float(
    cupy: Any, remove_frozen: bool
) -> None:
    ctx = _ctx()
    det, cllr, wa = _shots(ctx, 16, seed=3)
    outs = []
    for quant in (None, FINE):
        relay = _relay(ctx, len(det), quant, remove_frozen=remove_frozen)
        outs.append(relay.run(det, cllr, wire_active=wa))
    a, b = outs
    assert a["converged"].any()
    for key in ("converged", "correction", "obs", "n_conv", "best_residual"):
        assert np.array_equal(a[key], b[key]), key
    assert np.array_equal(a["posterior_llr"], b["posterior_llr"])
    assert np.array_equal(a["best_weight"], b["best_weight"])


@pytest.mark.parametrize(
    "quant", [EIGHT, FOUR, SPLIT], ids=["8 bits", "4 bits", "4 bits, finer registers"]
)
@pytest.mark.parametrize("remove_frozen", [True, False])
def test_every_stored_value_is_on_the_grid_and_in_its_word(
    cupy: Any, quant: MessageQuant, remove_frozen: bool
) -> None:
    from alg_decoder.gpu.kernels.common import LLR_MAX, PIN_INF

    ctx = _ctx()
    det, cllr, wa = _shots(ctx, 16, seed=5)
    relay = _relay(ctx, len(det), quant, remove_frozen=remove_frozen)
    out = relay.run(det, cllr, wire_active=wa)
    bundle = relay._get_bundle(len(det))
    c2v = cupy.asnumpy(bundle.c2v)
    prior_in = cupy.asnumpy(bundle.prior_in)
    prior = cupy.asnumpy(bundle.prior)
    post = cupy.asnumpy(bundle.posterior)
    frozen = prior_in >= FROZEN_THR
    assert frozen.any() and (~frozen).any()

    # every stored message: the message word
    assert quant.on_grid(c2v).all()
    assert np.abs(c2v).max() > 0
    # a live prior: the posterior word's grid, below the freeze threshold; the
    # sweep wrote the loss mechanisms' (they differ from the masking's)
    assert quant.on_grid(prior_in[~frozen], posterior=True).all()
    assert (np.abs(prior_in[~frozen]) <= quant.live_max(FROZEN_THR)).all()
    if quant.fraction_bits:  # some register is off the message grid
        assert not quant.on_grid(post[~frozen]).all()
    given = quant.round_prior(cllr.T, FROZEN_THR)
    assert (prior_in[~frozen] != given[~frozen]).any()
    # a frozen prior is the flag it was, and its mechanism stays pinned
    assert np.array_equal(prior_in[frozen], cllr.T[frozen])
    pin = np.float32(PIN_INF if remove_frozen else LLR_MAX)
    assert (post[frozen] == pin).all() and (prior[frozen] == pin).all()
    # a live posterior and bias: the posterior word
    assert quant.on_grid(post[~frozen], posterior=True).all()
    assert quant.on_grid(prior[~frozen], posterior=True).all()
    # a frozen mechanism is in no correction
    assert not out["correction"].T[frozen].any()


def test_a_real_word_decodes_and_differs_from_float(cupy: Any) -> None:
    ctx = _ctx()
    det, cllr, wa = _shots(ctx, 32, seed=7)
    a = _relay(ctx, len(det), None).run(det, cllr, wire_active=wa)
    b = _relay(ctx, len(det), EIGHT).run(det, cllr, wire_active=wa)
    # 8 bits still decode these easy shots; the posteriors are other numbers
    assert b["converged"].mean() >= 0.75 * a["converged"].mean() > 0
    assert not np.array_equal(a["posterior_llr"], b["posterior_llr"])
    # the correction's weight is summed from priors on the grid
    ok = b["converged"]
    live_w = EIGHT.round_prior(ctx.channel_llr_base, FROZEN_THR)
    want = (b["correction"][ok] * live_w[None, :]).sum(1)
    assert np.allclose(b["best_weight"][ok], want, rtol=1e-5, atol=1e-4)


# ---- the kinds


DRAWS = {"check_order": -2, "reshuffle": 5, "pass_check_perm": True}
SMALL = {"gamma0_iters": 6, "leg_max_iter": 4, "num_sets": 2, "quorum": 1}


def _config(kind: str, **knobs: Any) -> config.Config:
    from legacy_specs import stage_json

    st, ex = stage_json({"kind": "gpu_relay", "name": "A", "knobs": {}}, 0.0)
    st["kind"] = kind
    st["knobs"].update({**SMALL, **DRAWS, "consensus": 3, "agree": 2, **knobs})
    return config.loads(
        json.dumps(
            {
                "decoder": {
                    "stages": [st],
                    "blend_alpha": 0.0,
                    "loss_model": {"correlation_patches": False},
                },
                "execution": {"devices": "all", "resident": "all", "stages": {"A": ex}},
            }
        )
    )


def _quant_knobs(q: MessageQuant) -> dict[str, Any]:
    return {
        "message_bits": q.bits,
        "message_step": q.step,
        "posterior_bits": q.posterior_bits,
        "posterior_fraction_bits": q.fraction_bits,
    }


@pytest.mark.parametrize("kind", ["gpu_relay_agree", "gpu_relay_largest"])
def test_a_quant_kind_states_its_float_kinds_knobs_and_the_format(kind: str) -> None:
    from alg_decoder.stages import gpu as stage_gpu

    assert stage_gpu.QUANT_KINDS[f"{kind}_quant"] == kind
    cfg = _config(f"{kind}_quant", **_quant_knobs(EIGHT))
    knobs = cfg.decoder.stages[0].knobs
    assert isinstance(knobs, stage_gpu.RelayAgreeQuantKnobs)
    float_knobs = asdict(_config(kind).decoder.stages[0].knobs)
    assert {k: v for k, v in asdict(knobs).items() if k in float_knobs} == float_knobs
    assert stage_gpu._message_quant(knobs) == EIGHT
    split = _config(f"{kind}_quant", **_quant_knobs(SPLIT)).decoder.stages[0].knobs
    assert stage_gpu._message_quant(split) == SPLIT
    # the float kinds take no format, and their relays none
    assert stage_gpu._message_quant(_config(kind).decoder.stages[0].knobs) is None
    with pytest.raises(ValueError):
        _config(kind, **_quant_knobs(EIGHT))
    with pytest.raises(ValueError, match="posterior_bits"):
        _config(f"{kind}_quant", **{**_quant_knobs(EIGHT), "posterior_bits": 4})
    # the config round-trips, its digest its own
    assert config.loads(config.dumps(cfg)) == cfg
    assert config.digest(cfg.decoder) != config.digest(_config(kind).decoder)


@pytest.mark.parametrize("kind", ["gpu_relay_agree", "gpu_relay_largest"])
def test_a_quant_kind_is_its_float_kind_with_that_relay(cupy: Any, kind: str) -> None:
    from decode_contexts import r04_dem

    from alg_decoder.decoder import Decoder

    ctx = r04_dem()
    rng = np.random.default_rng(11)
    err = np.zeros((24, ctx.H_csr.shape[1]), dtype=np.uint8)
    for b in range(len(err)):
        err[b, rng.choice(ctx.num_mech_pauli, size=4, replace=False)] = 1
    det = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    lost = np.zeros((len(det), ctx.num_measurements), dtype=bool)

    def decode(cfg: config.Config) -> Any:
        dec = Decoder(cfg, ctx)
        tiers = [p.message_quant for p in dec.stages[0].decoder.passes]
        return dec.decode(det, lost, project=False), tiers

    base, none = decode(_config(kind))
    fine, formats = decode(_config(f"{kind}_quant", **_quant_knobs(FINE)))
    eight, _ = decode(_config(f"{kind}_quant", **_quant_knobs(EIGHT)))
    assert none == [None] * 3 and formats == [FINE] * 3
    accepted = base.result.accept_tier != "none"
    assert accepted.any()
    assert np.array_equal(base.result.accept_tier, fine.result.accept_tier)
    assert np.array_equal(base.obs, fine.obs)
    assert (eight.result.accept_tier != "none").any()
