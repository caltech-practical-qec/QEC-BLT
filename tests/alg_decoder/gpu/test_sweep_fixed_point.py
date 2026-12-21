"""
The relay wholly in fixed point: the loss sweep's `SWEEP_QUANT` section
(`gpu/kernels/quant.py` `SweepQuant`) and the memory strengths' grid, both off
by default.

Off, the sweep compiles to the float sweep's kernels; on, its arithmetic is the
Python mirror's (`SweepQuant.max_star`, `round`), a grid too fine to round
decodes as float bit for bit, and a real word keeps what the sweep writes on its
grid and below the freeze threshold. The two fixed kinds are the quant kinds
with these four knobs.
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
from cuda_host import compiler, fake_cupy
from cuda_ptx import entries, ptx

from alg_decoder import config
from alg_decoder.gpu.kernels import sources
from alg_decoder.gpu.kernels.quant import (
    SWEEP_NEG_INF,
    MessageQuant,
    SweepQuant,
    round_strength,
)
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.gpu.relay import GpuRelayBP

#: A sweep grid no value is finer than (every float32 of magnitude 2^-76 or more
#: is a multiple of 2^-100) in a word whose top (2^39) no value reaches: the
#: section rounds nothing, so it computes what the float sweep does.
FINE_SWEEP = SweepQuant(bits=140, step=2.0**-100)
#: the message path's twin of it
FINE_MSG = MessageQuant(bits=161, step=2.0**-60, posterior_bits=165)
#: a 12-bit word of step 20/127, the full table
TWELVE = SweepQuant(bits=12, step=20.0 / 127)
#: a 6-bit word, plain max-log
SIX_MAXLOG = SweepQuant(bits=6, step=0.5, table=0)
#: a 6-bit word with a two-entry table
SIX_T2 = SweepQuant(bits=6, step=0.5, table=2)
#: tables cut short on steps no binary fraction is: the difference of two
#: levels `table` apart comes out a hair below `table * step`
TRUNCATED = [
    SweepQuant(bits=8, step=0.3, table=3),
    SweepQuant(bits=10, step=0.1, table=5),
    SweepQuant(bits=8, step=20.0 / 127, table=4),
]
WIDTHS = sources.SweepWidths(9, 5, 7, 3)
MECHS = [(), ("soft",), ("patch",), ("soft", "patch")]


# ---- off: nothing of the section is compiled (no GPU)


def _as_written(src: str) -> str:
    """
    The source without its fixed-point hooks: the `#ifdef SWEEP_QUANT` and
    `#ifdef LADDER_QUANT` blocks (their `#else` kept), the identity hooks'
    definitions, and every `LADDER_Q(`, `PATCH_Q(` and `SQ(` written as the
    parenthesis the identity expands to.
    """

    def keep_else(m: re.Match[str]) -> str:
        body = m.group(1)
        return body.split("#else\n", 1)[1] if "#else\n" in body else ""

    for guard in ("SWEEP_QUANT", "LADDER_QUANT"):
        src = re.sub(rf"#ifdef {guard}\n(.*?)#endif\n", keep_else, src, flags=re.S)
    src = re.sub(
        r"#ifndef (?:LADDER_Q|PATCH_Q)\n(.*?)#endif\n",
        lambda m: m.group(1).split("#else\n", 1)[0],
        src,
        flags=re.S,
    )
    src = re.sub(r"#define (?:LADDER_Q|PATCH_Q|SQ)\(x\) +\(x\)\n", "", src)
    return re.sub(r"\b(?:LADDER_Q|PATCH_Q|SQ)\(", "(", src)


@pytest.mark.parametrize("mechs", MECHS, ids=lambda m: "+".join(m) or "plain")
def test_the_float_sweep_defines_nothing_of_the_section(mechs: tuple[str, ...]) -> None:
    off = sources.sweep_source(WIDTHS, mechs, frozen_thr=FROZEN_THR)
    assert "#ifdef SWEEP_QUANT" in off  # the guarded lines are in the text
    assert "#define SWEEP_QUANT" not in off and "#define SQ_STEP" not in off
    # LADDER_Q and PATCH_Q stay the identity, the probe is not compiled
    assert "sweep_quant_probe" not in entries(ptx(off))
    # the kernels NVRTC compiles are those of the rules as written
    written = _as_written(off)
    assert "#ifdef" not in written
    assert not re.search(r"\b(?:LADDER_Q|PATCH_Q|SQ)\(", written)
    assert ptx(off) == ptx(written)
    on = sources.sweep_source(WIDTHS, mechs, frozen_thr=FROZEN_THR, quant=TWELVE)
    assert entries(ptx(on)) == entries(ptx(off)) | {"sweep_quant_probe"}
    assert ptx(on) != ptx(off)


def test_the_rules_hook_is_the_identity_in_every_other_module() -> None:
    # the relay's and BP's check modules include the rules and never define it
    for src in (
        sources.relay_source(
            64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True
        ),
        sources.bp_source(64, 8, frozen_thr=FROZEN_THR, remove_frozen=False),
    ):
        assert "#define LADDER_QUANT" not in src
        assert "#define LADDER_Q(x) (x)" in src
        assert ptx(src) == ptx(_as_written(src))


# ---- the format


def test_a_sweep_word_tops_out_and_clips_on_its_grid() -> None:
    assert TWELVE.top == pytest.approx(2047 * 20.0 / 127)
    assert TWELVE.clip == 20.0  # 127 levels: the float clip is a level
    assert SIX_MAXLOG.top == 15.5 and SIX_MAXLOG.clip == 15.5
    odd = SweepQuant(bits=10, step=0.3)
    assert odd.clip == pytest.approx(19.8) and odd.clip <= 20.0
    assert odd.round(np.float32(odd.clip))[()] == np.float32(odd.clip)


def test_the_table_is_log1p_exp_on_its_grid_and_ends_where_it_rounds_to_zero() -> None:
    for q in (TWELVE, SIX_T2, SweepQuant(bits=8, step=0.25)):
        t = q.table_values()
        d = np.arange(t.size) * q.step
        want = q.step * np.rint(np.log1p(np.exp(-d)) / q.step)
        np.testing.assert_allclose(t, want, rtol=0, atol=1e-6)
        assert (t[: min(t.size, 2)] > 0).all()
    full = TWELVE.table_size
    assert TWELVE.table_values()[-1] > 0
    assert TWELVE.round(np.log1p(np.exp(-full * TWELVE.step)))[()] == 0
    assert SIX_MAXLOG.table_size == 0 and SIX_T2.table_size == 2
    # the full table is the counted one: the kernel computes any d, which past
    # the count rounds to 0
    assert SweepQuant(12, 20.0 / 127, full).table_values().tolist() == (
        TWELVE.table_values().tolist()
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"bits": 1, "step": 1.0},
        {"bits": 6, "step": 0.0},
        {"bits": 6, "step": 1.0, "table": -2},
    ],
)
def test_a_sweep_format_that_is_none_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SweepQuant(**bad)


def test_the_strengths_grid_rounds_or_leaves_them() -> None:
    g = np.array([-0.15, 0.1, 0.33, 0.65], dtype=np.float32)
    assert np.array_equal(round_strength(g, 0.0), g)
    assert round_strength(g, 1 / 16).tolist() == [-0.125, 0.125, 0.3125, 0.625]
    with pytest.raises(ValueError):
        round_strength(g, -0.1)


# ---- the section's arithmetic on the card


def _probe(cupy: Any, q: SweepQuant, a: Any, b: Any) -> tuple[Any, Any]:
    from alg_decoder.gpu.kernels.sweep import build_module

    mod = build_module(WIDTHS, (), frozen_thr=FROZEN_THR, quant=q)
    k = mod.get_function("sweep_quant_probe")
    a_d = cupy.asarray(np.asarray(a, dtype=np.float32))
    b_d = cupy.asarray(np.asarray(b, dtype=np.float32))
    lse, rnd = cupy.empty_like(a_d), cupy.empty_like(a_d)
    n = a_d.size
    k(((n + 127) // 128,), (128,), (a_d, b_d, lse, rnd, np.int32(n)))
    return cupy.asnumpy(lse), cupy.asnumpy(rnd)


def _pairs(q: SweepQuant, n: int) -> tuple[npt.NDArray[np.float32], ...]:
    """Pairs of terms across the word and past it, some equal, some flags."""
    rng = np.random.default_rng(1)
    a = rng.uniform(-1.3 * q.top, 1.3 * q.top, n).astype(np.float32)
    b = (a + rng.normal(0, 3, n)).astype(np.float32)
    b[::7] = a[::7]  # equal terms: the table's first entry
    a[::11] = np.float32(SWEEP_NEG_INF)  # a flag yields the other term
    b[::13] = np.float32(SWEEP_NEG_INF)
    return a, b


@pytest.mark.parametrize(
    "q",
    [TWELVE, SIX_MAXLOG, SIX_T2, *TRUNCATED],
    ids=["12b", "6b max-log", "6b T2", "0.3 T3", "0.1 T5", "20/127 T4"],
)
def test_max_star_compiled_for_the_host_is_the_mirror_s(q: SweepQuant) -> None:
    if compiler() is None:
        pytest.skip("no C++ compiler")
    a, b = _pairs(q, 4000)
    src = sources.sweep_source(WIDTHS, (), frozen_thr=FROZEN_THR, quant=q)
    k = fake_cupy().RawModule(code=src).get_function("sweep_quant_probe")
    lse, rnd = np.empty_like(a), np.empty_like(a)
    k(((a.size + 127) // 128,), (128,), (a, b, lse, rnd, np.int32(a.size)))
    assert np.array_equal(lse, q.max_star(a, b))
    assert np.array_equal(rnd, q.round(a))


@pytest.mark.parametrize(
    "q",
    [TWELVE, SIX_MAXLOG, SIX_T2, TRUNCATED[0]],
    ids=["12b", "6b max-log", "6b T2", "0.3 T3"],
)
def test_max_star_on_the_card_is_the_mirror_s(cupy: Any, q: SweepQuant) -> None:
    n = 20000
    a, b = _pairs(q, n)
    lse, rnd = _probe(cupy, q, a, b)
    assert np.array_equal(lse, q.max_star(a, b))
    assert np.array_equal(rnd, q.round(a))
    live = (a > SWEEP_NEG_INF) & (b > SWEEP_NEG_INF)
    # on the grid and in the word; within a step of float where nothing saturates
    level = lse[live] / q.step
    assert np.allclose(level, np.rint(level), atol=1e-3)
    assert (np.abs(lse[live]) <= q.top * (1 + 1e-6)).all()
    inside = live & (np.abs(a) < q.top - 2) & (np.abs(b) < q.top - 2)
    err = np.abs(lse[inside] - np.logaddexp(a[inside], b[inside]))
    # the terms' and the result's rounding (a step), and the table's: an
    # entry's rounding (half a step) or, past its end, the correction left out
    left_out = np.log1p(np.exp(-q.table_size * q.step))
    bound = q.step + max(q.step / 2, left_out)
    assert err.max() <= bound + 1e-5
    assert (
        lse[np.isin(np.arange(n), np.arange(0, n, 11))].tolist()
        == q.round(b[::11]).tolist()
    )


# ---- the relay with the section


@functools.lru_cache(maxsize=1)
def _ctx() -> DemContext:
    from decode_contexts import r04_dem

    return r04_dem()


def _shots(
    n_shots: int, seed: int, n_lost: int = 3, n_err: int = 4, n_pairs: int = 2
) -> tuple[Any, ...]:
    """
    Detector values of a few Pauli errors, a few lost chain measurements, and
    both wires of a few correlated pairs lost (a patch is active only then).
    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    ctx = _ctx()
    g = factor_graph(ctx, LossModel.of({"correlation_patches": True}))
    rng = np.random.default_rng(seed)
    lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    chain_meas = np.unique(g.wire_meas[g.chain_wires])
    pair_wires = np.asarray(g.corr.wire).reshape(-1, 2)
    err = np.zeros((n_shots, ctx.H_csr.shape[1]), dtype=np.uint8)
    for s in range(n_shots):
        lost[s, rng.choice(chain_meas, size=n_lost, replace=False)] = True
        for k in rng.choice(len(pair_wires), size=n_pairs, replace=False):
            lost[s, g.wire_meas[pair_wires[k]]] = True
        err[s, rng.choice(ctx.num_mech_pauli, size=n_err, replace=False)] = 1
    det = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    return det, lost


DRAWS = {"check_order": -2, "reshuffle": 5, "pass_check_perm": True}
SMALL = {"gamma0_iters": 6, "leg_max_iter": 4, "num_sets": 2, "quorum": 1}


def _config(kind: str, **knobs: Any) -> config.Config:
    """One stage of `kind`, three passes, the full loss model and the soft merge."""
    from legacy_specs import stage_json

    st, ex = stage_json({"kind": "gpu_relay", "name": "A", "knobs": {}}, 0.0)
    st["kind"] = kind
    st["knobs"].update(
        {
            **SMALL,
            **DRAWS,
            "consensus": 3,
            "agree": 2,
            "soft_merge": "full",
            "remove_frozen": True,
            **knobs,
        }
    )
    return config.loads(
        json.dumps(
            {
                "decoder": {
                    "stages": [st],
                    "blend_alpha": 1.0,
                    "loss_model": {"correlation_patches": True},
                },
                "execution": {"devices": "all", "resident": "all", "stages": {"A": ex}},
            }
        )
    )


def _fixed_knobs(
    msg: MessageQuant, sweep: SweepQuant, strength_step: float = 0.0
) -> dict[str, Any]:
    return {
        "message_bits": msg.bits,
        "message_step": msg.step,
        "posterior_bits": msg.posterior_bits,
        "posterior_fraction_bits": msg.fraction_bits,
        "sweep_bits": sweep.bits,
        "sweep_step": sweep.step,
        "sweep_table": sweep.table,
        "strength_step": strength_step,
    }


def _tiers(dec: Any) -> list[GpuRelayBP]:
    """The relays of a decoder's one stage (a wrapper forwards what it lacks)."""
    return list(dec.stages[0].decoder.passes)


def _decode(cfg: config.Config, det: Any, lost: Any) -> tuple[Any, list[GpuRelayBP]]:
    from alg_decoder.decoder import Decoder

    dec = Decoder(cfg, _ctx())
    return dec.decode(det, lost, project=False), _tiers(dec)


@pytest.mark.parametrize("kind", ["gpu_relay_agree", "gpu_relay_largest"])
def test_a_fixed_kind_states_its_quant_kinds_knobs_and_four_more(kind: str) -> None:
    from alg_decoder.stages import gpu as stage_gpu

    assert stage_gpu.FIXED_KINDS[f"{kind}_fixed"] == kind
    cfg = _config(f"{kind}_fixed", **_fixed_knobs(FINE_MSG, TWELVE, 1 / 16))
    knobs = cfg.decoder.stages[0].knobs
    assert isinstance(knobs, stage_gpu.RelayFixedKnobs)
    quant = asdict(
        _config(
            f"{kind}_quant",
            **{
                k: v
                for k, v in _fixed_knobs(FINE_MSG, TWELVE).items()
                if "sweep" not in k and "strength" not in k
            },
        )
        .decoder.stages[0]
        .knobs
    )
    assert {k: v for k, v in asdict(knobs).items() if k in quant} == quant
    assert stage_gpu._message_quant(knobs) == FINE_MSG
    assert stage_gpu._sweep_quant(knobs) == TWELVE
    assert stage_gpu._strength_step(knobs) == 1 / 16
    # the quant and float kinds take no sweep format and no grid
    q = _config(
        f"{kind}_quant",
        **{
            "message_bits": 8,
            "message_step": 0.5,
            "posterior_bits": 12,
            "posterior_fraction_bits": 0,
        },
    )
    assert stage_gpu._sweep_quant(q.decoder.stages[0].knobs) is None
    assert stage_gpu._strength_step(q.decoder.stages[0].knobs) == 0.0
    with pytest.raises(ValueError, match="sweep_step"):
        _config(
            f"{kind}_fixed", **{**_fixed_knobs(FINE_MSG, TWELVE), "sweep_step": 0.0}
        )
    with pytest.raises(ValueError, match="strength_step"):
        _config(f"{kind}_fixed", **_fixed_knobs(FINE_MSG, TWELVE, -1.0))
    assert config.loads(config.dumps(cfg)) == cfg
    assert config.digest(cfg.decoder) != config.digest(q.decoder)


@pytest.mark.parametrize("kind", ["gpu_relay_agree", "gpu_relay_largest"])
def test_a_grid_too_fine_to_round_decodes_as_float(cupy: Any, kind: str) -> None:
    det, lost = _shots(24, seed=11)
    base, tiers = _decode(_config(kind), det, lost)
    fine, fixed = _decode(
        _config(f"{kind}_fixed", **_fixed_knobs(FINE_MSG, FINE_SWEEP)), det, lost
    )
    assert [t.sweep_quant for t in tiers] == [None] * 3
    assert [t.sweep_quant for t in fixed] == [FINE_SWEEP] * 3
    # the sweep ran with both mechanisms
    assert fixed[0]._sweeper.mechanisms == ("soft", "patch")
    accepted = base.result.accept_tier != "none"
    assert accepted.any()
    assert np.array_equal(base.result.accept_tier, fine.result.accept_tier)
    assert np.array_equal(base.obs, fine.obs)
    # and the priors the sweep left in every width the passes ran at
    for a, b in zip(tiers, fixed, strict=True):
        assert sorted(a._graph_cache) == sorted(b._graph_cache)
        for n in list(a._graph_cache):
            pa = cupy.asnumpy(a._get_bundle(n).prior_in)
            pb = cupy.asnumpy(b._get_bundle(n).prior_in)
            assert np.array_equal(pa, pb)


def _relay_alone(
    sweep: SweepQuant | None,
    strength_step: float = 0.0,
    msg: MessageQuant | None = None,
) -> GpuRelayBP:
    """One relay on r04's factor graph with patches, the soft merge off."""
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    g = factor_graph(_ctx(), LossModel.of({"correlation_patches": True}))
    assert g.corr is not None and g.corr.num_pairs
    dc, dv = compute_degree_padding(g.H_csr)
    phase = RelayPhase(
        "test", [(1.0, 0.0)], num_sets=4, quorum=2, leg_max_iter=8, gamma0_iters=12
    )
    return GpuRelayBP(
        g.H_csr,
        g.channel_llr_base,
        obs_matrix=g.L_csr,
        dc_pad=dc,
        dv_pad=dv,
        phase=phase,
        K=8,
        batch_size=16,
        verbose=False,
        rebatch=False,
        ladder_ctx=g,
        blend_alpha=1.0,
        remove_frozen=True,
        latch_every=1,
        message_quant=msg,
        sweep_quant=sweep,
        strength_step=strength_step,
    )


def _masked(relay: GpuRelayBP, seed: int) -> tuple[npt.NDArray[Any], ...]:
    from alg_decoder.loss.masking import loss_masks

    det, lost = _shots(16, seed)
    cllr, wa = loss_masks(relay.ladder_graph, lost, blend_alpha=1.0)
    return det, cllr, wa


@pytest.mark.parametrize("q", [SIX_MAXLOG, TWELVE], ids=["6b max-log", "12b"])
def test_what_the_sweep_writes_is_on_its_grid_below_the_freeze(
    cupy: Any, q: SweepQuant
) -> None:
    from alg_decoder.contract import LADDER_MAX_OUT

    relay = _relay_alone(q)
    det, cllr, wa = _masked(relay, seed=5)
    out = relay.run(det, cllr, wire_active=wa)
    prior_in = cupy.asnumpy(relay._get_bundle(len(det)).prior_in)
    given = cllr.T
    frozen = given >= FROZEN_THR
    assert frozen.any()
    # a frozen mechanism is the flag it was, and in no correction
    assert np.array_equal(prior_in[frozen], given[frozen])
    assert not out["correction"].T[frozen].any()
    # every live prior the sweep rewrote: on the sweep's grid, at most its
    # ceiling, below the freeze threshold
    wrote = (~frozen) & (prior_in != given)
    assert wrote.any()
    v = prior_in[wrote]
    on_grid = np.isclose(v / q.step, np.rint(v / q.step), atol=1e-3)
    # the ceiling (17, off a 20/127 grid) is the one value off it
    assert (on_grid | (v == np.float32(LADDER_MAX_OUT))).all()
    assert (v < FROZEN_THR).all() and (v <= LADDER_MAX_OUT).all()
    if q.top < LADDER_MAX_OUT:  # the word itself caps it
        assert (np.abs(v) <= q.top).all()
    # the patches' messages and extrinsics: on the grid too
    _, msg, ext, _ = relay._sweeper._mech["patch"]._bufs[len(det)]
    for buf in (msg, ext):
        x = cupy.asnumpy(buf)
        x = x[x > SWEEP_NEG_INF]
        assert (x != 0).any()
        assert np.allclose(x / q.step, np.rint(x / q.step), atol=1e-3)


def test_a_real_sweep_word_decodes_and_differs_from_float(cupy: Any) -> None:
    a_relay, b_relay = _relay_alone(None), _relay_alone(SIX_MAXLOG)
    det, cllr, wa = _masked(a_relay, seed=7)
    a = a_relay.run(det, cllr, wire_active=wa)
    b = b_relay.run(det, cllr, wire_active=wa)
    assert b["converged"].mean() >= 0.75 * a["converged"].mean() > 0
    pa = cupy.asnumpy(a_relay._get_bundle(len(det)).prior_in)
    pb = cupy.asnumpy(b_relay._get_bundle(len(det)).prior_in)
    assert not np.array_equal(pa, pb)


def test_the_strengths_are_drawn_on_their_grid(cupy: Any) -> None:
    plain, gridded = _relay_alone(None), _relay_alone(None, strength_step=1 / 16)
    a = cupy.asnumpy(plain._sample_gamma_sched(0, 5))[1:]
    b = cupy.asnumpy(gridded._sample_gamma_sched(0, 5))[1:]
    assert np.array_equal(b, round_strength(a, 1 / 16))
    assert not np.array_equal(a, b)
    assert np.array_equal(b * 16, np.rint(b * 16))
    assert plain.gamma0_value(0.1) == np.float32(0.1)
    assert gridded.gamma0_value(0.1) == np.float32(0.125)
