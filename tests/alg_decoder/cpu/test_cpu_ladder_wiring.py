"""
The CPU ladder is reachable from a config, not only present.

The CPU stages are built from flat keys (`legacy_specs.cpu`) at the blend their
loss policy takes and run directly, without a GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from legacy_specs import config_of, cpu, cpu_loss_policy

if TYPE_CHECKING:
    from alg_decoder.decoder import CascadeResult
    from alg_decoder.loss.graph import FactorGraph

#: A weight-1 Pauli error resolves in tier 0 but runs the whole per-shot path:
#: trim, sweep, BP, correction back in the global mechanism space.
EASY_COL = 0


def _cpu_cascade(
    ctx: FactorGraph,
    tiers: dict[str, Any],
    det_values: npt.ArrayLike,
    channel_llr: npt.ArrayLike,
    threads: int = 1,
) -> CascadeResult:
    """
    The CPU strategies of `tiers` (the flat CPU-stack keys) as a cascade on
    `ctx`, run on one batch: its `CascadeResult`.
    """
    from alg_decoder.decoder import escalate
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.build import build_stages

    det_values = np.asarray(det_values, dtype=np.uint8)
    # built at the blend the stages' loss policy took (mask: 0, ladder: its
    # blend_alpha, default 1)
    blend = (
        0.0
        if tiers.get("loss_mode", "mask") == "mask"
        else tiers.get("blend_alpha", 1.0)
    )
    stages = build_stages(
        ctx, config_of(cpu(tiers, threads=threads), blend_alpha=blend)
    )
    batch = ShotBatch(
        det_values=det_values,
        channel_llr=np.asarray(channel_llr, dtype=np.float32),
        shot_ids=np.arange(det_values.shape[0]),
    )
    return escalate(stages, batch, ctx.num_mech)


@pytest.fixture
def ctx(dem_graph: FactorGraph) -> FactorGraph:
    """Alias of the session-scoped `dem_graph` (conftest.py), the r04 factor graph."""
    return dem_graph


def _one_shot(
    ctx: FactorGraph,
    tiers: dict[str, Any],
    llr: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.uint8]:
    """Decode a single weight-1-error shot through the CPU T3 dispatch."""
    n_mech = ctx.H_csr.shape[1]
    err = np.zeros(n_mech, dtype=np.uint8)
    err[EASY_COL] = 1
    det_values = np.asarray((ctx.H_csr @ err.astype(np.int32)) % 2, dtype=np.uint8)
    det_values = det_values.reshape(1, -1)
    if llr is None:
        # nothing lost: the frozen template, so every wire trims away
        llr = np.asarray(ctx.channel_llr_base, dtype=np.float64)

    out = _cpu_cascade(ctx, tiers, det_values, np.atleast_2d(llr))
    assert out.corrections.shape[0] == 1
    return np.asarray(out.corrections[0], dtype=np.uint8)


def test_loss_mode_ladder_is_reachable_through_the_tiers_dict(
    ctx: FactorGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`{"loss_mode": "ladder"}` alone runs ladder legs, with no other argument."""
    from alg_decoder.cpu.bp import BPLegsMixin

    legs: list[int] = []
    real = BPLegsMixin._call_ladder_bp

    def spy(self: Any, *a: Any, **k: Any) -> Any:
        legs.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(BPLegsMixin, "_call_ladder_bp", spy)
    corr = _one_shot(ctx, {"loss_mode": "ladder"})
    assert legs, "the shot decoded with no ladder leg"
    assert corr.shape == (ctx.H_csr.shape[1],)
    # the correction is in the global mechanism space, not the trimmed graph's
    assert (ctx.H_csr @ corr.astype(np.int32) % 2).shape[0] == ctx.H_csr.shape[0]


def test_masking_and_ladder_agree_on_a_shot_with_no_loss(ctx: FactorGraph) -> None:
    """
    With nothing lost, both modes return the same correction: `loss_mode` must
    not perturb the Pauli block.
    """
    got_mask = _one_shot(ctx, {"loss_mode": "mask"})
    got_ladder = _one_shot(ctx, {"loss_mode": "ladder"})
    np.testing.assert_array_equal(got_mask, got_ladder)


def test_a_lossy_shot_actually_has_live_ladders(
    ctx: FactorGraph, lossy_llr: Callable[..., npt.NDArray[np.floating[Any]]]
) -> None:
    """On a lossy shot the trim keeps live loss mechanisms and live ladders."""
    from legacy_specs import engine

    llr = lossy_llr(ctx)
    n_P = ctx.num_mech_pauli
    assert (np.abs(llr[n_P:]) < 18.0).sum() > 0, "masking flagged no loss mechanism"

    dec = engine(
        ctx.H_csr,
        np.full(ctx.H_csr.shape[1], 1e-3),
        {"loss_mode": "ladder"},
        L=ctx.L_csr,
        ladder_ctx=ctx,
    )
    view = dec.ladder_view(np.asarray(llr, dtype=np.float32))
    assert view["n_mech"] > n_P, "trimmed graph kept no loss mechanisms"
    assert view["wire_live"].size > 0, (
        "no ladder survived the trim, so sweep is a no-op"
    )
    # And the decode still works on the trimmed graph.
    assert _one_shot(ctx, {"loss_mode": "ladder"}, llr=llr).shape == (
        ctx.H_csr.shape[1],
    )


def test_the_config_surface_and_the_decoder_agree_on_what_is_valid(
    ctx: FactorGraph,
) -> None:
    """A config the checks accept decodes without error."""
    from legacy_specs import production

    cfg = {"loss_mode": "ladder", "blend_alpha": 0.5, "loss_damping": 0.9}
    config_of(production(cpu_knobs=cfg, blend_alpha=0.5), blend_alpha=0.5)
    assert _one_shot(ctx, cfg).shape == (ctx.H_csr.shape[1],)


def test_the_cpu_masking_blend_is_the_decoders_not_settable() -> None:
    """
    A config has one blend (`DecoderConfig.blend_alpha`) and the CPU loss
    policy derives from it.

    At blend > 0 the masks seed the all-round mechanisms at `all_llr`; only the
    ladder updates them, so masking at that blend would leave them at maximum
    entropy. Stage specs written for another blend are refused.
    """
    from dataclasses import fields, replace

    from decode_contexts import r04_dem

    from alg_decoder import config
    from alg_decoder.decoder import Decoder
    from alg_decoder.stages.cpu import loss_policy

    dem = r04_dem()
    for blend, mode in ((0.0, "mask"), (0.5, "ladder"), (1.0, "ladder")):
        cfg = config_of(cpu(cpu_loss_policy(blend)), blend_alpha=blend)
        for st in cfg.decoder.stages:
            assert not {"loss_mode", "blend_alpha"} & {f.name for f in fields(st.knobs)}
        assert {
            loss_policy(st.knobs, blend).loss_mode for st in cfg.decoder.stages
        } == {mode}
        dec = Decoder(config.with_execution(cfg, cpu_threads=1), dem)
        assert dec.blend_alpha == blend
        assert len(dec.stages) == len(cfg.decoder.stages)
    # stages written for one policy are refused at another blend, not decoded
    for written, blend in ((0.0, 1.0), (1.0, 0.0)):
        cfg = config_of(cpu(cpu_loss_policy(written)), blend_alpha=written)
        with pytest.raises(ValueError, match="ladder's settings"):
            replace(cfg, decoder=replace(cfg.decoder, blend_alpha=blend))


#: The ladder segment of the C entries' arguments, in `checkserial_bp._LADDER`'s
#: order
LADDER_ARGS = (
    "n_P",
    "graph",
    "sweep_scratch",
    "n_all",
    "all_cols",
    "all_llr",
    "static_loss_prior",
    "blend_alpha",
    "ladder_every",
    "loss_damping",
    "patch",
    "prior",
    "lam_lad",
    "lam_new",
    "lam_chk",
)


def test_the_ladder_settings_and_the_shots_patches_reach_the_kernel(
    patched_ctx: FactorGraph,
) -> None:
    """
    Every ladder leg hands `checkserial_ladder_decode` its stage's settings (set
    off their defaults) and its shot's view, on the shipped boundary fallback's
    BP_P0 over the Steane memory with live correlated pairs.
    """
    import ctypes
    import dataclasses

    from decode_contexts import FULL

    from alg_decoder import config
    from alg_decoder.cpu.kernels import checkserial_bp
    from alg_decoder.decoder import escalate
    from alg_decoder.loss.loss_model import LossModel
    from alg_decoder.loss.masking import loss_masks
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.build import build_stages

    assert len(LADDER_ARGS) == len(checkserial_bp._LADDER)
    ctx = patched_ctx
    shipped = config.cut(config.named("loss_fallback_cpu_ip_2026_11"), ["BP_P0"])
    (p0,) = shipped.decoder.stages
    knobs = dataclasses.replace(p0.knobs, ladder_every=3, loss_damping=0.6)
    cfg = dataclasses.replace(
        config.with_execution(shipped, cpu_threads=1),
        decoder=dataclasses.replace(
            shipped.decoder,
            stages=(dataclasses.replace(p0, knobs=knobs),),
            blend_alpha=0.8,
            loss_model=LossModel(**FULL),
        ),
    )
    (stage,) = build_stages(ctx, cfg)
    engine = stage.engine

    views: list[dict[str, Any]] = []
    build_view = engine.ladder_view

    def ladder_view(*a: Any, **k: Any) -> dict[str, Any]:
        views.append(build_view(*a, **k))
        return views[-1]

    calls: list[dict[str, Any]] = []

    class Lib:
        """The engine's library, recording each ladder call's ladder segment."""

        def __init__(self, lib: Any) -> None:
            self._lib = lib

        def __getattr__(self, name: str) -> Any:
            return getattr(self._lib, name)

        def checkserial_ladder_decode(self, *args: Any) -> None:
            first = len(checkserial_bp._HEAD)
            seg = dict(zip(LADDER_ARGS, args[first : first + len(LADDER_ARGS)]))
            calls.append({"view": views[-1], **seg})
            self._lib.checkserial_ladder_decode(*args)

    engine.ladder_view = ladder_view  # type: ignore[method-assign]
    engine._lib = Lib(engine._lib)

    def address(p: Any) -> int | None:
        return None if p is None else ctypes.cast(p, ctypes.c_void_p).value

    corr = ctx.corr
    assert corr is not None
    meas_lost = np.zeros((2, ctx.num_measurements), dtype=bool)
    meas_lost[:, ctx.wire_meas[corr.wire[:5]].ravel()] = True
    llr, _ = loss_masks(ctx, meas_lost, blend_alpha=0.8)
    err = np.zeros((2, ctx.num_mech), dtype=np.uint8)
    err[0, 0] = err[1, [1, 2]] = 1
    det = ((ctx.H_csr @ err.T) % 2).T.astype(np.uint8)
    escalate([stage], ShotBatch(det, llr, np.arange(2)), ctx.num_mech)

    assert calls, "no leg ran the ladder kernel"
    for c in calls:
        v = c["view"]
        assert v["patch"] is not None and v["patch"][0].n_patch >= 5
        assert c["ladder_every"] == 3
        assert c["loss_damping"].value == np.float32(0.6)
        assert c["blend_alpha"].value == np.float32(0.8)
        assert c["patch"] == ctypes.addressof(v["patch"][0])
        assert c["graph"] == ctypes.addressof(v["graph"][0])
        assert c["n_P"] == v["n_P"] and c["n_all"] == v["all_mechs"].size > 0
        assert address(c["all_cols"]) == v["all_mechs"].ctypes.data
        assert address(c["all_llr"]) == v["all_llr"].ctypes.data
        assert address(c["static_loss_prior"]) == v["static_loss_prior"].ctypes.data
