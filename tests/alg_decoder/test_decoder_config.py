"""
`alg_decoder.config`: the decoder's configuration, exhaustive and strict.

A missing field, an unknown one, a value of another type, and a cascade the
build would refuse are each refused.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import local_configs
import pytest
from cpu_batch import decode_batch

from alg_decoder import config
from alg_decoder.loss.loss_model import LossModel

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext

#: shipped configs, each with its blend, loss model and residency
SHIPPED: dict[str, dict[str, Any]] = {
    "loss_reliable_first_2026_11": dict(blend_alpha=1.0, loss_model={}, resident="all"),
    "sandbox_joint_t1d": dict(
        blend_alpha=1.0,
        loss_model={"correlation_patches": True},
        resident="all",
    ),
    "lossfree_items_2026_10_q3": dict(blend_alpha=0.0, loss_model={}, resident="one"),
}


def test_the_shipped_files_are_in_the_canonical_form() -> None:
    for path in [
        *config.CONFIG_DIR.glob("*.json"),
        *local_configs.CONFIG_DIR.glob("*.json"),
    ]:
        assert config.dumps(config.load(path)) == path.read_text(encoding="utf-8")


def _data(name: str = "sandbox_joint_t1d") -> dict[str, Any]:
    data: dict[str, Any] = config.to_json(local_configs.named(name))
    return data


def test_a_config_refuses_a_missing_or_unknown_field() -> None:
    good = _data()
    config.from_json(good)
    bad = _data()
    del bad["decoder"]["stages"][0]["knobs"]["iters"]
    with pytest.raises(ValueError, match=r"missing \['iters'\]"):
        config.from_json(bad)
    bad = _data()
    bad["decoder"]["stages"][0]["knobs"]["iterz"] = 3
    with pytest.raises(ValueError, match=r"unknown \['iterz'\]"):
        config.from_json(bad)
    bad = _data()
    del bad["execution"]["stages"]["j1_t1"]["chunk_size"]
    with pytest.raises(ValueError, match="chunk_size"):
        config.from_json(bad)
    bad = _data()
    bad["decoder"]["loss_model"] = {"anc_location_priors": True}  # no such option
    with pytest.raises(ValueError, match=r"unknown \['anc_location_priors'\]"):
        config.from_json(bad)
    bad = _data()
    bad["note"] = "x"
    with pytest.raises(ValueError, match=r"unknown \['note'\]"):
        config.from_json(bad)


def test_the_execution_block_may_name_its_stages_in_any_order() -> None:
    """
    A sorted dump (as `provenance.json` is written) still loads as the same
    config; the decoder's stage list orders the stages.
    """
    good = _data()
    stages = good["execution"]["stages"]
    good["execution"]["stages"] = dict(reversed(list(stages.items())))
    assert config.from_json(good) == config.from_json(_data())
    bad = _data()
    bad["execution"]["stages"].pop(next(iter(stages)))
    with pytest.raises(ValueError, match="must name the decoder's stages"):
        config.from_json(bad)


def test_a_config_refuses_a_value_of_another_type() -> None:
    cases: list[tuple[tuple[str | int, ...], object, str]] = [
        (("decoder", "stages", 0, "knobs", "alpha_tau"), 4, "a float"),
        (("decoder", "stages", 0, "knobs", "iters"), 20.0, "an? int"),
        (("decoder", "stages", 0, "knobs", "remove_frozen"), 1, "a bool"),
        (("decoder", "stages", 0, "knobs", "iters"), True, "an? int"),
        (("decoder", "blend_alpha"), 1, "a float"),
        (
            ("decoder", "stages", 4, "knobs", "variants", 0),
            ["gc1", 0.8, 1000],
            "5 items",
        ),
        (("decoder", "stages", 4, "knobs", "variants", 0, 2), 1000.0, "an? int"),
    ]
    for path, value, msg in cases:
        bad = _data()
        node: Any = bad
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        with pytest.raises(TypeError, match=msg):
            config.from_json(bad)


def test_a_config_refuses_a_cascade_the_build_would_refuse() -> None:
    bad = _data()
    bad["decoder"]["stages"][1]["name"] = "J1_T1"
    with pytest.raises(ValueError, match="repeat"):
        config.from_json(bad)
    bad = _data()
    bad["decoder"]["stages"][0]["kind"] = "gpu_bpp"
    with pytest.raises(ValueError, match="kind"):
        config.from_json(bad)
    bad = _data()
    bad["decoder"]["stages"][0]["label"] = "TOO_LONG_LABEL"
    with pytest.raises(ValueError, match="label"):
        config.from_json(bad)
    bad = _data()
    bad["execution"]["devices"] = "tpu"
    with pytest.raises(ValueError, match="devices"):
        config.from_json(bad)
    cfg = local_configs.named("sandbox_joint_t1d")
    with pytest.raises(TypeError, match="knobs"):
        replace(cfg.decoder.stages[0], knobs=cfg.decoder.stages[2].knobs)


def test_the_identity_is_the_decoder_block_only() -> None:
    cfg = config.named("loss_reliable_first_2026_11")
    j1l = cfg.decoder.stage("J1L")
    faster = replace(
        cfg.execution,
        stages={
            **cfg.execution.stages,
            "J1L": replace(cfg.execution.stages["J1L"], chunk_size=7),
        },
    )
    assert config.digest(replace(cfg, execution=faster).decoder) == config.digest(
        cfg.decoder
    )
    stages = tuple(
        replace(s, knobs=replace(j1l.knobs, iters=21)) if s.name == "J1L" else s
        for s in cfg.decoder.stages
    )
    assert config.digest(replace(cfg.decoder, stages=stages)) != config.digest(
        cfg.decoder
    )
    assert len({config.digest(local_configs.named(n).decoder) for n in SHIPPED}) == len(
        SHIPPED
    )


def _toy_context(seed: int = 1, n_det: int = 12, n_mech: int = 30) -> DemContext:
    """A random lossless DEM, densities 0.2 (H) and 0.3 (L)."""
    import numpy as np
    import scipy.sparse as sp

    from alg_decoder.dem_tools.map_to_context import lossless_context

    rng = np.random.default_rng(seed)
    H = sp.csr_matrix((rng.random((n_det, n_mech)) < 0.2).astype(np.uint8))
    L = sp.csr_matrix((rng.random((1, n_mech)) < 0.3).astype(np.uint8))
    return lossless_context(H, L, np.full(n_mech, 1e-2))


def test_a_decoder_built_from_a_config_decodes_its_cpu_stages() -> None:
    """
    A lossless config's CPU stages decode a toy graph as their strategies do on
    one engine (mask policy, blend 0), each accept labeled by its stage.
    """
    import numpy as np

    from alg_decoder.cpu.engine import CpuEngine, LossPolicy
    from alg_decoder.decoder import Decoder
    from alg_decoder.stages.cpu import strategy

    ctx = _toy_context()
    cfg = local_configs.named("lossfree_items_2026_10_q3")
    cpu = replace(cfg, execution=replace(cfg.execution, devices="cpu"))
    ours = Decoder(cpu, ctx)
    assert ours.config is cpu
    stages = [s for s in cfg.decoder.stages if s.kind.startswith("cpu_")]
    engine = CpuEngine(
        ctx.H_csr,
        policy=LossPolicy("mask", None, None, None),
        stack=[strategy(s.knobs) for s in stages],
        L=ctx.L_csr,
    )
    from alg_decoder.loss.graph import factor_graph

    base = factor_graph(ctx).channel_llr_base
    engine.test_channel_llr = base  # type: ignore[attr-defined]
    det = np.random.default_rng(2).integers(0, 2, (64, ctx.num_detectors), np.uint8)
    a = ours.decode(det, project=False).result
    b = decode_batch(engine, det, n_threads=2)
    assert np.array_equal(a.corrections, b.preds)
    labels = {f"bp_p{k}": s.label for k, s in enumerate(stages)}
    assert a.accept_tier.tolist() == [labels.get(str(m), "none") for m in b.methods]
    assert len(set(a.accept_tier.tolist())) > 1, "the toy should spread its shots"


def test_a_decoder_takes_a_config() -> None:
    """
    A decoder takes a `config.Config`, not sparse stage specs. A DEM carries
    no loss model: its decoder applies the config's.
    """
    from alg_decoder.decoder import Decoder

    ctx = _toy_context()
    with pytest.raises(TypeError, match="config.Config"):
        Decoder([{"kind": "cpu_sweep", "name": "p0"}], ctx)  # type: ignore[arg-type]
    cfg = local_configs.named("lossfree_items_2026_10_q3")
    patched = replace(
        cfg,
        decoder=replace(cfg.decoder, loss_model=LossModel(correlation_patches=True)),
    )
    assert Decoder(patched, ctx).graph is not None
