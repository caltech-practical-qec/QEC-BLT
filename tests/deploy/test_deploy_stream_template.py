"""
The shipped stream cascades and lossy stream datasets decode through the
stream template the window tests gate (`window_layouts.PAPER_STREAM_TEMPLATE`).

An alg decoder decodes every window through a short template of its family, and
nothing checks at run time that the template stands in for the stream.
"""

from __future__ import annotations

import pytest
from deploy_conf import CONF
from omegaconf import OmegaConf
from window_layouts import PAPER_STREAM_TEMPLATE as PAPER

#: The cascade entries that build an alg decoder, and so a template plan.
ALG_ENTRIES = ("deploy.build.alg_stages", "deploy.build.alg_block")


def _stream(group: str) -> list[str]:
    """The configs of `group` of shape stream."""
    return sorted(
        p.stem
        for p in (CONF / group).glob("*.yaml")
        if OmegaConf.load(p).shape == "stream"
    )


def _lossy(data: str) -> bool:
    """Whether data config `data` has atom loss (a loss rate above zero)."""
    noise = OmegaConf.load(CONF / "data" / f"{data}.yaml").noise
    return any(float(v) > 0 for k, v in noise.items() if k.startswith("p_loss"))


@pytest.mark.parametrize("cascade", _stream("cascade"))
def test_a_stream_cascade_decodes_at_the_gated_units_and_loss_models(
    cascade: str,
) -> None:
    from alg_decoder import config
    from alg_decoder.dem_tools.windows.plan import loss_model_options

    spec = OmegaConf.load(CONF / "cascade" / f"{cascade}.yaml")
    assert (spec.commit_units, spec.buffer_units) == (PAPER.commit, PAPER.buffer)
    for entry in spec.entries:
        if entry["_target_"] in ALG_ENTRIES:
            model = config.named(entry.config).decoder.loss_model.as_dict()
            assert tuple(sorted(loss_model_options(model))) in PAPER.loss_models


def test_the_stream_cascades_decode_under_every_gated_loss_model() -> None:
    """The gate's loss models are the ones the cascades decode under, no fewer."""
    from alg_decoder import config
    from alg_decoder.dem_tools.windows.plan import loss_model_options

    used = set()
    for cascade in _stream("cascade"):
        for entry in OmegaConf.load(CONF / "cascade" / f"{cascade}.yaml").entries:
            if entry["_target_"] in ALG_ENTRIES:
                model = config.named(entry.config).decoder.loss_model.as_dict()
                used.add(tuple(sorted(loss_model_options(model))))
    assert used == set(PAPER.loss_models)


@pytest.mark.parametrize("data", [d for d in _stream("data") if _lossy(d)])
def test_a_lossy_stream_dataset_is_of_the_gated_template_s_family(data: str) -> None:
    """
    A lossy stream dataset matches the template's code, circuit, basis and rounds.

    Every rate must be above zero: a zero rate drops its instructions and
    changes the circuit's shape.
    """
    spec = OmegaConf.load(CONF / "data" / f"{data}.yaml")
    noise = {k: float(v) for k, v in spec.noise.items()}
    params = spec.params
    assert spec.code == "gross_144_12_12"
    assert (params.circuit_type, params.tele_period) == ("onebit", 4)
    assert params.memory_basis in PAPER.bases
    assert params.num_rounds in (PAPER.rounds, *PAPER.stream_rounds)
    assert all(noise.values()), noise
