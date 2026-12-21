"""`config.cut`: the config of a subset of a config's stages."""

from __future__ import annotations

import local_configs
import pytest

from alg_decoder import config


def test_cut_keeps_the_named_stages_in_cascade_order() -> None:
    # Arrange
    cfg = config.named("loss_reliable_first_2026_11")
    # Act
    sub = config.cut(cfg, ["BP_P1", "J1L"])
    # Assert
    assert [s.name for s in sub.decoder.stages] == ["J1L", "BP_P1"]
    assert set(sub.execution.stages) == {"J1L", "BP_P1"}
    assert sub.decoder.blend_alpha == cfg.decoder.blend_alpha
    assert sub.decoder.loss_model == cfg.decoder.loss_model


def test_cut_of_every_stage_is_the_config_and_keeps_its_digest() -> None:
    cfg = config.named("loss_reliable_first_2026_11")
    whole = config.cut(cfg, [s.name for s in cfg.decoder.stages])
    assert whole == cfg
    assert config.digest(whole) == config.digest(cfg)


def test_a_cut_round_trips_through_json() -> None:
    sub = config.cut(local_configs.named("lossfree_items_2026_10_q3"), ["T1N20L1"])
    assert config.loads(config.dumps(sub)) == sub


@pytest.mark.parametrize("names", [[], ["nope"], ["J1L", "J1L"]])
def test_cut_refuses_no_stage_an_unknown_one_or_a_repeat(names: list[str]) -> None:
    with pytest.raises(ValueError, match="cut"):
        config.cut(config.named("loss_reliable_first_2026_11"), names)
