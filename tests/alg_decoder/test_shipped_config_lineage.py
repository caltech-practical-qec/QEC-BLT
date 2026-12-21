from __future__ import annotations


def test_the_tuned_cascade_is_the_nine_pass_relay_read_by_the_largest_group() -> None:
    # `named("tuned")`: 8 reads of one nine-pass relay by the largest group and
    # its single-pass stage, no CPU stage, so what no stage accepts is a
    # fallback's
    from alg_decoder import config

    assert config.TUNED == "loss_relay_vote_8ms_2026_11"
    dec = config.named("tuned").decoder
    assert dec == config.named("loss_relay_vote_8ms_2026_11").decoder
    assert len(dec.stages) == 9
    kinds = [s.kind for s in dec.stages]
    assert kinds == ["gpu_relay_largest"] * 8 + ["gpu_relay_agree"]
