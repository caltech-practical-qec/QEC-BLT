"""
The always-opposite comparison (`scripts.prior_mismatch.always_opposite`) on
hand-made blocks and tables: the cascade it decodes with, the shots of a block
as a block of their own, phi's column opened, and the pooled table.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from scripts.prior_mismatch import always_opposite, decode, oracle, points, score


def _args(stages):
    return argparse.Namespace(
        tag="t", basis="Z", per=0.002, config=decode.CONFIG, stages=stages
    )


@pytest.mark.parametrize("stages", [["all"], ["LP2of9_c80"]])
def test_the_decoder_is_the_cascade_the_records_are_named_by(stages, monkeypatch):
    from alg_decoder import config
    from scripts.prior_mismatch import oracle_arms

    monkeypatch.setattr(points, "load_context", lambda d: None)
    monkeypatch.setattr(decode, "ArmDecoder", lambda ctx, cascade: cascade)
    args = _args(stages)
    got = always_opposite._decoder(args)
    want = oracle_arms.cascade_cfg(args, oracle_arm=True)
    assert [s.name for s in got.decoder.stages] == [s.name for s in want.decoder.stages]
    assert config.digest(got.decoder) == config.digest(want.decoder)


def _block():
    """Three shots: locations 10 11 / 20 / 10 30, one shift each but the second."""
    return {
        "det": np.array([[1, 0], [0, 1], [1, 1]], np.uint8),
        "lost": np.array([[0], [1], [1]], np.uint8),
        "obs": np.array([[False], [True], [False]]),
        "loc_ptr": np.array([0, 2, 3, 5], np.int64),
        "locs": np.array([10, 11, 20, 10, 30], np.int64),
        "shift_ptr": np.array([0, 1, 1, 2], np.int64),
        "shift_cols": np.array([1, 2], np.int64),
        "shift_llr": np.array([1.5, 2.5]),
        "phantom_ptr": np.array([0, 0, 1, 1], np.int64),
        "phantom_cols": np.array([3], np.int64),
    }


def test_sub_block_keeps_each_shot_with_its_own_entries():
    blk = _block()
    sub = always_opposite.sub_block(blk, np.array([2, 0]))
    assert np.array_equal(sub["det"], blk["det"][[2, 0]])
    assert np.array_equal(sub["lost"], blk["lost"][[2, 0]])
    assert np.array_equal(sub["obs"], blk["obs"][[2, 0]])
    assert sub["loc_ptr"].tolist() == [0, 2, 4]
    assert sub["locs"].tolist() == [10, 30, 10, 11]
    assert sub["shift_ptr"].tolist() == [0, 1, 2]
    assert sub["shift_cols"].tolist() == [2, 1]
    assert sub["shift_llr"].tolist() == [2.5, 1.5]
    assert sub["phantom_ptr"].tolist() == [0, 0, 0]
    again = oracle.Block.load(sub).arrays()
    assert all(np.array_equal(again[k], sub[k]) for k in again)


def test_opener_opens_phi_only_on_the_shots_that_lose_its_atom():
    # atom 0 is lost at locations 10 and 11 (phi column 5), atom 1 at 20 (column 7)
    tab = {
        "locs": np.array([10, 11, 20], np.int64),
        "loc_wire": np.array([0, 0, 1], np.int64),
        "phi_col": np.array([5, 7], np.int64),
        "ao_llr": np.array([0.25, 0.75], np.float32),
    }
    n_pauli, big = 4, np.float32(30.0)
    sub = always_opposite.sub_block(_block(), np.arange(3))
    turn_on = always_opposite.opener([sub], tab, n_pauli)
    llr = turn_on(0, [0, 1, 2], np.full((3, 14), big, np.float32))
    want = np.full((3, 14), big, np.float32)
    want[0, n_pauli + 5] = 0.25  # locations 10 and 11: one atom, one column
    want[1, n_pauli + 7] = 0.75
    want[2, n_pauli + 5] = 0.25  # location 30 is not in the table
    assert np.array_equal(llr, want)
    # a row is the shot idx names, not the shot of its own number
    one = turn_on(0, [1], np.full((1, 14), big, np.float32))
    assert np.flatnonzero(one[0] != big).tolist() == [n_pauli + 7]


def _summary(shots, both, only_ao, only_b):
    arm = {"failures": both + only_ao, "only_arm": only_ao, "only_ref": only_b}
    ref = {"failures": both + only_b}
    return {
        "shots": shots,
        "block_numbers": "0-1",
        "selection": {"blocks": "all"},
        "arms": {
            always_opposite.AO: {s: arm for s in score.SCORINGS},
            "B": {s: ref for s in score.SCORINGS},
        },
    }


def test_pool_adds_the_points_counts_and_takes_the_ratio_of_the_sums(
    tmp_path, monkeypatch
):
    from scripts.prior_mismatch import oracle_arms

    monkeypatch.setattr(points, "ROOT", tmp_path / "runs")
    monkeypatch.setattr(always_opposite, "__file__", str(tmp_path / "m.py"))
    args = _args(["all"])
    for per, counts in ((0.002, (500, 3, 4, 1)), (0.003, (250, 20, 9, 5))):
        d = points.ROOT / "always_opposite" / "t" / points.tag("Z", per)
        (d / oracle_arms.cascade_of(args)).mkdir(parents=True)
        (d / oracle_arms.cascade_of(args) / "summary.json").write_text(
            json.dumps(_summary(*counts))
        )
    always_opposite.run_pool(args)
    table = json.loads((tmp_path / "data" / "always_opposite.json").read_text())
    assert [r["per"] for r in table["points"]] == [0.002, 0.003]
    pooled = table["pooled"]
    assert pooled["shots"] == 750
    for scoring in score.SCORINGS:
        c = pooled[scoring]
        assert (c["failures"], c["reference_failures"]) == (23 + 13, 23 + 6)
        assert (c["only_arm"], c["only_reference"]) == (13, 6)
        assert (c["ratio"], c["ratio_lo"], c["ratio_hi"]) == score.ratio_of_counts(
            23, 13, 6, 750
        )
