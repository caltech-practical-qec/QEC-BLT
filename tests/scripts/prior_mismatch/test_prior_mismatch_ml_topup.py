"""
`oracle_arms ml --ml-unaccepted` on hand-made records, the fallback faked: a
block answered for some arms is topped up with the shots another arm adds
(one of the point's, or records elsewhere: `--ml-records`), the answers it has
stay, and a top-up under other settings stops.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from scripts.prior_mismatch import decode, fallback, oracle_arms, points

#: Six shots; per arm the shots it leaves unaccepted.
UNACCEPTED = {"E": {1, 2}, "Eall": {2, 4}, "A": {5}}


class FakeFallback:
    """Answers a shot with the parity of its first detector; counts loads and calls."""

    name = "fake"
    loads = 0
    calls: list[list[int]] = []

    def __init__(self, basis, per, width=512, compile_mode="config"):
        self.width, self.compile_mode = width, compile_mode
        FakeFallback.loads += 1

    def decode(self, det, lost):
        FakeFallback.calls.append(det[:, 0].tolist())
        return (det[:, :1] % 2).astype(bool), np.ones(len(det), bool)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(points, "ROOT", tmp_path)
    monkeypatch.setattr(fallback, "Fallback", FakeFallback)
    monkeypatch.setattr(points, "load_context", lambda d: None)
    monkeypatch.setattr(decode, "inputs", lambda ctx, blk: (blk["det"], blk["lost"]))
    FakeFallback.calls, FakeFallback.loads = [], 0
    args = argparse.Namespace(
        tag="t", basis="X", per=0.002, config=decode.CONFIG, stages=["all"],
        ml_unaccepted=None, ml_records=None, ml_read=None, ml_width=512,
        ml_compile="config",
    )  # fmt: skip
    point = oracle_arms.root(args)
    point.mkdir(parents=True)
    det = np.arange(6)[:, None] + 10
    obs = np.zeros((6, 1), bool)
    np.savez(point / "block_00000.npz", det=det, lost=det * 0, obs=obs)
    for arm, none in UNACCEPTED.items():
        d = oracle_arms.arms_root(args) / f"arm_{arm}"
        d.mkdir(parents=True)
        tier = np.where(np.isin(np.arange(6), list(none)), decode.NONE, "stage")
        np.savez(d / "block_00000.npz", tier=tier.astype("U32"))

    def ml(*arms, width=512, records=None):
        args.ml_unaccepted, args.ml_width = list(arms) or None, width
        args.ml_records = records
        oracle_arms.run_ml(args)
        with np.load(point / "ml" / "block_00000.npz") as f:
            return {k: f[k] for k in f.files}

    return ml


def test_a_block_is_topped_up_with_the_shots_a_new_arm_adds(run):
    first = run("E")
    assert set(np.flatnonzero(first["decoded"])) == {1, 2}
    assert FakeFallback.calls == [[11, 12]]
    second = run("Eall")
    assert set(np.flatnonzero(second["decoded"])) == {1, 2, 4}
    assert FakeFallback.calls[-1] == [14]  # shot 2 is answered already
    assert np.array_equal(second["pred"][[1, 2]], first["pred"][[1, 2]])
    assert second["pred"][4, 0] == bool(14 % 2) and second["sure"][4]
    run("E", "Eall")  # nothing new: the model is not even loaded
    assert len(FakeFallback.calls) == 2 and FakeFallback.loads == 2


def test_a_top_up_needs_the_settings_the_block_was_answered_with(run):
    run("E")
    with pytest.raises(SystemExit, match="same settings"):
        run("A", width=256)


def test_records_elsewhere_are_topped_up_as_an_arm_of_the_point(run, tmp_path):
    # an arm another study decoded on the point's blocks (always_opposite's AO)
    other = tmp_path / "elsewhere" / "arm_AO"
    other.mkdir(parents=True)
    tier = np.where(np.isin(np.arange(6), [2, 3]), decode.NONE, "stage")
    np.savez(other / "block_00000.npz", tier=tier.astype("U32"))
    run("E")
    got = run(records=[str(other)])
    assert set(np.flatnonzero(got["decoded"])) == {1, 2, 3}
    assert FakeFallback.calls[-1] == [13]


def test_always_opposite_ml_tops_up_the_shots_its_arm_leaves(monkeypatch):
    from scripts.prior_mismatch import always_opposite

    seen = []
    monkeypatch.setattr(oracle_arms, "run_ml", seen.append)
    args = argparse.Namespace(
        tag="t", basis="Z", per=0.002, config=decode.CONFIG, stages=["all"]
    )
    always_opposite.run_ml(args)
    (got,) = seen
    arms = always_opposite.ao_root(args) / oracle_arms.cascade_of(args)
    assert got.ml_records == [arms / "arm_AO"] and not got.ml_unaccepted
    assert (got.tag, got.basis, got.per) == ("t", "Z", 0.002)
    assert (got.ml_width, got.ml_compile) == (fallback.WIDTH, "config")
