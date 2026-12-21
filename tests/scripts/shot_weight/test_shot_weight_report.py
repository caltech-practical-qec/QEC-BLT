"""Shards and records on disk, and their reduction to the study's tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("numba")

from scripts.shot_weight import report, store, weight
from scripts.shot_weight.store import NONE, Record, Shard

LABELS = ["A", "B", "C"]


def _shard(root: Path, basis: str, lo: int, start: int, stop: int) -> Path:
    n = (stop - start) * weight.BIN
    name = store.shard_name(basis, lo, start, stop)
    rng = np.random.default_rng(start)
    path = root / "shots" / f"{name}.npz"
    Shard(
        det=rng.random((n, 13)) < 0.3,
        obs=np.zeros((n, 3), dtype=bool),
        pauli=sp.csr_matrix(rng.random((n, 29)) < 0.1),
        weight=np.tile(np.arange(lo, lo + weight.BIN), stop - start),
        drawn=np.full(n, lo + 7),
        meta={"name": name, "basis": basis, "weight_bin": lo, "rounds": [start, stop]},
    ).save(path)
    return path


def _record(
    root: Path, name: str, shard: Path, wrong: list[int], tier: list[str]
) -> None:
    n = len(tier)
    pred = np.zeros((n, 3), dtype=bool)
    pred[wrong, 0] = True
    Record(
        name,
        pred,
        pred.any(1),
        np.array(tier, dtype="U32"),
        np.full(n, -1, dtype=np.int32),
        np.ones(n, dtype=bool),
        {},
    ).save(root / "records" / name / shard.name)


def test_shard_and_record_round_trip(tmp_path: Path) -> None:
    path = _shard(tmp_path, "Z", 60, 0, 3)
    back = Shard.load(path)
    assert back.n == 3 * weight.BIN and back.det.shape == (back.n, 13)
    assert back.weight.tolist() == [60, 61, 62, 63, 64] * 3
    assert back.pauli.shape == (back.n, 29) and back.meta["n_mech"] == 29
    assert store.shard_rounds(path) == (0, 3)
    tier = ["A", NONE, "C"] * weight.BIN
    _record(tmp_path, "bp", path, [0, 4], tier)
    rec = Record.load(tmp_path / "records" / "bp" / path.name)
    assert rec.decoder == "bp" and rec.tier.tolist() == tier
    assert np.flatnonzero(rec.wrong).tolist() == [0, 4]
    assert rec.pred.shape == (back.n, 3)


def test_bin_shards_are_one_memorys_in_round_order(tmp_path: Path) -> None:
    later = _shard(tmp_path, "Z", 60, 4, 8)
    first = _shard(tmp_path, "Z", 60, 0, 4)
    other = _shard(tmp_path, "X", 60, 0, 4)
    _shard(tmp_path, "Z", 65, 0, 4)
    assert store.bin_shards(tmp_path, "Z", 60) == [first, later]
    assert store.bin_shards(tmp_path, "X", 60) == [other]


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rule at 2 rounds and 1 failure, so a few rows make a stopped bin."""
    monkeypatch.setattr(weight, "MIN_SHOTS", 2 * weight.BIN)
    monkeypatch.setattr(weight, "MIN_FAILURES", 1)


def _bin(root: Path, basis: str = "Z") -> None:
    """
    Two shards of 2 rounds; the ML is wrong on rows 3 and 12, so the rule
    stops at the first shard's 10 shots.
    """
    a, b = _shard(root, basis, 60, 0, 2), _shard(root, basis, 60, 2, 4)
    #          0    1    2    3    4     5    6    7     8    9
    tier_a = ["A", "A", "B", "B", "C", NONE, "A", "C", NONE, "B"]
    _record(root, "bp", a, [1, 4, 5], tier_a)  # row 5 was not accepted
    _record(root, "ml", a, [3], ["ml"] * 10)
    _record(root, "bp", b, [], ["A"] * 10)
    _record(root, "ml", b, [2], ["ml"] * 10)


def test_cuts_are_read_off_the_one_record(tmp_path: Path, small: None) -> None:
    _bin(tmp_path)
    b = report.load_bin(tmp_path, "Z", 60, LABELS)
    assert b is not None
    assert (b.shots, b.stop, b.num_stages) == (10, "shots", 3)
    assert b.stage.tolist() == [0, 0, 1, 1, 2, -1, 0, 2, -1, 1]
    # no stage kept: every shot is unaccepted, and with the ML behind it the ML's
    assert b.alone(0).all()
    assert np.flatnonzero(b.then_ml(0)).tolist() == [3]
    # the first stage: its wrong accept (row 1) and everything it left
    assert np.flatnonzero(~b.alone(1)).tolist() == [0, 6]
    assert np.flatnonzero(b.then_ml(1)).tolist() == [1, 3]
    # two stages: row 3 is now the cascade's (right), no longer the ML's (wrong)
    assert np.flatnonzero(b.then_ml(2)).tolist() == [1]
    # all three: the wrong accepts 1 and 4, and alone also the unaccepted 5, 8
    assert np.flatnonzero(b.then_ml(3)).tolist() == [1, 4]
    assert np.flatnonzero(b.alone(3)).tolist() == [1, 4, 5, 8]


def test_rows(tmp_path: Path, small: None) -> None:
    _bin(tmp_path)
    table = report.table(tmp_path, "Z", LABELS)
    assert [b.lo for b in table] == [60]
    (row,) = report.bin_rows("Z", table)
    assert (row["memory"], row["bin"], row["shots"]) == ("Z", 60, 10)
    assert (row["ml_n"], row["bp_n"], row["bp_ml_n"]) == (1, 4, 2)
    assert (row["wrong_accepts"], row["unaccepted"]) == (2, 2)
    assert (row["only_ml"], row["only_bp"]) == (1, 4)
    assert row["ml_lo"] < row["ml_rate"] == 0.1 < row["ml_hi"]
    rows = report.stage_rows("Z", table, ["sa", "sb", "sc"])
    assert [r["k"] for r in rows] == [0, 1, 2, 3]
    assert [r["stage"] for r in rows] == ["", "sa", "sb", "sc"]
    assert [r["alone_n"] for r in rows] == [10, 8, 5, 4]
    assert [r["then_ml_n"] for r in rows] == [1, 2, 1, 2]
    assert [r["accepts"] for r in rows] == [0, 3, 3, 2]
    assert [r["wrong_accepts"] for r in rows] == [0, 1, 0, 1]


def test_a_bin_counts_the_shards_both_decoders_recorded(tmp_path: Path) -> None:
    a, b = _shard(tmp_path, "Z", 60, 0, 2), _shard(tmp_path, "Z", 60, 2, 4)
    assert report.load_bin(tmp_path, "Z", 60, LABELS) is None
    for path in (a, b):
        _record(tmp_path, "ml", path, [], ["ml"] * 10)
    _record(tmp_path, "bp", a, [], ["A"] * 10)
    got = report.load_bin(tmp_path, "Z", 60, LABELS)
    assert got is not None and (got.shots, got.stop) == (10, None)


def test_a_stage_the_cascade_lacks_is_refused(tmp_path: Path) -> None:
    a = _shard(tmp_path, "Z", 60, 0, 2)
    _record(tmp_path, "ml", a, [], ["ml"] * 10)
    _record(tmp_path, "bp", a, [], ["Q"] * 10)
    with pytest.raises(ValueError, match="'Q'"):
        report.load_bin(tmp_path, "Z", 60, LABELS)


def test_pooling_adds_the_memories_shots(tmp_path: Path, small: None) -> None:
    _bin(tmp_path, "Z")
    _bin(tmp_path, "X")
    tables = [report.table(tmp_path, b, LABELS) for b in ("Z", "X")]
    (both,) = report.pooled(tables)
    assert (both.shots, both.stop) == (20, "shots")
    assert int(both.ml_wrong.sum()) == 2 and int(both.alone(3).sum()) == 8
