"""The paired tables of the message-quantization study (`scripts/bp_quantization`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.bp_quantization import score, shots, tables

LABELS = ["A", "B"]
FORMAT = "4-bit messages of step 1 (to +-7), 8-bit posteriors"
NONE = shots.NONE


def _block(
    point: Path,
    name: str,
    ml_wrong: list[int],
    arm: tuple[list[str], list[int]] | None,
    ref: tuple[list[str], list[int]],
    quant: str | None = FORMAT,
) -> None:
    """Write a block of four shots whose truth is 0, its ML and decode records."""
    n = 4
    np.savez(point / name, obs=np.zeros((n, 1), dtype=bool))
    ml = np.zeros((n, 1), dtype=bool)
    ml[ml_wrong] = True
    (point / "ml").mkdir(exist_ok=True)
    np.savez(point / "ml" / name, pred=ml)
    for label, record, meta in (("fixed", arm, quant), ("float", ref, None)):
        if record is None:
            continue
        tier, wrong = record
        pred = np.zeros((n, 1), dtype=bool)
        pred[wrong] = True
        folder = shots.record_dir(point, label)
        folder.mkdir(parents=True, exist_ok=True)
        extra = {} if meta is None else {"meta": np.array(json.dumps({"quant": meta}))}
        np.savez(folder / name, pred=pred, tier=np.array(tier), **extra)


def _two_blocks(folder: Path) -> Path:
    """
    Two blocks. Block 0: the fixed-point decode accepts shot 1 wrongly and
    leaves shots 2 and 3 to the ML decoder, which is wrong on 3; float leaves
    3. Block 1: float accepts shot 0 wrongly and leaves shot 3, which the ML
    decoder gets right.
    """
    _block(
        folder,
        "block_00000.npz",
        ml_wrong=[3],
        arm=(["A", "A", NONE, NONE], [1]),
        ref=(["A", "B", "B", NONE], []),
    )
    _block(
        folder,
        "block_00001.npz",
        ml_wrong=[],
        arm=(["A", "B", "B", "B"], []),
        ref=(["A", "A", "A", NONE], [0]),
    )
    return folder


@pytest.fixture
def point(tmp_path: Path) -> Path:
    """`_two_blocks` in a point of its own."""
    return _two_blocks(tmp_path)


def test_exact_p_is_the_two_sided_sign_test() -> None:
    assert score.exact_p(0, 0) == 1.0
    assert score.exact_p(10, 9) == 1.0
    assert score.exact_p(35, 8) == pytest.approx(4.19e-5, rel=1e-2)
    assert score.exact_p(8, 35) == score.exact_p(35, 8)


def test_paired_ratio_is_the_ratio_of_failures_with_an_interval_around_it() -> None:
    assert score.paired_ratio(0, 3, 0, 100) is None  # the reference never fails
    value, low, high = score.paired_ratio(13, 35, 8, 20_000)
    assert value == pytest.approx(48 / 21)
    assert low < value < high
    assert score.paired_ratio(13, 35, 8, 20_000) == (value, low, high)  # a fixed seed
    # shots both fail narrow the interval: they move both counts together
    _, low_shared, high_shared = score.paired_ratio(113, 35, 8, 20_000)
    assert high_shared / low_shared < high / low


def test_score_point_pairs_the_two_decodes_shot_by_shot(point: Path) -> None:
    t = score.score_point(point, "fixed", "float", LABELS, None)
    assert t is not None
    counts = {k: t[k] for k in ("blocks", "shots", "both", "only_arm", "only_ref")}
    assert counts == {"blocks": 2, "shots": 8, "both": 1, "only_arm": 1, "only_ref": 1}
    assert (t["wrong_only_arm"], t["wrong_only_ref"]) == (1, 1)
    assert t["arm"] == {
        "right": 5, "wrong": 1, "unaccepted": 2, "failed": 2, "by_read": [3, 3, 2],
    }  # fmt: skip
    assert t["ref"] == {
        "right": 5, "wrong": 1, "unaccepted": 2, "failed": 2, "by_read": [4, 2, 2],
    }  # fmt: skip

    done = score.finish(t)
    assert done["p"] == 1.0
    assert done["ratio"]["value"] == 1.0
    assert done["arm"]["accepted_by_read"] == [3 / 8, 6 / 8]
    assert done["ref"]["accepted_by_read"] == [4 / 8, 6 / 8]


def test_score_point_counts_the_first_blocks_when_asked(point: Path) -> None:
    first = score.score_point(point, "fixed", "float", LABELS, 1)
    assert (first["blocks"], first["shots"], first["only_arm"]) == (1, 4, 1)


@pytest.mark.parametrize("label", ["fixed", "float"])
def test_score_refuses_a_decode_that_lacks_a_block(point: Path, label: str) -> None:
    # a partial run, the arm's or the float decode's, is not scored as whole
    (shots.record_dir(point, label) / "block_00001.npz").unlink()
    with pytest.raises(ValueError, match=f"knob_{label} at .* lacks 1 of 2 blocks"):
        score.score_point(point, "fixed", "float", LABELS, None)
    with pytest.raises(ValueError, match="block_00001$"):
        score.check_complete([point], ["float", "fixed"], None)
    # unless the blocks scored are named: each point's first one
    score.check_complete([point], ["float", "fixed"], 1)
    assert score.score_point(point, "fixed", "float", LABELS, 1)["blocks"] == 1


def _mask_ml(point: Path, name: str, decoded: list[bool]) -> None:
    """Mask a block's ML file as `oracle_arms ml --ml-unaccepted` writes it."""
    with np.load(point / "ml" / name) as z:
        pred = z["pred"]
    np.savez(point / "ml" / name, pred=pred, decoded=np.array(decoded))


def test_score_refuses_an_ml_file_that_did_not_decode_a_shot_left_to_it(
    point: Path,
) -> None:
    # block 0: the arm leaves shots 2 and 3 unaccepted, float leaves 3
    whole = score.score_point(point, "fixed", "float", LABELS, None)
    _mask_ml(point, "block_00000.npz", [False, True, True, True])
    # shot 0 is accepted by both: its ML answer is not read
    assert score.score_point(point, "fixed", "float", LABELS, None) == whole
    _mask_ml(point, "block_00000.npz", [True, True, False, True])
    with pytest.raises(ValueError, match=r"ml/block_00000.npz did not decode 1 shot"):
        score.score_point(point, "fixed", "float", LABELS, None)


def test_score_refuses_an_absent_decode_and_a_point_without_blocks(
    point: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="knob_absent .* block_00000 to block_00001"):
        score.score_point(point, "absent", "float", LABELS, None)
    with pytest.raises(ValueError, match="no blocks"):
        score.check_complete([tmp_path / "no_such_point"], ["float"], None)


def test_score_main_refuses_a_partial_arm_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    where = shots.point_dir(run, "Z", 0.0025)
    where.mkdir(parents=True)
    _two_blocks(where)
    (shots.record_dir(where, "fixed") / "block_00001.npz").unlink()
    out = tmp_path / "out.json"
    monkeypatch.setattr(score.variant, "labels", lambda name: LABELS)
    argv = ["score", "--shots", str(run), "--float", "float", "--arms", "fixed"]
    argv += ["--per", "0.0025", "--basis", "Z", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="knob_fixed .* lacks 1 of 2 blocks"):
        score.main()
    assert not out.exists()
    # the blocks named: scored, and the JSON says which
    monkeypatch.setattr("sys.argv", [*argv, "--first", "1"])
    score.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["blocks"] == "each point's first 1 blocks only (p = 0.25%; Z memory)"
    assert result["arms"]["fixed"]["all"]["blocks"] == 1
    assert tables.blocks(result).startswith("*Blocks scored: each point's first 1")


def test_score_main_pairs_each_arm_with_its_own_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    where = shots.point_dir(run, "Z", 0.0025)
    where.mkdir(parents=True)
    _two_blocks(where)
    out = tmp_path / "out.json"
    monkeypatch.setattr(score.variant, "labels", lambda name: LABELS)
    argv = ["score", "--shots", str(run), "--per", "0.0025", "--basis", "Z"]
    monkeypatch.setattr(
        "sys.argv", [*argv, "--float", "float", "fixed", "--arms", "fixed"]
    )
    with pytest.raises(SystemExit, match="one --float label, or one per arm"):
        score.main()
    pairs = ["--float", "float", "fixed", "--arms", "fixed", "float", "--out", str(out)]
    monkeypatch.setattr("sys.argv", [*argv, *pairs])
    score.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["float"] == {"fixed": "float", "float": "fixed"}
    assert set(result["made_by"]) == {"fixed", "float"}
    one, other = result["arms"]["fixed"]["all"], result["arms"]["float"]["all"]
    assert (one["only_arm"], one["only_ref"]) == (1, 1)
    assert one["arm"] == other["ref"] and one["ref"] == other["arm"]


def _record(folder: Path, name: str, meta: dict[str, object] | None) -> None:
    """Write a decode record of four shots with `meta` (none: no meta)."""
    folder.mkdir(parents=True, exist_ok=True)
    extra = {} if meta is None else {"meta": np.array(json.dumps(meta))}
    pred = np.zeros((4, 1), bool)
    np.savez(folder / name, pred=pred, tier=np.array(["A"] * 4), **extra)


MADE = {"commit": "a" * 40, "dirty": False, "decoder_digest": "d" * 64}


def test_check_identity_takes_one_writer_or_none_named(tmp_path: Path) -> None:
    for i in range(2):
        np.savez(tmp_path / f"block_0000{i}.npz", obs=np.zeros((4, 1), bool))
        _record(shots.record_dir(tmp_path, "new"), f"block_0000{i}.npz", MADE)
        _record(shots.record_dir(tmp_path, "old"), f"block_0000{i}.npz", None)
    assert score.check_identity([tmp_path], "new", None) == MADE
    # records from before the identity was kept: all without it is accepted
    assert score.check_identity([tmp_path], "old", None) == dict.fromkeys(MADE)


@pytest.mark.parametrize(
    "other",
    [
        {**MADE, "commit": "b" * 40},
        {**MADE, "dirty": True},
        {**MADE, "decoder_digest": "e" * 64},
        {"decoder_digest": "d" * 64},  # a record naming the digest only
        None,  # a record without meta
    ],
)
def test_check_identity_refuses_a_mix_naming_the_records(
    tmp_path: Path, other: dict[str, object] | None
) -> None:
    folder = shots.record_dir(tmp_path, "arm")
    for i in range(3):
        np.savez(tmp_path / f"block_0000{i}.npz", obs=np.zeros((4, 1), bool))
        _record(folder, f"block_0000{i}.npz", MADE if i < 2 else other)
    with pytest.raises(ValueError, match="more than one") as refused:
        score.check_identity([tmp_path], "arm", None)
    said = str(refused.value)
    assert "block_00000 to block_00001" in said and "block_00002" in said
    # the scored blocks only: the first two are one writer's
    assert score.check_identity([tmp_path], "arm", 2) == MADE


def test_name_blocks_gives_runs_of_consecutive_blocks() -> None:
    names = [f"block_{i:05d}.npz" for i in (7, 0, 1, 2, 5)] + ["other.npz"]
    said = shots.name_blocks(names)
    assert said == "block_00000 to block_00002, block_00005, block_00007, other.npz"


def test_add_sums_two_points(point: Path) -> None:
    t = score.score_point(point, "fixed", "float", LABELS, None)
    assert t is not None
    assert score.add(None, t) == t
    twice = score.add(t, t)
    assert (twice["shots"], twice["both"]) == (16, 2)
    assert twice["arm"]["by_read"] == [6, 6, 4]
    assert t["arm"]["by_read"] == [3, 3, 2]  # the addends are left as they were


def test_arm_format_reads_the_records_and_refuses_two_formats(tmp_path: Path) -> None:
    one, other = tmp_path / "one", tmp_path / "other"
    for folder, quant in ((one, FORMAT), (other, "8-bit messages")):
        folder.mkdir()
        _block(folder, "block_00000.npz", [], (["A"] * 4, []), (["A"] * 4, []), quant)
    assert score.arm_format([one], "fixed") == FORMAT
    assert score.arm_format([one, tmp_path / "no_such_point"], "fixed") == FORMAT
    assert score.arm_format([one], "float") is None  # the float records name none
    assert score.arm_format([tmp_path / "no_such_point"], "fixed") is None
    with pytest.raises(ValueError, match="several formats"):
        score.arm_format([one, other], "fixed")


def test_tables_write_a_row_per_rate_and_float_once(point: Path) -> None:
    t = score.score_point(point, "fixed", "float", LABELS, None)
    assert t is not None
    done = score.finish(t)
    result = {
        "labels": LABELS,
        "arms": {"fixed": {"0.0025 Z": done, "0.0025": done, "all": done}},
    }
    failed = tables.failures(result).splitlines()
    assert len(failed) == 4  # the head, the rate, all rates
    assert failed[2].startswith("| `fixed` | 0.25% | 8 | 2 | 2 | 1 / 1 |")
    reads = tables.accepted(result).splitlines()
    assert [row.split(" | ")[1] for row in reads[2:]] == ["float", "`fixed`"]
    assert reads[3].endswith("| 37.50% | 75.00% |")


def test_skip_tuning_leaves_out_the_tuning_blocks_at_their_rate_only(
    tmp_path: Path,
) -> None:
    per, tuned = score.TUNING
    for p in (per, 0.002):
        for i in range(tuned + 3):
            (tmp_path / shots.point_name("Z", p)).mkdir(exist_ok=True)
            (tmp_path / shots.point_name("Z", p) / f"block_{i:05d}.npz").touch()
    at_tuning = tmp_path / shots.point_name("Z", per)
    other = tmp_path / shots.point_name("Z", 0.002)
    assert len(score.scored_blocks(at_tuning, None)) == tuned + 3
    assert score.scored_blocks(at_tuning, None, skip_tuning=True) == [
        f"block_{i:05d}.npz" for i in range(tuned, tuned + 3)
    ]
    assert len(score.scored_blocks(other, None, skip_tuning=True)) == tuned + 3
    assert "less the first 40" in score.block_set(None, [per], ["Z"], skip_tuning=True)
    assert "less" not in score.block_set(None, [0.002], ["Z"], skip_tuning=True)
