"""
The sub-layer order test's scoring (`order_score`, `order_tables`) on
hand-made records, and what its decode writes and refuses (`order_decode`).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from alg_decoder import config
from scripts.fpga_estimates import order_decode, order_score, order_shots, order_tables
from scripts.fpga_estimates import order_variant as variant

PER = 0.0025
NONE = order_shots.NONE
DIGESTS = {x: config.digest(variant.cascade(x).decoder) for x in variant.ARMS}
#: four shots whose truth is 0: each arm's accepting reads and its wrong shots
TIERS: dict[str, tuple[list[str], list[int]]] = {
    "A": (["c20", "c80", "c480", NONE], [1]),
    "B": (["c20", "c40", "c960", "c80"], []),
    "C": (["c40", NONE, NONE, "c3860"], [3]),
    "D": ([NONE, NONE, NONE, NONE], []),
}
READS = [20, 40, 80, 240, 480, 960, 1920, 3860]


def _write(
    shots: Path,
    records: Path,
    basis: str,
    name: str,
    meta: dict[str, Any] | None = None,
) -> None:
    """Write one block of `TIERS`' four shots and every arm's record of it."""
    point = order_shots.point_dir(shots, basis, PER)
    point.mkdir(parents=True, exist_ok=True)
    np.savez(point / name, obs=np.zeros((4, 1), dtype=bool))
    for x, (tier, wrong) in TIERS.items():
        pred = np.zeros((4, 1), dtype=bool)
        pred[wrong] = True
        m = {"commit": "c0ffee", "dirty": False, "decoder_digest": DIGESTS[x]}
        if meta is not None and x == "C":
            m.update(meta)
        order_decode.write_record(
            order_shots.record_dir(records, variant.ARMS[x].folder, point),
            name,
            m,
            {"pred": pred, "tier": np.array(tier)},
        )


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, Path]:
    """One block a memory at one rate, every arm recorded."""
    shots, records = tmp_path / "shots", tmp_path / "records"
    for basis in ("X", "Z"):
        _write(shots, records, basis, "block_00000.npz")
    return shots, records


def test_exact_p_is_the_two_sided_sign_test() -> None:
    assert order_score.exact_p(0, 0) == 1.0
    assert order_score.exact_p(10, 9) == 1.0
    assert order_score.exact_p(35, 8) == pytest.approx(4.19e-5, rel=1e-2)
    assert order_score.exact_p(8, 35) == order_score.exact_p(35, 8)


def test_the_paired_difference_and_ratio_with_their_intervals() -> None:
    value, low, high = order_score.paired_diff(900, 30, 10, 1000)
    assert value == pytest.approx(0.02)
    assert low < value < high and low > 0  # 30 against 10 discordant shots
    _, low0, high0 = order_score.paired_diff(900, 10, 10, 1000)
    assert low0 < 0 < high0
    assert order_score.paired_ratio(0, 3, 0, 100) is None  # A counts nothing
    r, rlo, rhi = order_score.paired_ratio(13, 35, 8, 20_000)  # type: ignore[misc]
    assert r == pytest.approx(48 / 21) and rlo < r < rhi


def test_read_index_refuses_a_label_that_is_no_read() -> None:
    labels = ["c20", "c40"]
    got = order_shots.read_index(np.array(["c40", NONE, "c20"]), labels)
    assert got.tolist() == [1, 2, 0]
    with pytest.raises(ValueError, match="c80"):
        order_shots.read_index(np.array(["c80"]), labels)


def test_score_counts_each_arm_and_pairs_it_with_a(run: tuple[Path, Path]) -> None:
    shots, records = run
    result = order_score.score(shots, records, [PER], ["X", "Z"])
    assert result["reads"] == READS
    assert set(result["rows"]) == {f"{PER:g} X", f"{PER:g} Z", f"{PER:g}", "all"}
    one, pooled = result["rows"][f"{PER:g} Z"], result["rows"]["all"]
    assert (one["shots"], pooled["shots"], pooled["blocks"]) == (4, 8, 2)
    a = one["arms"]["A"]
    assert a["accepted_by_read"] == [0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75]
    assert (a["unaccepted"], a["wrong"]) == (1, 1)
    assert a["wrong_by_read"] == [0, 0, 1, 1, 1, 1, 1, 1]
    assert pooled["arms"]["A"]["accepted_by_read"] == a["accepted_by_read"]
    assert pooled["arms"]["A"]["wrong"] == 2
    b = one["against"]["B"]["accepted"]
    counts = [(c["both"], c["only_arm"], c["only_ref"]) for c in b]
    assert counts == [(1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 1, 0), (2, 1, 1),
                      (3, 1, 0), (3, 1, 0), (3, 1, 0)]  # fmt: skip
    assert b[4]["read"] == 480 and b[4]["diff"]["value"] == 0.0
    c_wrong = one["against"]["C"]["wrong"][-1]
    assert (c_wrong["both"], c_wrong["only_arm"], c_wrong["only_ref"]) == (0, 1, 1)
    assert c_wrong["ratio"]["value"] == 1.0
    assert one["against"]["B"]["wrong"][-1]["ratio"]["value"] == 0.0
    d = pooled["against"]["D"]["accepted"][-1]
    assert (d["both"], d["only_arm"], d["only_ref"]) == (0, 0, 6)
    assert result["arms"]["C"]["made_by"]["decoder_digest"] == DIGESTS["C"]
    assert result["paper_p"] == [0.005]


def test_the_tables_say_the_rates_as_the_papers_p(run: tuple[Path, Path]) -> None:
    shots, records = run
    text = order_tables.markdown(order_score.score(shots, records, [PER], ["X", "Z"]))
    assert "| 0.5% | A shipped | 8 | 25.00 | 25.00 | 50.00 |" in text
    assert "| all | D time_slices | 8 | 0.00 |" in text
    assert "by 80: only arm / only A" in text and "by 480: only arm / only A" in text
    assert "| 0.5% | C fixed | 2 / 2 | 2 / 2 | 1 | 1.00 (" in text
    assert "A at `c0ffee` (`src/` clean" in text


def test_score_refuses_a_missing_block(run: tuple[Path, Path]) -> None:
    shots, records = run
    point = order_shots.point_dir(shots, "Z", PER)
    (order_shots.record_dir(records, "C_fixed", point) / "block_00000.npz").unlink()
    with pytest.raises(ValueError, match="C_fixed at .* lacks 1 of 1"):
        order_score.score(shots, records, [PER], ["X", "Z"])
    order_score.score(shots, records, [PER], ["X"])  # the X memory alone is whole


def test_score_takes_a_subset_of_the_arms_with_a(run: tuple[Path, Path]) -> None:
    shots, records = run
    every = order_score.score(shots, records, [PER], ["X", "Z"])
    for basis in ("X", "Z"):
        point = order_shots.point_dir(shots, basis, PER)
        folder = order_shots.record_dir(records, "D_time_slices", point)
        (folder / "block_00000.npz").unlink()
    with pytest.raises(ValueError, match="D_time_slices at .* lacks 1 of 1"):
        order_score.score(shots, records, [PER], ["X", "Z"])
    result = order_score.score(
        shots, records, [PER], ["X", "Z"], arms=["redraw", "A", "C", "B"]
    )
    assert list(result["arms"]) == ["A", "B", "C"]
    assert set(result["rows"]["all"]["against"]) == {"B", "C"}
    for x in ("A", "B", "C"):
        assert result["rows"]["all"]["arms"][x] == every["rows"]["all"]["arms"][x]
    assert result["rows"]["all"]["against"]["C"] == every["rows"]["all"]["against"]["C"]
    with pytest.raises(ValueError, match="must include A"):
        order_score.score(shots, records, [PER], ["X", "Z"], arms=["B", "C"])
    with pytest.raises(ValueError, match="no arm 'E'"):
        order_score.score(shots, records, [PER], ["X", "Z"], arms=["A", "E"])


def test_score_refuses_records_of_two_writers(run: tuple[Path, Path]) -> None:
    shots, records = run
    _write(shots, records, "Z", "block_00001.npz", meta={"commit": "beef"})
    with pytest.raises(ValueError, match="C_fixed's records name more than one"):
        order_score.score(shots, records, [PER], ["Z"])
    order_score.score(shots, records, [PER], ["Z"], first=1)  # the first block alone


def test_score_refuses_records_of_another_decoder(tmp_path: Path) -> None:
    shots, records = tmp_path / "shots", tmp_path / "records"
    _write(shots, records, "Z", "block_00000.npz", meta={"decoder_digest": "0" * 64})
    with pytest.raises(ValueError, match="C_fixed's records name digest 0000"):
        order_score.score(shots, records, [PER], ["Z"])


def test_a_record_names_its_writer_and_others_finds_another(tmp_path: Path) -> None:
    folder = tmp_path / "A_shipped" / "point"
    meta = {"commit": "abc", "dirty": False, "decoder_digest": "d"}
    rec = {"pred": np.zeros((2, 1), dtype=bool), "tier": np.array(["c20", NONE])}
    order_decode.write_record(folder, "block_00000.npz", meta, rec)
    pred, tier = order_shots.load_record(folder / "block_00000.npz")
    assert tier.tolist() == ["c20", NONE] and not pred.any()
    assert not list(folder.glob("*.part"))
    mine = order_shots.identity(meta)
    assert order_decode.others([folder], mine) == []
    said = order_decode.others([folder], ("abc", True, "d"))
    assert said == ["point block_00000"]


def test_records_may_not_go_inside_the_shots(tmp_path: Path) -> None:
    assert order_decode.inside(tmp_path / "runs" / "x", tmp_path / "runs")
    assert order_decode.inside(tmp_path / "runs", tmp_path / "runs")
    assert not order_decode.inside(tmp_path / "records", tmp_path / "runs")


def test_decode_shots_keeps_the_shots_order_across_calls() -> None:
    def decode(det: Any, lost: Any, project: bool) -> Any:
        assert project
        tier = np.where(det[:, 0] == 1, "c20", NONE)
        return SimpleNamespace(obs=det[:, :1], result=SimpleNamespace(accept_tier=tier))

    det = np.array([[1], [0], [1], [1], [0]], dtype=np.uint8)
    got = order_decode.decode_shots(
        SimpleNamespace(decode=decode), det, np.zeros((5, 1), bool), batch=2
    )
    assert got["tier"].tolist() == ["c20", NONE, "c20", "c20", NONE]
    assert got["pred"][:, 0].tolist() == [True, False, True, True, False]


def test_decoder_tree_names_the_commit_and_whether_src_changed(tmp_path: Path) -> None:
    top = tmp_path / "tree"
    (top / "src").mkdir(parents=True)
    module = top / "src" / "mod.py"
    module.write_text("x = 1\n")

    def git(*args: str) -> str:
        who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        done = subprocess.run(
            ["git", "-C", str(top), *who, *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    head = git("rev-parse", "HEAD")
    assert order_decode.decoder_tree(module) == {"commit": head, "dirty": False}
    (top / "notes.txt").write_text("outside src/\n")
    assert order_decode.decoder_tree(module)["dirty"] is False
    module.write_text("x = 2\n")
    assert order_decode.decoder_tree(module) == {"commit": head, "dirty": True}


def test_the_json_round_trips(run: tuple[Path, Path], tmp_path: Path) -> None:
    shots, records = run
    result = order_score.score(shots, records, [PER], ["Z"])
    again = json.loads(json.dumps(result))
    assert order_tables.markdown(again) == order_tables.markdown(result)


OUT = Path(order_score.__file__).resolve().parent / "out"
#: The committed scores: name to (`--first`, `--arms`, shots of each arm).
SCORES = {
    "order_test": (None, ["A", "B", "C"], 296000),
    "order_test_first32": (32, ["A", "B", "C", "D"], 48000),
}


def _load(name: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((OUT / f"{name}.json").read_text())
    return result


@pytest.mark.parametrize("name", list(SCORES))
def test_the_committed_tables_are_their_scores(name: str) -> None:
    first, arms, shots = SCORES[name]
    result = _load(name)
    assert (OUT / f"{name}.md").read_text() == order_tables.markdown(result)
    assert (result["first_blocks"], list(result["arms"])) == (first, arms)
    assert result["rows"]["all"]["shots"] == shots
    commits = {a["made_by"]["commit"] for a in result["arms"].values()}
    dirty = {a["made_by"]["dirty"] for a in result["arms"].values()}
    assert len(commits) == 1 and dirty == {False}
    for x, a in result["arms"].items():
        assert a["made_by"]["decoder_digest"] == DIGESTS[x]


def test_the_readme_quotes_the_committed_scores() -> None:
    every = _load("order_test")["rows"]["all"]
    first = _load("order_test_first32")["rows"]["all"]

    def points(row: dict[str, Any], x: str, read: int) -> float:
        cell = next(c for c in row["against"][x]["accepted"] if c["read"] == read)
        return round(-100 * float(cell["diff"]["value"]), 2)

    assert [points(every, "B", r) for r in (80, 480)] == [0.62, 0.16]
    assert [points(every, "C", r) for r in (80, 480)] == [17.4, 2.85]
    assert [points(first, "D", r) for r in (80, 480)] == [50.83, 51.95]
    b80 = next(c for c in every["against"]["B"]["accepted"] if c["read"] == 80)
    assert (b80["only_ref"], b80["only_arm"]) == (38120, 36281)
    wrong = every["against"]["B"]["wrong"][-1]
    assert [round(wrong["ratio"][k], 2) for k in ("value", "low", "high")] == [
        0.9,
        0.81,
        1.01,
    ]
    assert [every["arms"][x]["wrong"] for x in "ABC"] == [508, 459, 519]
    assert [first["arms"][x]["wrong"] for x in "AD"] == [170, 10]
    assert [first["arms"][x]["unaccepted"] for x in "AD"] == [599, 8474]
    readme = " ".join((OUT.parent / "README.md").read_text(encoding="utf-8").split())
    for quote in (
        "0.62 points more shots accepted by the read at 80 iterations (0.165 ms) "
        "and 0.16 by the read at 480 (0.991 ms)",
        "wrong accepts 508 against 459 (redraw's ratio 0.90, 0.81 to 1.01); "
        "a fixed order 17.4 and 2.85 points fewer; "
        "time slices of half a round 50.8 and 52.0 fewer",
        "0.62 points more by the 80 read (0.165 ms: 38,120 shots only A had "
        "accepted by then, 36,281 only B",
        "0.16 points more by the 480 read",
        "(A 508, B 459; B's ratio 0.90, 0.81 to 1.01",
        "17.4 and 2.85 points fewer by the two reads, the same wrong accepts, 519",
        "50.8 and 52.0 points fewer; D's 10 wrong accepts against A's 170",
        "8,474 unaccepted by the last read against A's 599",
    ):
        assert quote in readme, quote


@pytest.mark.skipif(
    not (os.environ.get("FPGA_ORDER_SHOTS") and os.environ.get("FPGA_ORDER_RECORDS")),
    reason="FPGA_ORDER_SHOTS and FPGA_ORDER_RECORDS name the shots and the records",
)
@pytest.mark.parametrize("name", list(SCORES))
def test_the_records_give_the_committed_scores(name: str) -> None:
    first, arms, _ = SCORES[name]
    shots = Path(os.environ["FPGA_ORDER_SHOTS"])
    records = Path(os.environ["FPGA_ORDER_RECORDS"])
    result = order_score.score(
        shots,
        records,
        list(order_shots.RATES),
        list(order_shots.BASES),
        first,
        arms=arms,
    )
    assert json.loads(json.dumps(result)) == _load(name)
