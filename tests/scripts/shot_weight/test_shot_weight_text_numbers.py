"""The paper's text numbers read back from the study's tables."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from scripts.shot_weight import tables, text_numbers

COMBINED = text_numbers.HERE / "loss_combined" / "data"


def test_committed_output_is_what_the_module_prints() -> None:
    text = "\n".join(text_numbers.lines()) + "\n"
    assert text_numbers.OUT.read_text(encoding="utf-8") == text


def test_the_paper_figure_bins_hold_both_memories() -> None:
    names, _, entries = tables.read(COMBINED)
    lo, hi = text_numbers.FIGURE_BINS
    pooled = {e["bin"]: e for e in entries if e["memory"] == "X+Z"}
    for b in range(lo, hi + 1, 5):
        z, x = (
            next(e for e in entries if e["memory"] == m and e["bin"] == b)
            for m in ("Z", "X")
        )
        assert pooled[b]["shots"] == z["shots"] + x["shots"]
        assert pooled[b]["then_ml_failures"] == [
            a + c for a, c in zip(z["then_ml_failures"], x["then_ml_failures"])
        ]
    assert len(pooled[lo]["accepts"]) == len(names)


def _edit(tmp_path: Path, name: str, change: Callable[[dict[str, Any]], None]) -> Path:
    for f in ("bins", "stages", "atoms"):
        shutil.copy(COMBINED / f"{f}.json", tmp_path / f"{f}.json")
    path = tmp_path / f"{name}.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    return tmp_path


def _bump(key: str) -> Callable[[dict[str, Any]], None]:
    def change(data: dict[str, Any]) -> None:
        data["rows"][3][key] += 1

    return change


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("bins", _bump("ml_bp_ml_n"), "disagree"),
        ("bins", _bump("ml_sure_wrong"), "behind the ML decoder"),
        ("stages", _bump("alone_n"), "cut 3"),
        ("stages", _bump("accepts"), "disagree"),
        ("stages", lambda d: d["rows"].pop(5), "stages"),
        ("atoms", _bump("ml_n"), "halves"),
        ("atoms", lambda d: d.update(rows=d["rows"][:-2]), "different bins"),
    ],
)
def test_tables_that_disagree_are_refused(
    tmp_path: Path,
    name: str,
    change: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        tables.read(_edit(tmp_path, name, change))


def test_latency_limits_are_reads_of_the_cascade() -> None:
    names, _, _ = tables.read(COMBINED)
    assert text_numbers.cap_cuts(names) == {
        "0.50": 4, "0.99": 5, "1.98": 6, "3.96": 7, "7.97": 9,
    }  # fmt: skip
    with pytest.raises(ValueError):
        text_numbers.cap_cuts(names[:-1])  # the last read is missing
    with pytest.raises(ValueError):
        text_numbers.cap_cuts([*names, "extra_c9000"])  # a read past 7.97 ms


def test_wilson_interval() -> None:
    lo, hi = text_numbers.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = text_numbers.wilson(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-15)
    assert hi == pytest.approx(0.0370, abs=1e-4)


def test_the_rate_block_stands_under_its_sentence() -> None:
    block = text_numbers.mix_blocks(COMBINED)
    assert block[1].startswith('# backs: "Since the number of lost atoms varies')
    text = text_numbers.OUT.read_text(encoding="utf-8").splitlines()
    at = text.index(block[1])
    assert text[at - 1 : at - 1 + len(block)] == block


def _rates(tmp_path: Path, split: dict[tuple[str, int], dict[int, int]]) -> Path:
    bins, mix = [], []
    for (memory, b), by in split.items():
        row = {"memory": memory, "bin": b, "shots": sum(by.values())}
        rates = [{"bin": w, "p": w / 1e4, "shots": n} for w, n in by.items()]
        bins.append(row)
        mix.append({**row, "rates": rates})
    for name, rows in (("bins", bins), ("bin_rates", mix)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": []}))
    return tmp_path


def test_the_rate_block_counts_the_rates_of_a_bin(tmp_path: Path) -> None:
    # bin 50: 10% of the Z shots from 35-39, 9% of the X shots, 9.5% pooled;
    # bin 55: two rates with a third between them that gives none
    z50, x50 = {25: 300, 30: 150, 35: 50}, {25: 300, 30: 150, 35: 45, 40: 5}
    two = {25: 250, 35: 250}
    split = {
        ("Z", 50): z50, ("X", 50): x50, ("X+Z", 50): {25: 600, 30: 300, 35: 95, 40: 5},
        ("Z", 55): two, ("X", 55): two, ("X+Z", 55): {25: 500, 35: 500},
    }  # fmt: skip
    out = text_numbers.mix_blocks(_rates(tmp_path, split))
    assert " 50     1000       600     300      95       5" in out
    assert (
        " 50 rates with a shot 4, with 10% or more 2 (25-29 30-34, neighboring); "
        "top three 60.0% 30.0% 9.5% (99.5%)"
    ) in out
    assert (
        " 55 rates with a shot 2, with 10% or more 2 (25-29 35-39, not neighboring); "
        "top three 50.0% 50.0% (100.0%)"
    ) in out
    # a rate's bins, and per memory the rates with 10% or more of each bin
    assert out[-4:] == [
        " 25-29: 50 55",
        " 30-34: 50",
        " 35-39: 55",
        "rates with 10% or more of a bin's shots, bins 50 to 105: Z 3 2 | X 2 2 | "
        "X+Z 2 2",
    ]
