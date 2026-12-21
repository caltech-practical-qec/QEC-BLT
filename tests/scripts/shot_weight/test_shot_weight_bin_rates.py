"""A combined bin's shots by the rate they were drawn at (`bin_rates.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

from scripts.shot_weight import loss_design, report, tables, text_numbers

COMBINED = text_numbers.HERE / "loss_combined" / "data"
LOSS = text_numbers.HERE / "loss" / "data"


def _bin(lo: int, rounds: int, atoms: list[int]) -> report.Bin:
    n = rounds * loss_design.BIN
    return report.Bin(
        lo=lo,
        p=lo / 1e4,
        stop="shots",
        ml_wrong=np.zeros(n, dtype=bool),
        ml_sure=np.zeros(n, dtype=bool),
        bp_wrong=np.zeros(n, dtype=bool),
        stage=np.zeros(n, dtype=np.int64),
        num_stages=1,
        atoms=np.array(atoms, dtype=np.int64),
    )


def test_sources_are_the_shots_combined_takes_from_each_bin() -> None:
    # combined weights, half an atom a weight: 20, 25, 26.5, 33, 25 | 25, 26.5,
    # 30, 30.5, 30
    low = _bin(20, 1, [0, 8, 9, 20, 2])
    high = _bin(25, 1, [0, 1, 6, 5, 2])
    got = report.combined_sources([low, high], 0.5, loss_design, min_shots=1)
    assert got == {20: {20: 1}, 25: {20: 3, 25: 2}, 30: {20: 1, 25: 3}}
    bins = report.combined([low, high], 0.5, loss_design, min_shots=1)
    assert [sum(got[b.lo].values()) for b in bins] == [b.shots for b in bins]
    # the same floor leaves out the same combined bins
    assert list(report.combined_sources([low, high], 0.5, loss_design, 4)) == [25, 30]


def test_sources_take_the_same_rounds_as_combined() -> None:
    # both bins feed 25, one round each: the long bin's later rounds are left out
    long = _bin(20, 3, [10] * 15)
    short = _bin(25, 1, [0] * 5)
    got = report.combined_sources([long, short], 0.5, loss_design, min_shots=1)
    assert got == {25: {20: 5, 25: 5}}
    [b] = report.combined([long, short], 0.5, loss_design, min_shots=1)
    assert b.shots == 10


def test_pooled_sources_add_the_bins_every_memory_has() -> None:
    z = {25: {20: 3, 25: 2}, 30: {20: 1, 25: 3}}
    x = {30: {25: 4, 30: 1}, 35: {30: 5}}
    assert report.pooled_sources([z, x]) == {30: {20: 1, 25: 7, 30: 1}}


def test_rate_rows_refuse_shots_that_do_not_add_up() -> None:
    low, high = _bin(20, 1, [0, 8, 9, 20, 2]), _bin(25, 1, [0, 1, 6, 5, 2])
    bins = report.combined([low, high], 0.5, loss_design, min_shots=1)
    sources = report.combined_sources([low, high], 0.5, loss_design, min_shots=1)
    rows = report.rate_rows("Z", bins, sources, loss_design)
    assert rows[1] == {
        "memory": "Z",
        "bin": 25,
        "shots": 5,
        "rates": [
            {"bin": 20, "p": loss_design.rate(20), "shots": 3},
            {"bin": 25, "p": loss_design.rate(25), "shots": 2},
        ],
    }
    sources[25][20] -= 1
    with pytest.raises(ValueError, match="combined bin 25"):
        report.rate_rows("Z", bins, sources, loss_design)


def test_committed_rates_add_up_to_the_committed_bins() -> None:
    mix = tables.read_json(COMBINED / "bin_rates.json")["rows"]
    bins = {
        (r["memory"], r["bin"]): r
        for r in tables.read_json(COMBINED / "bins.json")["rows"]
    }
    drawn = {r["bin"]: r["p"] for r in tables.read_json(LOSS / "bins.json")["rows"]}
    assert [(r["memory"], r["bin"]) for r in mix] == list(bins)
    for row in mix:
        b = bins[row["memory"], row["bin"]]
        assert sum(x["shots"] for x in row["rates"]) == row["shots"] == b["shots"]
        # a combined bin's p is the mean rate of its shots
        mean = sum(x["p"] * x["shots"] for x in row["rates"]) / row["shots"]
        assert mean == pytest.approx(b["p"], rel=1e-12)
        # each rate is the one its bin of Pauli weights was drawn at
        assert all(x["p"] == drawn[x["bin"]] for x in row["rates"])
    # the pooled rows add the memories' shots, rate by rate
    split = tables.read_rates(COMBINED)[1]
    for (memory, lo), by in split.items():
        if memory == "X+Z":
            z, x = split["Z", lo], split["X", lo]
            assert by == {w: z.get(w, 0) + x.get(w, 0) for w in sorted({*z, *x})}


def test_rates_that_do_not_add_up_are_refused(tmp_path: Path) -> None:
    for name in ("bins", "bin_rates"):
        (tmp_path / f"{name}.json").write_text((COMBINED / f"{name}.json").read_text())
    path = tmp_path / "bin_rates.json"
    data = json.loads(path.read_text())
    data["rows"][3]["rates"][0]["shots"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="by rate"):
        tables.read_rates(tmp_path)
    data["rows"].pop(3)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different bins"):
        tables.read_rates(tmp_path)
