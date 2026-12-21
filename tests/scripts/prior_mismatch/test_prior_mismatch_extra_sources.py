"""
The pieces that read the study's records without decoding: where the extra
directions come from (`extra_sources`) and the paper panel's ratios per rate
(`figures rates`), on hand-made inputs.
"""

from __future__ import annotations

import json
import types

import numpy as np
import pytest
import stim

pytest.importorskip("qec_atom.evaluation.metrics")

from scripts.prior_mismatch import extra_sources, figures, score


def _rows(circuit: stim.Circuit) -> tuple[dict[int, int], list[int]]:
    rows = extra_sources._detector_rows(circuit)
    return rows, sorted(rows, reverse=True)


def test_a_remainder_names_the_coset_of_the_detectors_span() -> None:
    # four readouts; detectors m0 + m1 and m1 + m2: m0, m1, m2 share one random
    # value (their parities are fixed), m3 is alone
    c = stim.Circuit("M 0 1 2 3\nDETECTOR rec[-4] rec[-3]\nDETECTOR rec[-3] rec[-2]")
    rows, pivots = _rows(c)
    rem = [extra_sources._remainder(rows, pivots, 1 << m) for m in range(4)]
    assert rem[0] == rem[1] == rem[2] != 0
    assert rem[3] not in (0, rem[0])
    # a readout that is a parity of detectors has remainder 0
    c = stim.Circuit("M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-2] rec[-1]")
    rows, pivots = _rows(c)
    assert [extra_sources._remainder(rows, pivots, 1 << m) for m in range(2)] == [0, 0]


def test_shot_counts_add_the_determined_and_the_splits_of_shared_values() -> None:
    # locations 0-1 determined; 2-4 share one random value; 5 alone
    r = types.SimpleNamespace(
        determined=np.array([1, 1, 0, 0, 0, 0], bool),
        group=np.array([-1, -1, 7, 7, 7, 9]),
    )
    # shot 0: locations 0, 2, 3 -> 1 determined, one split
    # shot 1: 2, 3, 4, 5 -> three of one set (two splits) and one alone
    # shot 2: nothing lost
    ptr = np.array([0, 3, 7, 7])
    locs = np.array([0, 2, 3, 2, 3, 4, 5])
    det, twice = extra_sources._shot_counts(r, ptr, locs)  # type: ignore[arg-type]
    assert det.tolist() == [1, 0, 0]
    assert twice.tolist() == [1, 2, 0]


def test_rates_average_the_memories_per_rate(tmp_path, monkeypatch) -> None:
    def cell(basis, arm, shots, failures, only_arm, only_exact):
        counts = {"failures": failures, "only_arm": only_arm, "only_exact": only_exact}
        return {"basis": basis, "per": 0.002, "arm": arm, "shots": shots, **counts}

    # Z holds twice X's shots; each memory still weighs one half
    cells = [
        cell("Z", "E", 2000, 20, 0, 0), cell("Z", "B", 2000, 22, 6, 4),
        cell("X", "E", 1000, 10, 0, 0), cell("X", "B", 1000, 9, 2, 3),
    ]  # fmt: skip
    (tmp_path / "ler_vs_per.json").write_text(json.dumps({"cells": cells}))
    monkeypatch.setattr(figures, "DATA", tmp_path)
    figures.run_rates(types.SimpleNamespace())
    out = json.loads((tmp_path / "ler_by_rate.json").read_text())
    (row,) = out["rows"]
    assert list(row["memories"]) == ["Z", "X"]
    z, x = row["memories"]["Z"], row["memories"]["X"]
    assert (z["shots"], z["failures"], z["exact_failures"]) == (2000, 22, 20)
    assert (x["shots"], x["failures"], x["exact_failures"]) == (1000, 9, 10)
    assert (z["only_arm"], z["only_exact"]) == (6, 4)
    assert (x["only_arm"], x["only_exact"]) == (2, 3)
    assert row["rate"] == pytest.approx((22 / 2000 + 9 / 1000) / 2)
    assert row["exact_rate"] == pytest.approx((20 / 2000 + 10 / 1000) / 2)
    # the two means are equal: 1, where the summed counts give 31 / 30
    assert row["ratio"] == pytest.approx(1.0)
    expected = score.ratio_of_mean_rates([(16, 6, 4, 2000), (7, 2, 3, 1000)])
    assert expected is not None
    assert (row["ratio"], row["ratio_lo"], row["ratio_hi"]) == pytest.approx(expected)
    assert out["highest_interval_top"] == pytest.approx(expected[2])
    assert out["over_rates"] == []  # the table holds no pooled rows


def test_rates_average_the_memories_pooled_ratios(tmp_path, monkeypatch) -> None:
    def pooled(basis, shots, failures, only_arm, only_exact):
        counts = {"failures": failures, "only_arm": only_arm, "only_exact": only_exact}
        return {
            "basis": basis,
            "arm": "B",
            "pers": [0.002, 0.003],
            "shots": shots,
            **counts,
        }

    cells = [
        {"basis": b, "per": 0.002, "arm": "B", "shots": 1000, "failures": 9,
         "only_arm": 2, "only_exact": 3}
        for b in ("Z", "X")
    ]  # fmt: skip
    rows = [
        pooled("Z", 4000, 44, 12, 8), pooled("X", 1000, 9, 2, 3),
        pooled("both", 5000, 53, 14, 11),
    ]  # fmt: skip
    table = {"cells": cells, "pooled": rows}
    (tmp_path / "ler_vs_per.json").write_text(json.dumps(table))
    monkeypatch.setattr(figures, "DATA", tmp_path)
    figures.run_rates(types.SimpleNamespace())
    out = json.loads((tmp_path / "ler_by_rate.json").read_text())
    (row,) = out["over_rates"]
    assert (row["arm"], row["pers"]) == ("B", [0.002, 0.003])
    assert row["memories"]["Z"]["exact_failures"] == 40
    assert row["memories"]["X"]["exact_failures"] == 10
    # the mean of 44 / 40 and 9 / 10, not the summed counts' 53 / 50
    assert row["ratio"] == pytest.approx((44 / 40 + 9 / 10) / 2)
    expected = score.mean_of_ratios([(32, 12, 8, 4000), (7, 2, 3, 1000)])
    assert expected is not None
    assert (row["ratio"], row["ratio_lo"], row["ratio_hi"]) == pytest.approx(expected)


def test_rates_refuse_a_missing_or_repeated_memory(tmp_path, monkeypatch) -> None:
    def cell(basis):
        counts = {"shots": 1000, "failures": 9, "only_arm": 2, "only_exact": 3}
        return {"basis": basis, "per": 0.002, "arm": "B", **counts}

    monkeypatch.setattr(figures, "DATA", tmp_path)
    for cells, word in (([cell("Z")], "missing"), ([cell("Z")] * 2, "two cells")):
        (tmp_path / "ler_vs_per.json").write_text(json.dumps({"cells": cells}))
        with pytest.raises(SystemExit, match=word):
            figures.run_rates(types.SimpleNamespace())
