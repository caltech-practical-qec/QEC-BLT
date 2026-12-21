"""
Scoring a run of the oracle arms (`scripts.prior_mismatch.score`) on
hand-made records: the two scorings of an unaccepted shot, the pairing
against the reference arm, and which blocks count.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qec_atom.evaluation.metrics")

from scripts.prior_mismatch import plots, points, score
from scripts.prior_mismatch.decode import NONE

CASCADE = "cascade"
#: Six shots a block, one observable. Per arm: the shots it accepts wrongly
#: and the shots it does not accept, over two blocks (shot = block * 6 + row).
WRONG = {"E": {1}, "B": {1, 7}, "s2p2": {2}}
UNACCEPTED = {"E": {3, 8}, "B": {3}, "s2p2": {3, 8, 9}}
ML_WRONG = {3, 5, 9}


def _write(point, arms=WRONG, blocks=(0, 1), ml_blocks=(0, 1), seeded=None):
    """`seeded`: per block the seeding it records (none: a block of fig2)."""
    rng = np.random.default_rng(0)
    for b in blocks:
        obs = rng.integers(0, 2, (6, 1)).astype(bool)
        extra = {"seeding": np.array(seeded[b])} if seeded and b in seeded else {}
        np.savez(point / f"block_{b:05d}.npz", obs=obs, **extra)
        shot = b * 6 + np.arange(6)
        for arm in arms:
            d = point / CASCADE / f"arm_{arm}"
            d.mkdir(parents=True, exist_ok=True)
            none = np.isin(shot, list(UNACCEPTED[arm]))
            flip = np.isin(shot, list(WRONG[arm])) | (none & (shot % 2 == 0))
            np.savez(
                d / f"block_{b:05d}.npz",
                pred=obs ^ flip[:, None],
                tier=np.where(none, NONE, "stage").astype("U32"),
            )
        if b in ml_blocks:
            (point / "ml").mkdir(exist_ok=True)
            flip = np.isin(shot, list(ML_WRONG))
            np.savez(point / "ml" / f"block_{b:05d}.npz", pred=obs ^ flip[:, None])


def test_counts_under_both_scorings(tmp_path):
    _write(tmp_path)
    run = score.Run.load(tmp_path, CASCADE)
    assert (run.shots, run.blocks, run.arms) == (12, 2, ["B", "E", "s2p2"])
    for arm in WRONG:
        # an unaccepted shot is never a wrong accept, whatever was predicted
        assert set(np.flatnonzero(run.wrong[arm])) == WRONG[arm]
        assert set(np.flatnonzero(run.unaccepted[arm])) == UNACCEPTED[arm]
        assert set(np.flatnonzero(run.failures(arm, "bp"))) == (
            WRONG[arm] | UNACCEPTED[arm]
        )
        assert set(np.flatnonzero(run.failures(arm, "fallback"))) == (
            WRONG[arm] | (UNACCEPTED[arm] & ML_WRONG)
        )


def test_table_pairs_every_arm_against_the_reference(tmp_path):
    _write(tmp_path)
    tab = score.table(score.Run.load(tmp_path, CASCADE), "E")
    assert tab["ml_failures"] == 3
    e, b, s2 = (tab["arms"][a] for a in ("E", "B", "s2p2"))
    assert (e["wrong_accepts"], e["unaccepted"]) == (1, 2)
    assert e["bp"]["failures"] == 3 and "only_arm" not in e["bp"]
    assert e["fallback"]["failures"] == 2  # shot 8: the fallback answers it
    # B fails on 1, 3, 7 and E on 1, 3, 8
    assert (b["bp"]["only_arm"], b["bp"]["only_ref"]) == (1, 1)
    # with the fallback: B on 1, 3, 7 and E on 1, 3
    assert (b["fallback"]["only_arm"], b["fallback"]["only_ref"]) == (1, 0)
    # s2p2 fails on 2, 3, 8, 9 and E on 1, 3, 8
    assert (s2["bp"]["only_arm"], s2["bp"]["only_ref"]) == (2, 1)
    lo, hi = s2["bp"]["rate_95"]
    assert lo < 4 / 12 < hi
    assert len(score.lines(tab)) == 4


def test_a_block_counts_once_every_arm_has_decoded_it(tmp_path):
    _write(tmp_path)
    (tmp_path / CASCADE / "arm_B" / "block_00001.npz").unlink()
    run = score.Run.load(tmp_path, CASCADE)
    assert (run.shots, run.blocks) == (6, 1)
    assert int(run.failures("s2p2", "bp").sum()) == 2


def test_without_the_fallback_only_the_cascade_is_scored(tmp_path):
    _write(tmp_path, ml_blocks=(0,))
    run = score.Run.load(tmp_path, CASCADE)
    assert run.ml_wrong is None and run.scorings() == ("bp",)
    with pytest.raises(ValueError, match="fallback"):
        run.failures("E", "fallback")
    tab = score.table(run, "E")
    assert tab["ml_failures"] is None and "fallback" not in tab["arms"]["E"]


def test_an_empty_run(tmp_path):
    run = score.Run.load(tmp_path, CASCADE)
    assert (run.shots, run.arms) == (0, [])


def test_a_selection_scores_only_its_blocks(tmp_path):
    _write(tmp_path, blocks=(0, 1, 2), ml_blocks=(0, 1, 2))
    run = score.Run.load(tmp_path, CASCADE, select=score.Selection.of(["1-"]))
    assert (run.shots, run.block_numbers, run.seedings) == (12, (1, 2), ("shared",))
    tab = score.table(run, "E")
    assert (tab["blocks"], tab["block_numbers"], tab["seedings"]) == (
        2, "1-2", ["shared"]
    )  # fmt: skip
    assert "blocks: 1-2, seeded shared" in score.lines(tab)[0]
    only = score.Run.load(tmp_path, CASCADE, select=score.Selection.of(["0", "2"]))
    assert only.block_numbers == (0, 2)
    whole = score.Run.load(tmp_path, CASCADE)
    assert np.array_equal(
        whole.failures("B", "bp")[6:12], score.Run.load(
            tmp_path, CASCADE, select=score.Selection.of(["1"])
        ).failures("B", "bp"),
    )  # fmt: skip


def test_blocks_of_two_seedings_are_scored_apart_unless_mixed(tmp_path):
    point_dir = tmp_path / points.tag("Z", 0.002)
    point_dir.mkdir()
    _write(point_dir, blocks=(0, 1, 2), ml_blocks=(0, 1, 2), seeded={2: "point"})

    def load(*spec, **kw):
        return score.Run.load(
            point_dir, CASCADE, select=score.Selection.of(*spec, **kw)
        )

    with pytest.raises(ValueError, match="mix two seedings"):
        score.Run.load(point_dir, CASCADE)
    with pytest.raises(ValueError, match="mix two seedings"):
        plots.ler_cells(tmp_path, CASCADE, "bp")
    assert load(None, "shared").block_numbers == (0, 1)
    assert load(None, "point").block_numbers == (2,)
    assert load(["2-"]).seedings == ("point",)
    mixed = load(None, mix_seeding=True)
    assert (mixed.shots, mixed.seedings) == (18, ("point", "shared"))
    rows = plots.ler_cells(
        tmp_path, CASCADE, "bp", select=score.Selection.of(None, "point")
    )
    assert {(r["blocks"], r["seeding"], r["shots"]) for r in rows} == {
        ("2", "point", 6)
    }
    rows = plots.ler_cells(
        tmp_path, CASCADE, "bp", select=score.Selection.of(None, mix_seeding=True)
    )
    assert {(r["blocks"], r["seeding"]) for r in rows} == {("0-2", "point+shared")}


def test_block_ranges_read_and_written():
    assert score.ranges_text([8, 0, 1, 2, 5, 7]) == "0-2,5,7-8"
    assert score.ranges_text([]) == ""
    sel = score.Selection.of(["0-3", "10", "20-"])
    assert [n for n in range(30) if sel.takes(n)] == [0, 1, 2, 3, 10, *range(20, 30)]
    assert sel.record()["blocks"] == ["0-3", "10-10", "20-"]
    assert score.Selection.of(None).record() == {
        "blocks": "all", "seeding": "any", "mix_seeding": False
    }  # fmt: skip
    for bad in ("a-3", "3-x", "-4"):
        with pytest.raises(ValueError, match="block range"):
            score.Selection.of([bad])
    with pytest.raises(ValueError, match="seeding"):
        score.Selection.of(None, "other")


def _masks(both, only_arm, only_ref, shots=20_000):
    fail, ref = np.zeros(shots, bool), np.zeros(shots, bool)
    fail[: both + only_arm] = True
    ref[:both] = True
    ref[both + only_arm : both + only_arm + only_ref] = True
    return fail, ref


def test_ratio_is_the_failures_over_the_references():
    r, lo, hi = score.ratio(*_masks(30, 20, 10))
    assert r == pytest.approx(50 / 40)
    assert lo < r < hi and 0.9 < lo and hi < 1.8
    assert score.ratio(*_masks(0, 3, 0)) is None  # the reference never fails


def test_shared_failures_narrow_the_ratio_and_unpaired_ones_do_not():
    # the same 40 failures on both arms: about 1, tightly
    _, lo, hi = score.ratio(*_masks(40, 0, 0))
    assert 0.9 < lo < 1 < hi < 1.1
    # 40 failures each, none shared: the ratio is 1 but far less certain
    _, lo2, hi2 = score.ratio(*_masks(0, 40, 40))
    assert lo2 < 0.7 and hi2 > 1.4
    # the same counts give the same interval
    assert score.ratio(*_masks(0, 40, 40)) == score.ratio(*_masks(0, 40, 40))
    assert score.ratio(*_masks(30, 20, 10)) == score.ratio_of_counts(30, 20, 10, 20_000)


def test_ratio_of_mean_rates_weighs_each_memory_the_same():
    # one memory: the ratio of its counts, with the same interval
    one = score.ratio_of_mean_rates([(30, 20, 10, 20_000)])
    assert one == pytest.approx(score.ratio_of_counts(30, 20, 10, 20_000))
    two = score.ratio_of_mean_rates([(30, 20, 10, 20_000), (5, 1, 4, 10_000)])
    assert two is not None
    r, lo, hi = two
    assert r == pytest.approx((50 / 20_000 + 6 / 10_000) / (40 / 20_000 + 9 / 10_000))
    assert lo < r < hi
    # ten times the shots of one memory at the same rates: the same ratio
    more = score.ratio_of_mean_rates([(300, 200, 100, 200_000), (5, 1, 4, 10_000)])
    assert more is not None and more[0] == pytest.approx(r)
    # the same counts give the same interval; the reference fails in no memory
    assert two == score.ratio_of_mean_rates([(30, 20, 10, 20_000), (5, 1, 4, 10_000)])
    assert score.ratio_of_mean_rates([(0, 3, 0, 100), (0, 1, 0, 100)]) is None


def test_mean_of_ratios_weighs_each_memory_the_same():
    # one memory: the ratio of its counts, with the same interval
    one = score.mean_of_ratios([(30, 20, 10, 20_000)])
    assert one == pytest.approx(score.ratio_of_counts(30, 20, 10, 20_000))
    two = score.mean_of_ratios([(30, 20, 10, 20_000), (5, 1, 4, 10_000)])
    assert two is not None
    r, lo, hi = two
    assert r == pytest.approx((50 / 40 + 6 / 9) / 2)
    assert lo < r < hi
    # a memory with ten times the shots and failures weighs the same
    more = score.mean_of_ratios([(300, 200, 100, 200_000), (5, 1, 4, 10_000)])
    assert more is not None and more[0] == pytest.approx(r)
    assert two == score.mean_of_ratios([(30, 20, 10, 20_000), (5, 1, 4, 10_000)])
    # the reference fails in none of one memory's shots: no ratio there
    assert score.mean_of_ratios([(30, 20, 10, 20_000), (0, 1, 0, 100)]) is None


def test_figure_rows_and_drawing(tmp_path):
    pytest.importorskip("matplotlib")
    for basis, per in (("Z", 0.002), ("Z", 0.004), ("X", 0.002)):
        point = tmp_path / points.tag(basis, per)
        point.mkdir()
        _write(point, ml_blocks=(0, 1) if per == 0.002 else ())
    rows = plots.ler_cells(tmp_path, CASCADE, "bp")
    assert {(r["basis"], r["per"]) for r in rows} == {
        ("Z", 0.002), ("Z", 0.004), ("X", 0.002)
    }  # fmt: skip
    row = next(r for r in rows if (r["basis"], r["per"], r["arm"]) == ("Z", 0.002, "B"))
    assert (row["shots"], row["failures"], row["ratio"]) == (12, 3, 1.0)
    assert (row["blocks"], row["seeding"]) == ("0-1", "shared")
    assert row["rate_lo"] < row["rate"] == 3 / 12 < row["rate_hi"]
    assert row["ratio_lo"] < 1 < row["ratio_hi"]
    # B fails on shots 1, 3, 7 and the exact arm on 1, 3, 8
    assert (row["only_arm"], row["only_exact"], row["ml_failures"]) == (1, 1, 3)
    # the fallback's scoring: only the points it has decoded
    with_ml = plots.ler_cells(tmp_path, CASCADE, "fallback")
    assert {r["per"] for r in with_ml} == {0.002}
    assert next(r for r in with_ml if r["arm"] == "E")["failures"] == 2
    out = tmp_path / "figure.png"
    plots.ler_figure(rows, out, tv={("Z", 0.002): 0.11, ("X", 0.002): 0.115})
    assert out.stat().st_size > 10_000


def test_every_point_of_a_run_is_tabled_or_the_table_stops(tmp_path, capsys):
    # a rate outside the census's is tabled, and the points come memory by
    # memory, rate ascending
    for basis, per in (("X", 0.0022), ("Z", 0.003), ("Z", 0.0022)):
        point = tmp_path / points.tag(basis, per)
        point.mkdir()
        _write(point, ml_blocks=(0,) if per == 0.003 else (0, 1))
    rows = plots.ler_cells(tmp_path, CASCADE, "bp")
    order = list(dict.fromkeys((r["basis"], r["per"]) for r in rows))
    assert order == [("Z", 0.0022), ("Z", 0.003), ("X", 0.0022)]
    # a point whose ML fallback lags the arms is left out, and said so
    with_ml = plots.ler_cells(tmp_path, CASCADE, "fallback")
    assert {r["per"] for r in with_ml} == {0.0022}
    assert "Z 0.3% left out: the ML fallback has decoded 1 of the 2" in (
        capsys.readouterr().err
    )
    assert plots.ler_cells(tmp_path, CASCADE, "bp", pers=(0.003,))[0]["per"] == 0.003
    (tmp_path / "not_a_point").mkdir()
    with pytest.raises(ValueError, match="not the name of a point"):
        plots.ler_cells(tmp_path, CASCADE, "bp")


def test_a_point_name_reads_back():
    for basis in points.BASES:
        for per in (*points.CENSUS_PERS, 0.0022, 0.00005):
            assert points.of_tag(points.tag(basis, per)) == (basis, per)
    with pytest.raises(ValueError):
        points.of_tag(points.tag("Z", 0.002) + "_other")


def test_a_ratio_of_0_is_drawn_as_its_upper_limit(tmp_path):
    pytest.importorskip("matplotlib")
    row = {
        "basis": "Z", "per": 0.002, "shots": 1000, "rate_lo": 0.0, "only_arm": 0,
        "ml_failures": None,
    }  # fmt: skip
    cells = [
        {**row, "arm": "E", "failures": 5, "rate": 0.005, "rate_hi": 0.01,
         "ratio": None, "ratio_lo": None, "ratio_hi": None},
        # no failure where the exact arm has 5: a ratio of 0 above its lower end
        {**row, "arm": "B", "failures": 0, "rate": 0.0, "rate_hi": 0.004,
         "ratio": 0.0, "ratio_lo": 0.002, "ratio_hi": 0.4},
    ]  # fmt: skip
    out = tmp_path / "figure.png"
    plots.ler_figure(cells, out, tv=None)
    assert out.stat().st_size > 10_000


def _cell(basis, per, arm, failures, only_arm, only_exact, shots=1000):
    return {
        "basis": basis, "per": per, "arm": arm, "shots": shots,
        "failures": failures, "only_arm": only_arm, "only_exact": only_exact,
    }  # fmt: skip


def test_pooling_adds_the_paired_counts_of_the_points_that_carry_a_ratio():
    arms = [a for a, *_ in plots.ARMS if a != "E"]
    cells = []
    # the exact arm fails on 20 shots at both Z points and on 2 at the X point
    for basis, per, exact in (("Z", 0.002, 20), ("Z", 0.003, 20), ("X", 0.002, 2)):
        cells.append(_cell(basis, per, "E", exact, 0, 0))
        cells += [_cell(basis, per, a, exact + 3, 5, 2) for a in arms]
    # a point where one arm only is decoded is not pooled
    cells += [_cell("X", 0.004, "E", 50, 0, 0), _cell("X", 0.004, "B", 60, 20, 10)]
    rows = plots.pooled_cells(cells)
    assert {r["basis"] for r in rows} == {"Z", "both"}  # no X point is pooled
    row = next(r for r in rows if (r["basis"], r["arm"]) == ("both", "B"))
    assert (row["pers"], row["shots"]) == ([0.002, 0.003], 2000)
    assert (row["failures"], row["exact_failures"]) == (46, 40)
    assert (row["only_arm"], row["only_exact"]) == (10, 4)
    assert row["ratio"] == pytest.approx(46 / 40)
    assert (row["ratio"], row["ratio_lo"], row["ratio_hi"]) == score.ratio_of_counts(
        36, 10, 4, 2000
    )
    assert plots.pooled_cells(cells, min_failures=100) == []


def test_a_record_is_read_as_a_shorter_cascade(tmp_path):
    # every accept of the hand-made records carries the label "stage": a read
    # that counts only another label's accepts leaves every shot unaccepted,
    # and one that counts "stage" is the record as it stands
    _write(tmp_path)
    whole = score.Run.load(tmp_path, CASCADE)
    same = score.Run.load(tmp_path, CASCADE, accepted=["stage"])
    cut = score.Run.load(tmp_path, CASCADE, accepted=["earlier"])
    for arm in whole.arms:
        assert np.array_equal(same.unaccepted[arm], whole.unaccepted[arm])
        assert np.array_equal(same.wrong[arm], whole.wrong[arm])
        assert cut.unaccepted[arm].all() and not cut.wrong[arm].any()
        # with nothing accepted the whole decoder is the ML alone
        assert np.array_equal(cut.failures(arm, "fallback"), cut.ml_wrong)


def test_an_arm_left_out_does_not_narrow_the_blocks(tmp_path):
    _write(tmp_path)
    (tmp_path / CASCADE / "arm_B" / "block_00001.npz").unlink()  # B still decoding
    run = score.Run.load(tmp_path, CASCADE, arms=["E", "s2p2"])
    assert (run.shots, run.blocks, sorted(run.arms)) == (12, 2, ["E", "s2p2"])
    assert int(run.failures("s2p2", "bp").sum()) == 4


def test_a_memory_scored_against_its_own_exact_arm(tmp_path):
    for basis in ("Z", "X"):
        point = tmp_path / points.tag(basis, 0.002)
        point.mkdir()
        _write(point)
    with pytest.raises(ValueError, match="arms named"):
        plots.ler_cells(tmp_path, CASCADE, "bp", exact={"X": "s2p2"})
    exact = {"X": "s2p2"}
    rows = plots.ler_cells(tmp_path, CASCADE, "bp", arms=["E", "B"], exact=exact)
    z = {r["arm"]: r for r in rows if r["basis"] == "Z"}
    x = {r["arm"]: r for r in rows if r["basis"] == "X"}
    assert set(z) == set(x) == {"E", "B"}
    assert "exact_arm" not in z["E"] and x["E"]["exact_arm"] == "s2p2"
    # on X the exact row is s2p2's (2, 3, 8, 9), and B (1, 3, 7) pairs against it
    assert (x["E"]["failures"], z["E"]["failures"]) == (4, 3)
    assert (x["B"]["only_arm"], x["B"]["only_exact"]) == (2, 3)
    assert (z["B"]["only_arm"], z["B"]["only_exact"]) == (1, 1)


def test_only_points_whole_in_the_named_arms_are_kept(tmp_path, capsys):
    from scripts.prior_mismatch import figures

    for basis in ("Z", "X"):
        point = tmp_path / points.tag(basis, 0.002)
        point.mkdir()
        _write(point)
    (tmp_path / points.tag("X", 0.002) / CASCADE / "arm_B" / "block_00001.npz").unlink()
    cells = plots.ler_cells(tmp_path, CASCADE, "bp", arms=["E", "B"])
    kept = figures.whole_points(cells, tmp_path, ["E", "B"], score.Selection())
    assert {c["basis"] for c in kept} == {"Z"} and len(kept) == 2
    assert "X 0.2% left out: not whole in arms E B" in capsys.readouterr().out
    # a named arm the table did not score keeps no point
    assert figures.whole_points(cells, tmp_path, ["s2p2"], score.Selection()) == []
