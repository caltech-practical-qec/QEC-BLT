"""
The relay-BP tuning table (`scripts/bp-comparison/relay_tune.py`), on runs
written by `job=bp_comparison`'s own writer (`deploy.bp_comparison.write`).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bp-comparison"))
sys.path.insert(0, str(ROOT / "tests" / "deploy"))

import relay_grid  # noqa: E402
import relay_tune  # noqa: E402
from deploy_conf import composed  # noqa: E402

from deploy import bp_comparison  # noqa: E402

GIT = {"repository": "a" * 40, "repository_dirty": False, "qec_atom": "b" * 40}
#: shots per basis
N = 200


def _configs(*names: str) -> list[dict[str, Any]]:
    """Grid configurations under their own names: A, B, ... (knobs differ)."""
    return [{**vars(c), "name": n} for c, n in zip(relay_grid.configs(), names)]


def _write(
    tmp_path: Path,
    outcomes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    seed: int = 1000,
    tag: str = "t",
    configs: list[dict[str, Any]] | None = None,
    overrides: tuple[str, ...] = (),
    iters: int = 300,
) -> None:
    """
    One relay run on the ladder variant whose configurations had, on both
    bases, the per-shot converged legs `(conv_iter, conv_weight, conv_wrong)`
    of `outcomes`.
    """
    cfg: DictConfig = composed(
        ["job=bp_comparison", "job.decoder=relay", f"job.iters={iters}",
         "job.layers=colored", "job.variants=[ladder]", "job.per_shot=true",
         f"job.shots={2 * N}", f"job.seed={seed}", f"job.tag={tag}",
         f"job.out_dir={tmp_path / 'data'}", *overrides]
    )  # fmt: skip
    cfg.job.relay = configs or _configs(*outcomes)
    per_shot = {
        name: {"ladder": {"conv_iter": it, "conv_weight": wt, "conv_wrong": w}}
        for name, (it, wt, w) in outcomes.items()
    }
    relay = {name: {"ladder": {"correct": [0], "wrong": [0]}} for name in outcomes}
    per_basis = {
        b: {"relay": relay, "per_shot": per_shot, "layers": 24, "seconds": 1}
        for b in bp_comparison.BASES
    }
    bp_comparison.write(cfg, per_basis, GIT, "H100", tmp_path / "run")


def _outcome(
    never: list[int] = (), wrong_at: list[int] = (), at: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A quorum-1 relay: every shot converges at `at`, right; but `never` never
    converge, and `wrong_at` converge wrong.
    """
    it = np.full((N, 1), at, dtype=np.int32)
    it[list(never)] = -1
    weight = np.where(it >= 0, 1.0, np.inf).astype(np.float32)
    wrong = np.zeros((N, 1), dtype=bool)
    wrong[list(wrong_at)] = True
    return it, weight, wrong


def _graph(tmp_path: Path) -> relay_tune.Graph:
    graphs, _, _ = relay_tune.load([tmp_path / "data"])
    return graphs[("onebit4", "ladder")]


def _row(g: relay_tune.Graph, name: str, budget: int = 300) -> relay_tune.Row:
    return relay_tune.row(name, g[name], budget)


def test_an_unconverged_shot_is_no_failure_and_not_in_the_ler(tmp_path: Path) -> None:
    _write(tmp_path, {"A": _outcome(never=range(10), wrong_at=[50, 51])})
    r = _row(_graph(tmp_path), "A")
    assert (r.shots, r.converged, r.wrong) == (2 * N, 2 * (N - 10), 4)
    assert r.ler == pytest.approx(4 / (2 * (N - 10)))
    assert r.convergence == pytest.approx((N - 10) / N)


def test_a_leg_converged_after_the_budget_is_not_yet_converged(tmp_path: Path) -> None:
    it, weight, wrong = _outcome(wrong_at=[3])
    it[[5, 6]] = 280
    _write(tmp_path, {"A": (it, weight, wrong)})
    g = _graph(tmp_path)
    assert (_row(g, "A").converged, _row(g, "A").wrong) == (2 * N, 2)
    r = _row(g, "A", 200)
    assert (r.converged, r.wrong) == (2 * (N - 2), 2)
    assert r.mean_iters == pytest.approx((100 * (N - 2) + 200 * 2) / N)


def test_the_output_is_the_lightest_leg_converged_by_the_budget(tmp_path: Path) -> None:
    # quorum 3. Shot 0 converges at 100 (weight 5, wrong) and 120 (weight 2);
    # shot 1 at 100 only; shot 2 at 100, 120, 140 (weights 3, 3, 1, the last
    # wrong); the rest never
    from deploy import build

    it = np.full((N, 3), -1, dtype=np.int32)
    wt = np.full((N, 3), np.inf, dtype=np.float32)
    wrong = np.zeros((N, 3), dtype=bool)
    it[0, :2], wt[0, :2], wrong[0, 0] = (100, 120), (5, 2), True
    it[1, 0], wt[1, 0] = 100, 4
    it[2], wt[2], wrong[2, 2] = (100, 120, 140), (3, 3, 1), True
    (a,) = _configs("A")
    _write(tmp_path, {"A": (it, wt, wrong)}, configs=[{**a, "quorum": 3}])
    s = next(iter(_graph(tmp_path)["A"].values()))
    for budget, conv, wr, iters in [
        (99, [0, 0, 0], [0, 0, 0], [99, 99, 99]),
        (100, [1, 1, 1], [1, 0, 0], [100, 100, 100]),
        (120, [1, 1, 1], [0, 0, 0], [120, 120, 120]),  # 0's lighter second leg
        (140, [1, 1, 1], [0, 0, 1], [140, 140, 140]),  # 2's lighter third, wrong
        (300, [1, 1, 1], [0, 0, 1], [300, 300, 140]),  # only 2 reached 3 legs
    ]:
        c, w, its = relay_tune.outputs(s, budget)
        assert c[:3].tolist() == [bool(x) for x in conv]
        assert w[:3].tolist() == [bool(x) for x in wr]
        assert its[:3].tolist() == iters
        k = build.vanilla_pick(s.conv_iter, s.conv_weight, budget)
        assert np.array_equal(c, k >= 0)  # the job's own pick


def test_each_tier_picks_the_most_converged_under_its_ler_bound(
    tmp_path: Path,
) -> None:
    # A: no wrong, converges least; B: one wrong, converges more; C: six
    # wrong, converges most. LER bounds: A 0/280 1.4e-2, B 2/340 2.1e-2,
    # C 12/400 5.2e-2
    _write(
        tmp_path,
        {
            "A": _outcome(never=range(60)),
            "B": _outcome(never=range(30), wrong_at=[100]),
            "C": _outcome(wrong_at=range(100, 106)),
        },
    )
    g = _graph(tmp_path)
    assert _row(g, "A").bound == pytest.approx(0.01353, abs=1e-5)
    tiers = relay_tune.select(g, 300)
    assert [t.pick.name for t in tiers] == ["A", "B", "C"]
    assert [t.ceiling for t in tiers] == pytest.approx([0.016, 0.025, 0.063])
    # at 0.063 C converges on 60 shots more than A and 30 more than B: beaten
    assert [r.name for r in tiers[-1].tied] == ["C"]


@pytest.mark.parametrize(
    ("a_wrong", "b_wrong", "picked"),
    [([3, 4], [3], "A"), (range(100, 110), [], "B")],
)
def test_the_most_converged_unless_a_tied_one_is_significantly_less_wrong(
    tmp_path: Path, a_wrong: list[int], b_wrong: list[int], picked: str
) -> None:
    # A and B converge on every shot (A, at 100, is the best: B is at 280); the top
    # tier holds both, tied. B's fewer wrong outputs choose it only when
    # significant: 2 fewer (one a basis) is noise, 20 not
    _write(
        tmp_path,
        {"A": _outcome(wrong_at=a_wrong), "B": _outcome(wrong_at=b_wrong, at=280)},
    )
    top = relay_tune.select(_graph(tmp_path), 300)[-1]
    assert top.pick.name == picked


def test_only_the_shots_every_configuration_decoded_count(tmp_path: Path) -> None:
    a, b = _configs("A", "B")
    _write(tmp_path, {"A": _outcome(never=[0, 1])}, tag="p1", configs=[a])
    _write(tmp_path, {"B": _outcome(never=range(12))}, tag="p2", configs=[b])
    g = _graph(tmp_path)
    # one seed: B converges on 20 shots fewer, paired: beaten
    assert relay_tune.z_more(g, "A", "B", 300, relay_tune.CONVERGED) > 4
    # a second seed for A alone adds nothing: B has none of its shots
    _write(tmp_path, {"A": _outcome(never=[7])}, seed=2000, tag="p3", configs=[a])
    assert _row(_graph(tmp_path), "A").shots == 2 * N
    # ranking A alone (`--configs`) counts both its seeds
    graphs, _, _ = relay_tune.load([tmp_path / "data"], {"A"})
    assert set(graphs[("onebit4", "ladder")]) == {"A"}
    assert _row(graphs[("onebit4", "ladder")], "A").shots == 4 * N
    # once B has it too, both rank on both seeds
    _write(tmp_path, {"B": _outcome()}, seed=2000, tag="p4", configs=[b])
    g = _graph(tmp_path)
    assert _row(g, "A").shots == _row(g, "B").shots == 4 * N
    assert relay_tune.z_more(g, "A", "B", 300, relay_tune.CONVERGED) == pytest.approx(
        (20 - 2) / np.sqrt(22)
    )


def test_runs_of_two_caps_pool_up_to_the_smaller(
    tmp_path: Path,
) -> None:
    a, b, c = _configs("A", "B", "C")
    _write(tmp_path, {"A": _outcome()}, tag="p1", configs=[a], iters=300)
    _write(tmp_path, {"B": _outcome()}, tag="p2", configs=[b], iters=500)
    graphs, _, cap = relay_tune.load([tmp_path / "data"])
    assert cap == 300  # the 500-cap run reads to 300 only
    g = graphs[("onebit4", "ladder")]
    assert relay_tune.z_more(g, "A", "B", 300, relay_tune.CONVERGED) == 0.0
    with pytest.raises(SystemExit, match="above 300"):
        relay_tune.main(["--data", str(tmp_path / "data"), "--budgets", "400"])
    # a configuration on another seed alone: no shots every one decoded
    _write(tmp_path, {"C": _outcome()}, seed=2000, tag="p3", configs=[c])
    with pytest.raises(ValueError, match="no shots every configuration decoded"):
        relay_tune.load([tmp_path / "data"])


@pytest.mark.parametrize(
    ("second", "match"),
    [
        ({"tag": "p2"}, "is twice"),
        ({"seed": 2000, "quorum": 3}, "other knobs"),
        ({"seed": 2000, "overrides": ("job.relay_seed=7",)}, "settings differ"),
    ],
)
def test_runs_that_do_not_compare_are_refused(
    tmp_path: Path, second: dict[str, Any], match: str
) -> None:
    (a,) = _configs("A")
    _write(tmp_path, {"A": _outcome()}, tag="p1", configs=[a])
    quorum = second.pop("quorum", a["quorum"])
    _write(
        tmp_path, {"A": _outcome()}, configs=[{**a, "quorum": quorum}],
        **{"tag": "p2", **second},
    )  # fmt: skip
    with pytest.raises(ValueError, match=match):
        relay_tune.load([tmp_path / "data"])


def test_the_contenders_file_launches_with_relay_grid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Bounds: A 0.0135, B 0.0267, C 0.0324, D 0.0326. A picks 0.016, B (more
    # converged than A) 0.0315; at 0.04 C converges most and is picked: D (one
    # shot fewer, faster) ties with it, no less wrong; B is beaten
    _write(
        tmp_path,
        {
            "A": _outcome(never=range(60)),
            "B": _outcome(never=range(10), wrong_at=[100, 101]),
            "C": _outcome(wrong_at=[100, 101, 102]),
            "D": _outcome(never=[0], wrong_at=[100, 101, 102], at=80),
        },
    )
    out = tmp_path / "contenders.json"
    relay_tune.main(["--data", str(tmp_path / "data"), "--budgets", "300",
                     "--contenders", str(out)])  # fmt: skip
    assert [c["name"] for c in json.loads(out.read_text())] == ["A", "B", "C", "D"]
    relay_grid.main(["--configs", str(out), "--list"])
    assert capsys.readouterr().out.rstrip().endswith("  D")


def test_the_csv_has_every_ceiling_a_row_with_both_intervals(tmp_path: Path) -> None:
    # as in the tier test: A picks from 0.016, B from 0.025, C from 0.063 (the
    # top pick, so the last row); at 99 iterations nothing has converged
    _write(
        tmp_path,
        {
            "A": _outcome(never=range(60)),
            "B": _outcome(never=range(30), wrong_at=[100]),
            "C": _outcome(wrong_at=range(100, 106)),
        },
    )
    out = tmp_path / "table.csv"
    relay_tune.main(["--data", str(tmp_path / "data"), "--budgets", "300,99",
                     "--variants", "ladder", "--csv", str(out)])  # fmt: skip
    rows = list(csv.DictReader(out.open()))
    assert [r["ler_ceiling"] for r in rows] == [
        "0.016", "0.02", "0.025", "0.0315", "0.04", "0.05", "0.063"
    ]  # fmt: skip
    assert [r["onebit4_300_ladder_config"] for r in rows] == list("AABBBBC")
    assert [r["onebit4_99_ladder_config"] for r in rows] == [""] * 7
    b = {k.removeprefix("onebit4_300_ladder_"): x for k, x in rows[2].items()}
    assert (b["converged"], b["wrong"]) == ("340", "2")
    c_lo, c_hi = relay_tune.wilson(340, 400)
    l_lo, l_hi = relay_tune.wilson(2, 340)
    keys = ("convergence", "convergence_minus", "convergence_plus", "ler",
            "ler_minus", "ler_plus")  # fmt: skip
    got = [float(b[k]) for k in keys]
    want = [0.85, 0.85 - c_lo, c_hi - 0.85, 2 / 340, 2 / 340 - l_lo, l_hi - 2 / 340]
    assert got == pytest.approx(want, rel=1e-5)
