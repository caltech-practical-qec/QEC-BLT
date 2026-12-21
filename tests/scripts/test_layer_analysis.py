"""The plain-BP layer analysis' bookkeeping (`bp-comparison/layer_analysis.py`)."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bp-comparison"))
sys.path.insert(0, str(ROOT / "tests" / "deploy"))

import layer_analysis as la  # noqa: E402
from deploy_conf import composed  # noqa: E402

from deploy import bp_comparison  # noqa: E402


def _apply(
    have: dict[str, dict[int, int]], runs: list[Any]
) -> dict[str, dict[int, int]]:
    out = {v: dict(have.get(v, {})) for v in la.VARIANTS}
    for vs, seed, shots in runs:
        for v in vs:
            assert seed not in out[v], (v, seed)  # never decoded twice
            out[v][seed] = shots
    return out


def test_an_empty_point_gets_one_run_of_every_variant_on_seed_0() -> None:
    assert la.plan_point({}, 200_000) == [(("loss", "ladder", "lossless"), 0, 200_000)]


def test_a_point_held_on_one_seed_tops_up_on_the_next_pair() -> None:
    have = {v: {0: 100_000} for v in la.VARIANTS}
    assert la.plan_point(have, 200_000) == [
        (("loss", "ladder", "lossless"), 2, 100_000)
    ]


def test_a_variant_short_of_its_siblings_first_decodes_their_seeds() -> None:
    # only ladder held, on seed 100
    runs = la.plan_point({"ladder": {100: 100_000}}, 200_000)
    assert runs == [
        (("loss", "lossless"), 100, 100_000),  # the ladder's shots
        (("loss", "ladder", "lossless"), 0, 100_000),  # then a new pair
    ]
    after = _apply({"ladder": {100: 100_000}}, runs)
    assert all(sum(after[v].values()) == 200_000 for v in la.VARIANTS)
    assert la.plan_point(after, 200_000) == []  # done


def test_a_siblings_seed_is_taken_only_up_to_the_deficit() -> None:
    have = {"ladder": {0: 400_000}, "loss": {}}
    runs = la.plan_point(have, 200_000)
    # loss and lossless take the first 200k of the ladder's seed: nothing more
    assert runs == [(("loss", "lossless"), 0, 200_000)]


@pytest.mark.parametrize("target", [200_000, 500_000, 1_000_000])
def test_raising_the_target_later_adds_runs_and_never_repeats_a_seed(
    target: int,
) -> None:
    have = _apply({}, la.plan_point({}, 100_000))
    runs = la.plan_point(have, target)
    after = _apply(have, runs)
    assert all(sum(after[v].values()) == target for v in la.VARIANTS)
    assert la.plan_point(after, target) == []


GIT = {"repository": "a" * 40, "repository_dirty": False, "qec_atom": "b" * 40}


def _run(tmp_path: Path, layers: str, seed: int, shots: int, **over: str) -> Path:
    cfg = composed(
        ["job=bp_comparison", f"job.layers={layers}", "job.circuit=onebit4",
         "job.dep=0.002", "job.loss=0.002", f"job.shots={shots}", f"job.seed={seed}",
         f"job.out_dir={tmp_path}", *(f"job.{k}={v}" for k, v in over.items())]
    )  # fmt: skip
    n = len(bp_comparison.checkpoints(cfg.job))
    tally = {
        m: {"correct": [shots // 4] * n, "wrong": [1] * n} for m in bp_comparison.MODES
    }
    per_basis = {
        b: {"bp": {v: tally for v in cfg.job.variants}, "layers": 216, "seconds": 1.0}
        for b in bp_comparison.BASES
    }
    return bp_comparison.write(cfg, per_basis, GIT, "H100", tmp_path / "run")


def test_the_runs_of_a_point_sum_and_a_seed_twice_is_refused(tmp_path: Path) -> None:
    _run(tmp_path, "colored216", 0, 1000)
    _run(tmp_path, "colored216", 2, 2000)
    curves = la.load(tmp_path)
    c = curves[("216 colored", "onebit4", "ladder")]
    assert c.shots == 3000 and c.pairs == {0: 1000, 2: 2000}
    assert c.accepted[-1] == 2 * (250 + 1) + 2 * (500 + 1)
    _run(tmp_path, "colored216", 2, 4000, tag="again")
    with pytest.raises(ValueError, match="already in another run"):
        la.load(tmp_path)


def test_a_run_without_the_patches_is_refused(tmp_path: Path) -> None:
    _run(tmp_path, "serial", 0, 1000, correlation_patches="false")
    with pytest.raises(ValueError, match="correlation patches"):
        la.load(tmp_path)


def test_the_plans_commands_compose_into_the_runs_they_name() -> None:
    script = la.launch_script(la.plan({}, 200_000), 200_000)
    cmds = [line for line in script.splitlines() if line.startswith("python ")]
    assert len(cmds) == len(la.POINTS) * len(la.CIRCUITS)
    for cmd in cmds:
        args = shlex.split(cmd)
        cfg = composed([a for a in args[3:] if not a.startswith("launcher")])
        assert cfg.job.correlation_patches and cfg.job.shots == 200_000
        assert cfg.job.out_dir == "scripts/bp-comparison/data_layers"
        bp_comparison.file_name(cfg.job)  # a schedule and noise the job takes
    # a top-up of as many shots on another seed takes its own file name
    names = set()
    for cmd in [c for c in la.launch_script(la.plan({}, 200_000) + [
        (la.POINTS[0], "onebit4", la.VARIANTS, 2, 200_000)], 1).splitlines()
                if c.startswith("python ")]:  # fmt: skip
        args = shlex.split(cmd)
        names.add(bp_comparison.file_name(composed(
            [a for a in args[3:] if not a.startswith("launcher")]).job))  # fmt: skip
    assert len(names) == len(cmds) + 1
    flooding = shlex.split(cmds[0])
    assert "job.layers=flooding" in flooding and "job.dep=0.00125" in flooding
