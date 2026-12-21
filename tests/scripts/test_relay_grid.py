"""The relay-BP tuning grid and its launch script (`bp-comparison/relay_grid.py`)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bp-comparison"))
sys.path.insert(0, str(ROOT / "tests" / "deploy"))

import relay_grid  # noqa: E402
from deploy_conf import composed  # noqa: E402

from deploy import bp_comparison  # noqa: E402


def test_the_grid_is_every_combination_of_its_constants() -> None:
    cs = relay_grid.configs()
    assert len(cs) == 1 * 2 * 3 * 2 * 2 == 24
    assert len({c.name for c in cs}) == 24
    ibm = next(c for c in cs if c.name == "g0_r-0.24to0.66_T80L10_S3")
    assert (ibm.gamma_center, ibm.gamma_width) == (0.21, 0.9)
    assert (ibm.gamma0, ibm.gamma0_iters, ibm.leg_max_iter, ibm.quorum) == (
        0.0, 80, 10, 3,
    )  # fmt: skip


def test_a_configuration_with_no_leg_ending_at_a_read_is_refused() -> None:
    relay_grid.check(relay_grid.config(0.0, 20, -0.15, 0.65, 20, 1))
    # legs of 40 after 20 end at 180 and 220, not 200
    with pytest.raises(ValueError, match=r"no leg ends at \[200\]"):
        relay_grid.check(relay_grid.config(0.0, 20, -0.15, 0.65, 40, 1))


def _commands(script: str) -> list[list[str]]:
    return [
        shlex.split(line) for line in script.splitlines() if " deploy.main " in line
    ]


def test_the_launch_commands_compose_into_the_jobs_configurations() -> None:
    cs = relay_grid.configs()
    script = relay_grid.launch_script(
        cs, "g", 6, 40000, 4000, "runs/x", 3600, modal_profile="p"
    )
    cmds = _commands(script)
    assert len(cmds) == 6 * 2  # 6 parts per circuit
    assert "export MODAL_PROFILE=p" in script and script.rstrip().endswith("EOF")
    launched = []
    for args in cmds:
        cfg = composed([a for a in args[3:] if not a.startswith("launcher")])
        assert (cfg.job.iters, cfg.job.layers, cfg.job.seed) == (300, "colored", 4000)
        assert cfg.job.out_dir == "runs/x" and cfg.job.per_shot
        for settings, variants in bp_comparison.relay_settings(cfg.job):
            assert variants == ["loss", "ladder", "lossless"]
            launched.append(settings)
    # every configuration once on each circuit
    assert launched == [bp_comparison.build.RelaySettings(**vars(c)) for c in cs] * 2
    names = {bp_comparison.file_name(composed(a[3:-1]).job) for a in cmds}
    assert len(names) == len(cmds)  # every run its own file


def test_configurations_from_json_launch_as_they_are(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cs = relay_grid.configs()[:3]
    path = tmp_path / "c.json"
    path.write_text(json.dumps([vars(c) for c in cs]))
    relay_grid.main(["--configs", str(path), "--list"])
    assert capsys.readouterr().out.split()[2:] == [c.name for c in cs]
    relay_grid.main(["--configs", str(path), "--seed", "7", "--parts", "3"])
    assert len(_commands(capsys.readouterr().out)) == 3 * 2
