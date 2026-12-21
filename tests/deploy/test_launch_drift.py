"""
Facts the launch scripts (`scripts/launch_lib.sh` and the two
`scripts/launch_gross144_lossy_*.sh`) repeat from deploy, its configs or QEC-Atom
(shard budget and plan, data and cascade configs, Modal Volumes, run root, reuse
lead, PER levels) agree with their source.

The scripts are sourced with their `plan` phase, with `modal` and `python` set to
`false`, and their functions are then called.
"""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
from pathlib import Path

import pytest
from deploy_conf import CONF, ROOT, composed

SCRIPTS = ROOT / "scripts"
FULL_SHOT = SCRIPTS / "launch_gross144_lossy_full_shot.sh"
STREAMS = SCRIPTS / "launch_gross144_lossy_streams.sh"
#: the knobs the scripts read from the environment: unset, so their defaults hold
KNOBS = (
    "LEVELS BASES CASCADES RUN_TAG GPU ITEMS_PER_CONTAINER MAX_GPUS TIMEOUT_S "
    "GET_PARALLEL PART_ITEMS REUSE_LEAD RETRIES DATAGEN_CPUS DATAGEN_MINUTES "
    "DATAGEN_STARTUP_S DATAGEN_MAX_CONTAINERS DATAGEN_TIMEOUT_S DATA_VOLUME "
    "DECODE_DATA_VOLUME BP_FIRST_SHOTS BP_FIRST_START CONTAINER_SECONDS "
    "SHOT_SECONDS ABLATION_LEVEL STREAM_SECONDS"
).split()
DATA = sorted(p.stem for p in (CONF / "data").glob("*.yaml"))
CASCADES = sorted(p.stem for p in (CONF / "cascade").glob("*.yaml"))
#: a data config of each shape and basis, to compose a cascade with
DATA_OF = {
    ("stream", basis): f"gross144_prod_onebit4_r1000_dep2e-3_lossy_{basis}"
    for basis in "XZ"
} | {
    ("full_shot", basis): f"gross144_prod_onebit4_r12_dep1e-3_lossy_{basis}"
    for basis in "XZ"
}
#: how a cascade config names its data config's basis
BASIS = "${data.params.memory_basis}"


@pytest.fixture(scope="module", autouse=True)
def _bash_5_1() -> None:
    done = subprocess.run(
        ["bash", "-c", "echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"],
        capture_output=True,
        text=True,
        check=True,
    )
    major, minor = (int(v) for v in done.stdout.split())
    if (major, minor) < (5, 1):
        pytest.skip(
            f"the launch scripts need bash 5.1 or later, this is {major}.{minor}"
        )


def shell(script: Path, lines: str) -> list[str]:
    """
    Run shell lines with the functions and variables of a launch script.

    Args:
        script: The launch script, sourced with its `plan` phase (its output
            discarded) from the repository root, its knobs at their defaults.
        lines: The lines to run after it.

    Returns:
        Their output's lines.

    """
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env |= {"MODAL": "false", "PYTHON": "false", "DRY_RUN": "1"}
    done = subprocess.run(
        ["bash", "-c", f'source "$1" plan >/dev/null; {lines}', "launch", str(script)],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_the_shell_s_shard_budget_is_qec_atom_s() -> None:
    from qec_atom.data import lmdb_writer

    (budget,) = shell(FULL_SHOT, 'echo "$SHARD_BYTES"')
    assert int(budget) == lmdb_writer._MAX_SHARD_BYTES


#: (items, seconds per item, bytes per item) where the byte budget binds the
#: shard size and no datagen reaches the container cap: a full shot's bytes and
#: streams of 1e3 to 1e6 rounds
SIZES = [
    (1_200_000_000, 0.001, 1032),
    (60_000_000, 0.001, 1100),
    (3_000_000, 0.001, 1100),
    (100_000, 0.001, 1100),
    (14_000_000, 0.001, 61_500),
    (400_000, 0.001, 615_000),
    (40_000, 0.001, 6_150_000),
    (1_200, 0.001, 61_500_000),
]


def test_the_shell_s_datagen_plan_is_the_one_deploy_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The shell's `datagen_size` and deploy's shard split give one shard count.

    Checked where QEC-Atom's byte budget binds the shard size.
    """
    from qec_atom.data import lmdb_writer

    from deploy import datagen

    lines = shell(
        FULL_SHOT, "; ".join(f"datagen_size {n} {t} {b}" for n, t, b in SIZES)
    )
    for (n, _, b), line in zip(SIZES, lines, strict=True):
        shards, per, _, _, flag = line.split()
        assert flag == "-", (n, b, line)
        monkeypatch.setattr(datagen, "bytes_per_entry", lambda entry_size, b=b: b)
        plan = datagen.split_shards(n, 1, math.ceil(n / int(per)))
        assert len(plan) == int(shards), (n, b, line)
        assert max(plan) * b <= lmdb_writer._MAX_SHARD_BYTES, (n, b, line)


def test_the_shell_reads_each_data_config_as_hydra_composes_it() -> None:
    """The two keys the shell reads off a data config: its size and its path."""
    reads = '"$(data_value "$d" num_shots)" "$(data_value "$d" path)"'
    line = f'for d in {" ".join(DATA)}; do printf "%s|%s\\n" {reads}; done'
    differ = {}
    for data, read in zip(DATA, shell(FULL_SHOT, line), strict=True):
        cfg = composed([f"data={data}"]).data
        want = [cfg.num_shots, cfg.path]
        if read.split("|") != [str(v) for v in want]:
            differ[data] = (read, want)
    assert not differ, differ


def _ml_files(names: list[str]) -> set[str]:
    """
    The files under `checkpoints/` the ML configs `names` name (a checkpoint, a
    gauge fixing); a name with no ML config names none.
    """
    import json

    from deploy import build

    files: set[str] = set()
    for path in (build.ML_CONFIG_DIR / f"{name}.json" for name in names):
        if path.is_file():
            raw = json.loads(path.read_text())
            files |= {
                value
                for value in raw.values()
                if isinstance(value, str) and value.startswith("checkpoints/")
            }
    return files


def test_the_shell_names_each_cascade_s_ml_configs_and_their_files() -> None:
    """
    The shell's `has_ml` and `ml_configs` match the composed cascade's ML entries.

    A cascade is checked on each basis its ML configs exist for.
    """
    from deploy import build

    reads = 'if has_ml "$c"; then echo "yes|$(ml_configs "$c")"; else echo "no|"; fi'
    lines = shell(FULL_SHOT, f"for c in {' '.join(CASCADES)}; do {reads}; done")
    differ, checked = {}, set()
    for cascade, line in zip(CASCADES, lines, strict=True):
        has, names = line.split("|")
        shape = composed([f"cascade={cascade}"]).cascade.shape
        for basis in "XZ":
            cfg = composed([f"data={DATA_OF[shape, basis]}", f"cascade={cascade}"])
            ml = sorted(
                {
                    e.config
                    for e in cfg.cascade.entries
                    if e._target_ == "deploy.build.ml_stage"
                }
            )
            if not all((build.ML_CONFIG_DIR / f"{n}.json").is_file() for n in ml):
                continue
            checked.add(cascade)
            read = sorted(name.replace(BASIS, basis) for name in names.split())
            got = (has == "yes", read, _ml_files(read))
            want = (bool(ml), ml, set(build.ml_files(cfg)))
            if got != want:
                differ[cascade, basis] = (got, want)
    assert checked == set(CASCADES), set(CASCADES) - checked
    assert not differ, differ


def _modal_app_literal(name: str) -> str:
    """
    The string `deploy/modal_app.py` binds to `name`: a constant, or the first
    argument of the call it assigns (read from its syntax tree, so `modal` is
    not imported).
    """
    tree = ast.parse((ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Call) and value.args:
                value = value.args[0]
            assert isinstance(value, ast.Constant) and isinstance(value.value, str)
            return value.value
    raise AssertionError(f"deploy/modal_app.py binds no {name}")


def test_the_shell_s_volumes_and_run_root_are_deploy_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DECODE_DATA_VOLUME", raising=False)
    runs, data, run_root = shell(
        FULL_SHOT, 'echo "$RUNS_VOL"; echo "$DATA_VOLUME"; echo "$RUN_ROOT"'
    )
    assert runs == _modal_app_literal("runs_volume")
    assert data == _modal_app_literal("DEFAULT_DATA_VOLUME")
    assert data == composed(["launcher=modal"]).launcher.data_volume
    assert run_root == composed([]).run_root


def test_each_reusing_cascade_shares_the_lead_s_first_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Each cascade of `REUSE_CASCADES` has the lead's first entry key.

    Deploy reuses a run only from the entries two cascades share.
    """
    from deploy import build, keys

    # the keys' checkpoint hash: the path stands in for the bytes, the same file
    # for every cascade that names it
    monkeypatch.setattr(build, "_sha256", lambda path: str(path))
    (listed,) = shell(FULL_SHOT, 'echo "$REUSE_CASCADES"')
    lead, *others = listed.split()
    assert others, listed
    for basis in "XZ":
        data = f"data={DATA_OF['full_shot', basis]}"
        first = keys.entry_keys(composed([data, f"cascade={lead}"]))[0]
        for cascade in others:
            key = keys.entry_keys(composed([data, f"cascade={cascade}"]))[0]
            assert key == first, (basis, cascade, key, first)


#: the paper eval run's data configs: (rounds, level, basis), full shots at 12 rounds
PRODUCTION = [
    m.groups()
    for m in map(
        re.compile(r"gross144_prod_onebit4_r(\d+)_dep(.+)_lossy_([XZ])").fullmatch, DATA
    )
    if m
]


def test_the_shell_s_levels_are_the_production_data_configs() -> None:
    """
    The scripts' levels (`level_of`, `bp_ms`, `bp_first_pair_ms`) match the
    production data configs.

    A level missing from a cost table would size its runs wrongly with no error.
    """
    streams = {(level, int(r)) for r, level, _ in PRODUCTION if r != "12"}
    full_shots = {level for r, level, _ in PRODUCTION if r == "12"}
    stream = shell(
        STREAMS, 'echo "$ALL_LEVELS"; for l in $ALL_LEVELS; do level_of "$l"; done'
    )
    of_shell = {}
    for level, line in zip(stream[0].split(), stream[1:], strict=True):
        p, rounds = line.split()
        of_shell[level, int(rounds)] = float(p)
    assert set(of_shell) == streams
    for (level, rounds), p in of_shell.items():
        data = composed([f"data=gross144_prod_onebit4_r{rounds}_dep{level}_lossy_X"])
        assert data.data.params.num_rounds == rounds, level
        assert p == data.data.noise.p_dep_two, level
    (levels, bp_first, *costs) = shell(
        FULL_SHOT,
        'echo "$ALL_LEVELS"; echo "$BP_FIRST"; for l in $ALL_LEVELS; do '
        'echo "ms=$(bp_ms "$l" ml5_relay1ms_ml_full_shot_lossy)" '
        '$(for c in $BP_FIRST; do echo "pair=$(bp_first_pair_ms "$l" "$c")"; done); '
        "done",
    )
    assert sorted(levels.split()) == sorted(full_shots)
    assert bp_first.split(), "the full-shot script lists no BP-first cascade"
    for level, line in zip(levels.split(), costs, strict=True):
        ms, *pairs = (token.split("=", 1)[1] for token in line.split())
        assert ms and float(ms) > 0, f"bp_ms has no figure for level {level}: {line}"
        assert len(pairs) == len(bp_first.split()), line
        assert all(pairs), f"bp_first_pair_ms has no figure for level {level}: {line}"
