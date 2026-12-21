"""
The paper eval run's launch scripts (`scripts/launch_gross144_lossy_*.sh` and
`scripts/launch_lib.sh`): run selection, eval command lines, relaunch skips, and
the guards that keep a `RUN_TAG` to the runs of one clean commit.

Nothing here can start a run: the scripts are sourced with their `plan` phase,
`modal` and `python` are stand-ins (`MODAL`, `PYTHON`) over local folders, and
the eval waves run with `DRY_RUN=1`.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
FULL_SHOT = SCRIPTS / "launch_gross144_lossy_full_shot.sh"
STREAMS = SCRIPTS / "launch_gross144_lossy_streams.sh"
LIB = SCRIPTS / "launch_lib.sh"
RUNS_VOLUME = "qec-blt-runs"
TAG = "paper-eval-v1"
FULL_SHOT_LEVELS = "5e-4 7e-4 1e-3 1p25e-3 1p5e-3 2e-3 2p5e-3 3e-3".split()
LEAD = "ml5_relay8ms_ml_full_shot_lossy"
REUSING = [
    "ml5_relay4ms_ml_full_shot_lossy",
    "ml5_relay2ms_ml_full_shot_lossy",
    "ml5_relay1ms_ml_full_shot_lossy",
    "ml_only_full_shot_lossy",
]
BP_FIRST = ["bp_relay8ms_ml_full_shot_lossy", "bp_relay1ms_ml_full_shot_lossy"]
#: the stream levels and the rounds of their streams
STREAM_LEVELS = {
    "5e-4": 1000000,
    "7e-4": 100000,
    "1e-3": 100000,
    "1p25e-3": 10000,
    "1p5e-3": 10000,
    "2e-3": 1000,
    "2p5e-3": 1000,
}
STREAM_CASCADES = [
    "ml_only_window_lossy",
    "ml5_relay1ms_ml_window_lossy",
    "ml5_relay8ms_ml_window_lossy",
]
JOINT, NO_OSD = "ml_only_joint_window_lossy", "ml_only_no_osd_window_lossy"

#: `modal volume ls|get|put` over the folders `$FAKE_MODAL_ROOT/<volume>`;
#: every call is logged, anything else fails
FAKE_MODAL = r"""#!/usr/bin/env bash
root=${FAKE_MODAL_ROOT:?}
echo "$*" >>"$root/modal_calls.log"
[[ $1 == volume ]] || exit 99
verb=$2
shift 2
case $verb in
  ls) [[ $1 != --json ]] || exit 99; [[ -e $root/$1/$2 ]] ;;
  get) [[ $1 != --force ]] || shift; [[ -f $root/$1/$2 ]] && cp "$root/$1/$2" "$3" ;;
  put)
    [[ $1 != --force ]] || exit 99
    [[ ! -e $root/$1/$3 ]] || exit 1
    mkdir -p "$(dirname "$root/$1/$3")" && cp "$2" "$root/$1/$3" ;;
  *) exit 99 ;;
esac
"""
FAKE_PYTHON = """#!/usr/bin/env bash
echo "$*" >>"${FAKE_MODAL_ROOT:?}/python_calls.log"
exit 97
"""
#: the knobs the scripts read from the environment, left unset unless a test sets
#: them
KNOBS = (
    "LEVELS BASES CASCADES RUN_TAG REUSE_LEAD REUSE_CASCADES BP_FIRST_SHOTS "
    "BP_FIRST_START ABLATION_LEVEL DATA_VOLUME MAX_GPUS GPU PART_ITEMS "
    "ITEMS_PER_CONTAINER TIMEOUT_S RETRIES GET_PARALLEL CONTAINER_SECONDS "
    "SHOT_SECONDS STREAM_SECONDS DATAGEN_CPUS DATAGEN_MINUTES DATAGEN_STARTUP_S "
    "DATAGEN_MAX_CONTAINERS DATAGEN_TIMEOUT_S"
).split()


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


@pytest.fixture
def fake(tmp_path: Path) -> Path:
    """The stand-ins' folder: `modal`, `python`, the Volumes and the call logs."""
    root = tmp_path / "fake"
    (root / "tmp").mkdir(parents=True)
    for name, body in (("modal", FAKE_MODAL), ("python", FAKE_PYTHON)):
        (root / name).write_text(body)
        (root / name).chmod(0o755)
    return root


def _env(fake: Path, **knobs: str) -> dict[str, str]:
    """
    The caller's environment without the scripts' knobs and git's own
    variables (a `GIT_DIR` or `GIT_CONFIG_GLOBAL` would point the scripts' git
    at another repository or configuration), with the stand-ins and `knobs`.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in KNOBS and not k.startswith("GIT_")
    }
    return env | {
        "MODAL": str(fake / "modal"),
        "PYTHON": str(fake / "python"),
        "FAKE_MODAL_ROOT": str(fake),
        "TMPDIR": str(fake / "tmp"),
        "DRY_RUN": "1",
        **knobs,
    }


def _sourced(
    script: Path, fake: Path, call: str, **knobs: str
) -> subprocess.CompletedProcess[str]:
    """
    Source `script` with its `plan` phase (its output to a file), then run the
    shell line `call` with its functions.
    """
    line = f'source "$1" plan >"$FAKE_MODAL_ROOT/plan.txt"; {call}'
    return subprocess.run(
        ["bash", "-c", line, "launch", str(script)],
        cwd=ROOT,
        env=_env(fake, **knobs),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        start_new_session=True,
    )


def _num_shots(data: str) -> int:
    raw = yaml.safe_load(
        (ROOT / "deploy" / "conf" / "data" / f"{data}.yaml").read_text()
    )
    return int(raw["num_shots"])


def _bp_first_dir(data: str, cascade: str, start: int) -> str:
    """
    A BP-first run's directory below the runs root: a run that starts past
    item 0 has one of its own, so it never resumes the shards of the run before
    it.
    """
    return f"production/{TAG}/{data}/{cascade}" + (f"_from{start}" if start else "")


def _runs(
    script: Path, fake: Path, **knobs: str
) -> dict[tuple[str, str], tuple[int, int, str]]:
    """The script's `runs`: `(data, cascade) -> (start, stop, run directory)`."""
    done = _sourced(script, fake, "runs", **knobs)
    assert done.returncode == 0, done.stderr
    out = {}
    for line in done.stdout.splitlines():
        _, _, data, cascade, start, stop, run = line.split()
        out[data, cascade] = (int(start), int(stop), run)
    return out


def _launches(stderr: str) -> list[tuple[int, list[str]]]:
    """The eval launches a dry run logged, in order: `(weight, command words)`."""
    found = []
    for line in stderr.splitlines():
        match = re.search(r"\+ \[eval_\S+\] \(holds (\d+) of \d+\) (.*)$", line)
        if match:
            found.append((int(match.group(1)), match.group(2).split()))
    return found


def _args(words: list[str]) -> dict[str, str]:
    return dict(w.split("=", 1) for w in words if "=" in w)


def _eval(
    script: Path, fake: Path, call: str = "eval_launch", **knobs: str
) -> list[tuple[int, dict[str, str], list[str]]]:
    """
    The eval launches of a dry run of `call`: `(weight, key=value arguments,
    command words)`, in order; no `python` called.
    """
    done = _sourced(script, fake, call, **knobs)
    assert done.returncode == 0, done.stderr
    assert not (fake / "python_calls.log").exists()
    return [(w, _args(words), words) for w, words in _launches(done.stderr)]


def _finished(fake: Path, run: str, items: int) -> None:
    """A run's summary on the runs Volume, of the items the launch plans for it."""
    path = fake / RUNS_VOLUME / run / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(f'{{"num_streams": {items}}}')


# --- which runs, which items -------------------------------------------------


def test_the_full_shot_script_runs_every_cascade_and_bp_first_on_the_first_10m_shots(
    fake: Path,
) -> None:
    # Act
    runs = _runs(FULL_SHOT, fake)
    # Assert
    cascades = [LEAD, *REUSING, BP_FIRST[0]]
    datasets = [
        f"gross144_prod_onebit4_r12_dep{level}_lossy_{basis}"
        for level in FULL_SHOT_LEVELS
        for basis in ("Z", "X")
    ]
    assert set(runs) == {(d, c) for d in datasets for c in cascades}
    for (data, cascade), (start, stop, run) in runs.items():
        size = _num_shots(data)
        if cascade in BP_FIRST:
            want = (0, min(size, 10_000_000), _bp_first_dir(data, cascade, 0))
            assert (start, stop, run) == want, data
        else:
            assert (start, stop, run) == (0, size, f"production/{TAG}/{data}/{cascade}")
    # the first 10M of a larger dataset, all of a smaller one
    assert (
        runs["gross144_prod_onebit4_r12_dep1e-3_lossy_Z", BP_FIRST[0]][1] == 10_000_000
    )
    assert _num_shots("gross144_prod_onebit4_r12_dep1p5e-3_lossy_Z") < 10_000_000


@pytest.mark.parametrize(
    ("start", "shots"),
    [("10000000", "20000000"), ("2000000", ""), ("0", "3000000")],
)
def test_bp_first_start_and_shots_set_the_items_of_the_bp_first_runs_alone(
    fake: Path, start: str, shots: str
) -> None:
    # Act
    runs = _runs(
        FULL_SHOT,
        fake,
        CASCADES=" ".join([LEAD, *BP_FIRST]),
        BP_FIRST_START=start,
        BP_FIRST_SHOTS=shots,
    )
    # Assert: a BP-first run whose start reaches its stop is dropped; one that
    # starts past item 0 decodes into a directory of its own
    for level in FULL_SHOT_LEVELS:
        for basis in ("Z", "X"):
            data = f"gross144_prod_onebit4_r12_dep{level}_lossy_{basis}"
            size = _num_shots(data)
            assert runs[data, LEAD] == (0, size, f"production/{TAG}/{data}/{LEAD}")
            stop = size if not shots else min(size, int(shots))
            for cascade in BP_FIRST:
                want = (
                    (int(start), stop, _bp_first_dir(data, cascade, int(start)))
                    if int(start) < stop
                    else None
                )
                assert runs.get((data, cascade)) == want


@pytest.mark.parametrize("ablation_level", [None, "2e-3"])
def test_the_stream_script_runs_the_ablations_at_their_level_alone(
    fake: Path, ablation_level: str | None
) -> None:
    # Act
    knobs = {} if ablation_level is None else {"ABLATION_LEVEL": ablation_level}
    runs = _runs(STREAMS, fake, **knobs)
    # Assert: the joint model is trained for Z only
    at = ablation_level or "1e-3"
    want = set()
    for level, rounds in STREAM_LEVELS.items():
        for basis in ("Z", "X"):
            data = f"gross144_prod_onebit4_r{rounds}_dep{level}_lossy_{basis}"
            want |= {(data, c) for c in STREAM_CASCADES}
            if level == at:
                want.add((data, NO_OSD))
                if basis == "Z":
                    want.add((data, JOINT))
    assert set(runs) == want
    for (data, cascade), run in runs.items():
        assert run == (0, _num_shots(data), f"production/{TAG}/{data}/{cascade}")


def test_a_selection_narrows_to_the_named_levels_bases_and_cascades(fake: Path) -> None:
    runs = _runs(
        STREAMS,
        fake,
        LEVELS="2e-3",
        BASES="X",
        CASCADES="ml5_relay8ms_ml_window_lossy",
        RUN_TAG="other",
    )
    data = "gross144_prod_onebit4_r1000_dep2e-3_lossy_X"
    assert runs == {
        (data, "ml5_relay8ms_ml_window_lossy"): (
            0,
            _num_shots(data),
            f"production/other/{data}/ml5_relay8ms_ml_window_lossy",
        )
    }


@pytest.mark.parametrize(
    ("knobs", "message"),
    [
        ({"CASCADES": "ml_only_window_lossy"}, "CASCADES may list only"),
        ({"LEVELS": "1e-2"}, "LEVELS may list only"),
        ({"RUN_TAG": "a/b"}, "RUN_TAG must match"),
        ({"BP_FIRST_START": "-1"}, "BP_FIRST_START must be"),
    ],
)
def test_a_knob_outside_its_values_is_refused(
    fake: Path, knobs: dict[str, str], message: str
) -> None:
    done = _sourced(FULL_SHOT, fake, "runs", **knobs)
    assert done.returncode == 2 and message in done.stderr
    assert not done.stdout


# --- the eval command lines and the skip rule ------------------------------------


def test_eval_runs_the_lead_first_then_the_rest_every_run_with_reuse(
    fake: Path,
) -> None:
    # Act: one dataset; no run finished
    launches = _eval(FULL_SHOT, fake, LEVELS="1e-3", BASES="Z")
    # Assert
    data = "gross144_prod_onebit4_r12_dep1e-3_lossy_Z"
    cascades = [args["cascade"] for _, args, _ in launches]
    assert cascades == [LEAD, *REUSING, BP_FIRST[0]]
    for weight, args, words in launches:
        assert words[0] == "run_at_commit" and words[1] == str(fake / "python")
        assert words[2:5] == ["-m", "deploy.main", "job=eval"]
        assert args["data"] == data and args["job.reuse"] == "true"
        assert (
            args["launcher.confirmed"] == "true" and args["job.part_items"] == "1000000"
        )
        # with no finished lead, a run holds its containers
        assert weight == int(args["launcher.containers"])
        assert "job.reuse_containers" not in args
        if args["cascade"] in BP_FIRST:
            # the stop is an index of the dataset, read as such by deploy.jobs
            assert args["job.num_eval"] == "10000000"
            assert "job.eval_start" not in args
        else:
            run = f"runs/production/{TAG}/{data}/{args['cascade']}"
            assert args["hydra.run.dir"] == run
            assert "job.num_eval" not in args and "job.eval_start" not in args


@pytest.mark.parametrize(
    ("level", "knobs", "named"),
    [
        (
            "1e-3",
            {"BP_FIRST_START": "10000000", "BP_FIRST_SHOTS": "20000000"},
            {"job.eval_start": "10000000", "job.num_eval": "20000000"},
        ),
        ("1p5e-3", {"BP_FIRST_START": "1000000"}, {"job.eval_start": "1000000"}),
        ("1p5e-3", {}, {}),
        ("1p5e-3", {"BP_FIRST_START": "5000000"}, None),
    ],
)
def test_a_bp_first_eval_names_its_start_and_its_absolute_stop(
    fake: Path, level: str, knobs: dict[str, str], named: dict[str, str] | None
) -> None:
    # Act: the 5M-shot dataset at 1p5e-3, the 60M one at 1e-3, with the lead
    # beside, so the selection is never empty
    cascades = f"{LEAD} {BP_FIRST[0]}"
    launches = _eval(
        FULL_SHOT, fake, LEVELS=level, BASES="Z", CASCADES=cascades, **knobs
    )
    # Assert: no launch for a range with nothing in it; a range that starts
    # past item 0 decodes into a directory of its own
    bp = [args for _, args, _ in launches if args["cascade"] == BP_FIRST[0]]
    if named is None:
        assert bp == []
        return
    (args,) = bp
    assert {
        k: v for k, v in args.items() if k in ("job.eval_start", "job.num_eval")
    } == named
    data = f"gross144_prod_onebit4_r12_dep{level}_lossy_Z"
    start = int(knobs.get("BP_FIRST_START", "0"))
    assert args["hydra.run.dir"] == "runs/" + _bp_first_dir(data, BP_FIRST[0], start)


def test_a_run_with_a_summary_on_the_runs_volume_is_not_launched_again(
    fake: Path,
) -> None:
    # Arrange: of one stream dataset's three runs, one finished
    data = "gross144_prod_onebit4_r1000_dep2e-3_lossy_Z"
    _finished(fake, f"production/{TAG}/{data}/ml_only_window_lossy", _num_shots(data))
    # Act
    launches = _eval(STREAMS, fake, LEVELS="2e-3", BASES="Z")
    # Assert
    assert [args["cascade"] for _, args, _ in launches] == STREAM_CASCADES[1:]
    for _, args, _ in launches:
        assert (
            args["hydra.run.dir"] == f"runs/production/{TAG}/{data}/{args['cascade']}"
        )
        assert "job.reuse" not in args


def test_a_stream_run_is_one_part_a_rank_at_1000_streams_a_container(
    fake: Path,
) -> None:
    # Act
    launches = _eval(STREAMS, fake)
    # Assert: PART_ITEMS exceeds every rank's share, so a rank is one part
    assert launches
    for _, args, _ in launches:
        streams = _num_shots(args["data"])
        assert args["job.part_items"] == "4096"
        assert args["launcher.containers"] == str(-(-streams // 1000))
        assert 4096 >= -(-streams // int(args["launcher.containers"]))


def test_the_rest_reuses_a_finished_lead_at_its_own_container_count(
    fake: Path,
) -> None:
    # Arrange: the lead finished on the dataset
    data = "gross144_prod_onebit4_r12_dep1e-3_lossy_Z"
    _finished(fake, f"production/{TAG}/{data}/{LEAD}", _num_shots(data))
    # Act
    launches = _eval(FULL_SHOT, fake, LEVELS="1e-3", BASES="Z")
    # Assert: the lead is not run again; a reusing run holds the containers
    # it names, fewer than its count without reuse (the ML entry's shots are
    # not decoded again), a BP-first run (no shared prefix) its full count
    assert [args["cascade"] for _, args, _ in launches] == [*REUSING, BP_FIRST[0]]
    for weight, args, _ in launches:
        if args["cascade"] in REUSING:
            assert weight == int(args["job.reuse_containers"])
            assert weight < int(args["launcher.containers"])
        else:
            assert "job.reuse_containers" not in args
            assert weight == int(args["launcher.containers"])


def test_without_a_lead_every_run_starts_in_one_wave_without_reuse(fake: Path) -> None:
    launches = _eval(FULL_SHOT, fake, LEVELS="1e-3", BASES="Z", REUSE_LEAD="")
    assert {args["cascade"] for _, args, _ in launches} == {LEAD, *REUSING, BP_FIRST[0]}
    assert all("job.reuse" not in args for _, args, _ in launches)


#: a `python` whose every call logs the start and end of its cascade's launch
#: and takes a second between them
TIMED_PYTHON = """#!/usr/bin/env bash
for arg; do [[ $arg != cascade=* ]] || cascade=${arg#cascade=}; done
echo "start $cascade" >>"${FAKE_MODAL_ROOT:?}/order.log"
sleep 1
echo "end $cascade" >>"$FAKE_MODAL_ROOT/order.log"
"""


def test_the_rest_starts_only_once_every_lead_has_ended(fake: Path) -> None:
    # Arrange: launches that are started, not logged, and room for every run at
    # once, so only the waves keep a run waiting
    python = fake / "timed_python"
    python.write_text(TIMED_PYTHON)
    python.chmod(0o755)
    steps = 'LOG_DIR=$FAKE_MODAL_ROOT/logs; run_at_commit() { "$@"; }; eval_launch'
    # Act
    done = _sourced(
        FULL_SHOT,
        fake,
        steps,
        DRY_RUN="0",
        PYTHON=str(python),
        MAX_GPUS="1000000",
        LEVELS="1e-3",
        BASES="Z X",
        CASCADES=f"{LEAD} {REUSING[0]}",
    )
    # Assert
    assert done.returncode == 0, done.stderr
    order = (fake / "order.log").read_text().splitlines()
    assert sorted(order) == sorted(
        f"{event} {c}" for event in ("start", "end") for c in (LEAD, REUSING[0]) * 2
    )
    last_lead_end = max(i for i, e in enumerate(order) if e == f"end {LEAD}")
    first_rest_start = order.index(f"start {REUSING[0]}")
    assert last_lead_end < first_rest_start, order


def _names(stderr: str) -> list[str]:
    """The names of the launches and foreground commands a run logged, in order."""
    return re.findall(r"\+ \[(\S+)\]", stderr)


def test_an_eval_launch_uploads_once_per_basis_and_ml_configs_before_the_runs(
    fake: Path,
) -> None:
    # Act: the eval phase past its commit checks, at the ablations' level, where
    # the joint and no-OSD ablations name ML configs of their own
    done = _sourced(
        STREAMS,
        fake,
        "check_tag_commit() { :; }; launch_main eval",
        LEVELS="1e-3",
        BASES="Z X",
    )
    # Assert: one upload per basis and set of ML configs, its first run's
    # cascade named, every upload before the first eval
    assert done.returncode == 0, done.stderr
    assert not (fake / "python_calls.log").exists()
    names = _names(done.stderr)
    uploads = [n for n in names if n.startswith("upload_")]
    assert uploads == [
        f"upload_memZ_{STREAM_CASCADES[0]}",
        f"upload_memZ_{JOINT}",
        f"upload_memZ_{NO_OSD}",
        f"upload_memX_{STREAM_CASCADES[0]}",
        f"upload_memX_{NO_OSD}",
    ]
    first_eval = min(i for i, n in enumerate(names) if n.startswith("eval_"))
    assert names.index(uploads[-1]) < first_eval


def test_a_dataset_on_the_data_volume_is_not_sampled_again(fake: Path) -> None:
    # Arrange: the Z dataset is on the data Volume, the X one is not
    data = "gross144_prod_onebit4_r1000_dep2e-3_lossy_{}"
    path = yaml.safe_load(
        (ROOT / "deploy" / "conf" / "data" / f"{data.format('Z')}.yaml").read_text()
    )["path"]
    meta = fake / "qec-blt-eval-data" / path / "meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{}")
    # Act
    done = _sourced(STREAMS, fake, "data_launch", LEVELS="2e-3", BASES="Z X")
    # Assert
    assert done.returncode == 0, done.stderr
    assert f"have {path}" in done.stderr
    assert _names(done.stderr) == [f"datagen_{data.format('X')}"]


# --- the tag's commit -------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(repo.parent),
            "GIT_CONFIG_NOSYSTEM": "1",
        },
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A clean git checkout with one commit, laid out as the scripts expect."""
    path = tmp_path / "repo"
    (path / "deploy").mkdir(parents=True)
    (path / "deploy" / "main.py").write_text("")
    _git(path, "init", "-q")
    _git(path, "add", "deploy/main.py")
    _git(path, "commit", "-qm", "one")
    return path


def _guarded(
    repo: Path, fake: Path, steps: str, dry_run: str = "0"
) -> subprocess.CompletedProcess[str]:
    """`launch_lib.sh` sourced in `repo` with a minimal caller, then `steps`."""
    caller = (
        "ALL_LEVELS=a DEFAULT_LEVELS=a ALL_CASCADES=c DEFAULT_CASCADES=c "
        "DEFAULT_RUN_TAG=t DEFAULT_PART_ITEMS=1 ITEM=shot DEFAULT_ITEMS_PER_CONTAINER=1"
    )
    env = _env(fake, DRY_RUN=dry_run, RUN_TAG=TAG)
    env |= {"HOME": str(repo.parent), "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(
        ["bash", "-c", f'{caller}; source "$1"; {steps}', "guard", str(LIB)],
        cwd=repo,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        start_new_session=True,
    )


def _record(fake: Path, commit: str) -> None:
    path = fake / RUNS_VOLUME / "production" / TAG / "commit"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(commit + "\n")


def test_a_clean_tree_starts_a_new_tag_and_records_its_commit(
    repo: Path, fake: Path
) -> None:
    # Act
    done = _guarded(
        repo, fake, 'check_tag_commit; echo "new=$TAG_IS_NEW"; record_tag_commit'
    )
    # Assert
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "new=1"
    recorded = fake / RUNS_VOLUME / "production" / TAG / "commit"
    assert recorded.read_text().strip() == _git(repo, "rev-parse", "HEAD")


def test_a_tag_at_this_commit_goes_on_and_is_not_recorded_again(
    repo: Path, fake: Path
) -> None:
    _record(fake, _git(repo, "rev-parse", "HEAD"))
    done = _guarded(
        repo, fake, 'check_tag_commit; echo "new=$TAG_IS_NEW"; record_tag_commit'
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "new=0"
    assert not any(
        "put" in c for c in (fake / "modal_calls.log").read_text().splitlines()
    )


@pytest.mark.parametrize("change", ["edited", "untracked"])
def test_a_dirty_tree_is_refused(repo: Path, fake: Path, change: str) -> None:
    # Arrange
    name = "deploy/main.py" if change == "edited" else "notes.txt"
    (repo / name).write_text("changed")
    # Act
    done = _guarded(repo, fake, "check_tag_commit; echo checked")
    # Assert
    assert done.returncode == 2
    assert "the working tree is dirty" in done.stderr and "checked" not in done.stdout


def test_a_tag_of_another_commit_is_refused(repo: Path, fake: Path) -> None:
    # Arrange
    other = "0" * 40
    _record(fake, other)
    # Act
    done = _guarded(repo, fake, "check_tag_commit; echo checked")
    # Assert
    head = _git(repo, "rev-parse", "HEAD")
    assert done.returncode == 2 and "checked" not in done.stdout
    assert f"holds the runs of commit {other}" in done.stderr and head in done.stderr


def test_a_tag_with_runs_and_no_commit_record_is_refused(
    repo: Path, fake: Path
) -> None:
    run = fake / RUNS_VOLUME / "production" / TAG / "some_data" / "some_cascade"
    run.mkdir(parents=True)
    done = _guarded(repo, fake, "check_tag_commit; echo checked")
    assert done.returncode == 2 and "checked" not in done.stdout
    assert "holds runs but no commit record" in done.stderr


def test_a_dry_run_logs_a_refusal_and_goes_on(repo: Path, fake: Path) -> None:
    (repo / "notes.txt").write_text("changed")
    done = _guarded(repo, fake, "check_tag_commit; echo checked", dry_run="1")
    assert done.returncode == 0 and done.stdout.strip() == "checked"
    assert (
        "would be refused" in done.stderr and "the working tree is dirty" in done.stderr
    )


@pytest.mark.parametrize("change", [None, "edited", "untracked", "committed"])
def test_a_submission_is_made_only_while_the_tree_is_clean_at_the_tag_s_commit(
    repo: Path, fake: Path, change: str | None
) -> None:
    # Arrange: the check passed; then, before the submission, the tree changes
    if change == "committed":
        steps = (
            "echo more >>deploy/main.py; git -c user.name=test "
            "-c user.email=test@example.invalid commit -qam two"
        )
    elif change == "edited":
        steps = "echo more >>deploy/main.py"
    elif change == "untracked":
        steps = "echo more >notes.txt"
    else:
        steps = "true"
    # Act
    done = _guarded(
        repo,
        fake,
        f"check_tag_commit; head=$HEAD_COMMIT; {steps}; "
        "status=0; run_at_commit touch submitted || status=$?; "
        'echo "status=$status head=$head"',
    )
    # Assert
    assert done.returncode == 0, done.stderr
    status, head = (v.split("=")[1] for v in done.stdout.split())
    if change is None:
        assert status == "0" and (repo / "submitted").is_file()
        return
    assert status == "1" and not (repo / "submitted").exists()
    assert (
        f"not submitted: the working tree is no longer clean at commit {head}"
        in done.stderr
    )
