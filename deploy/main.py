"""
The command line: compose the config, then run the job here or submit it to Modal.

    python -m deploy.main job=eval data=<data> cascade=<cascade>
    python -m deploy.main job=eval ... launcher.gpus=[0,1]     # one process per GPU
    python -m deploy.main job=latency data=<data> cascade=<cascade>
    python -m deploy.main job=datagen data=<data>
    python -m deploy.main job=eval ... launcher=modal          # asks for a typed yes
    python -m deploy.main job=upload data=<data> cascade=<cascade> launcher=modal
    python -m deploy.main job=bp_comparison job.circuit=onebit4 job.shots=2000 ...

`launcher=modal` reads this checkout's git record (refusing without one), prints a
plan with the shas, the dirty state and the checkpoint files to upload, and submits
only after `yes` is typed on an interactive terminal, or at once with
`launcher.confirmed=true`. `job=upload` (Modal only) uploads the cascade's missing
and changed checkpoint files and starts no container.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from decoder_eval.results import reduce
from deploy import bp_comparison, build, checkpoints, datagen, jobs, reuse

__all__ = [
    "launch",
    "launch_local",
    "launch_modal",
    "main",
    "modal_plan",
    "rank_commands",
]

log = logging.getLogger(__name__)

#: an absolute path, so the entry resolves it however the module was imported
CONF_DIR = Path(__file__).resolve().parent / "conf"
#: exit codes
REFUSED, FAILED = 2, 1
SECONDS_PER_HOUR = 3600
#: the job that only uploads checkpoint files (Modal only)
UPLOAD = "upload"
#: the job that reads BP every few iterations (`deploy/bp_comparison.py`)
BP_COMPARISON = bp_comparison.NAME
#: measured container seconds per shot and variant on an H100, sampling included
BP_COMPARISON_H100_SECONDS = 0.0042
#: overrides a rank subprocess sets itself
_RANK_KEYS = ("rank=", "world=", "launcher.gpus=")


def rank_commands(
    overrides: Sequence[str],
    run_dir: Path,
    gpus: Sequence[int],
    extra: Sequence[str] = (),
) -> list[list[str]]:
    """
    Build each rank subprocess's argv: the parent's overrides, rank, world and run dir.

    Args:
        overrides: The parent's task overrides and its `hydra.searchpath` override.
        run_dir: The parent's run directory, where every rank writes its shards.
        gpus: One GPU index per rank.
        extra: Overrides the parent adds; each replaces the parent's override of
            its key.

    Returns:
        One argv per rank.

    """
    dropped = (*_RANK_KEYS, *(o.split("=")[0].lstrip("+") + "=" for o in extra))
    kept = [*(o for o in overrides if not o.startswith(dropped)), *extra]
    return [
        [
            sys.executable,
            "-m",
            "deploy.main",
            *kept,
            f"rank={rank}",
            f"world={len(gpus)}",
            "launcher.gpus=null",
            f"hydra.run.dir={run_dir}",
            "hydra.output_subdir=null",
            f"hydra.job.name=rank{rank}",
        ]
        for rank in range(len(gpus))
    ]


def _reuse_overrides(cfg: DictConfig) -> list[str]:
    """The overrides that hand the parent's reuse choice to its rank subprocesses."""
    reused = cfg.get("reused")
    if reused is None:
        return []
    part_items = cfg.job.get("part_items")
    return [
        f"reused={{source:'{reused.source}',prefix:{reused.prefix}}}",
        f"job.part_items={'null' if part_items is None else part_items}",
    ]


def _spawn(cfg: DictConfig, run_dir: Path, gpus: Sequence[int]) -> int:
    """Run one subprocess per GPU, wait for all, then reduce once more."""
    hydra_cfg = HydraConfig.get()
    overrides = [
        *hydra_cfg.overrides.task,
        *(o for o in hydra_cfg.overrides.hydra if o.startswith("hydra.searchpath")),
    ]
    commands = rank_commands(overrides, run_dir, gpus, _reuse_overrides(cfg))
    procs = [
        subprocess.Popen(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)})
        for command, gpu in zip(commands, gpus, strict=True)
    ]
    codes = [proc.wait() for proc in procs]
    if any(codes):
        log.error("rank exit codes %s; rerun the failed ranks and reduce again", codes)
        return FAILED
    summary = reduce(
        run_dir,
        num_items=jobs.num_items(cfg),
        num_rounds=int(cfg.data.params.num_rounds),
        first_item=jobs.first_item(cfg),
    )
    return 0 if summary is not None else FAILED


def launch_local(cfg: DictConfig, run_dir: Path) -> int:
    """
    Run the job on this host: rank `cfg.rank`, or one subprocess per GPU.

    With `job.reuse`, the starting process (world 1) first looks for a run to take a
    cascade prefix from (`deploy.reuse`); the GPU list still sets the rank count.

    Args:
        cfg: The composed config.
        run_dir: The run directory.

    Returns:
        The exit code.

    """
    if cfg.job.name == BP_COMPARISON:
        bp_comparison.run_local(cfg, run_dir)
        return 0
    if cfg.world == 1 and cfg.get("reused") is None and reuse.wanted(cfg):
        source = reuse.find(cfg, run_dir, jobs.read_git(build.REPO_ROOT))
        if source is not None:
            cfg, _ = reuse.sized(cfg, source, 1)
    if cfg.world == 1:
        jobs.write_provenance(cfg, run_dir)
    if cfg.job.name == "datagen":
        jobs.datagen(cfg)
    elif cfg.job.name == "latency":
        jobs.latency(cfg, run_dir)
    elif cfg.launcher.gpus:
        return _spawn(cfg, run_dir, list(cfg.launcher.gpus))
    else:
        jobs.eval_rank(cfg, int(cfg.rank), int(cfg.world), run_dir)
    return 0


def _git_lines(git: jobs.GitRecord) -> str:
    """The plan's lines on the shas the run records and the tree's dirty state."""
    shas = f"  git repository {git['repository']}, QEC-Atom {git['qec_atom']}\n"
    if not git["repository_dirty"]:
        return shas + "  working tree clean\n"
    return shas + (
        "  working tree DIRTY: its uncommitted changes go into the image but into "
        "no sha; provenance records repository_dirty=true\n"
    )


def _resume_line(cfg: DictConfig, retries: int) -> str:
    """The plan's line on the parts, the checkpoint and how a rank resumes."""
    part_items = cfg.job.get("part_items")
    size = "one part" if part_items is None else f"parts of {part_items} items"
    retry = (
        "Modal does not retry a failed rank"
        if retries == 0
        else f"Modal starts a failed or timed-out rank again up to {retries} times"
    )
    return (
        f"  each rank writes a shard per part ({size}) and resumes from its "
        "written parts when started again, the part it was decoding from a "
        f"checkpoint saved every {float(cfg.launcher.checkpoint_s):g} s; "
        f"{retry}\n"
    )


def _datagen_lines(cfg: DictConfig) -> str:
    """
    Return the plan's datagen lines: shards, workers, disk size, worst-case CPU-hours.

    Builds the data config's context to size the entries.
    """
    launcher = cfg.launcher
    plan = datagen.plan(cfg, datagen.describe(cfg.data))
    shards, cpus = len(plan.shard_shots), int(launcher.datagen_cpus)
    groups = math.ceil(shards / cpus)
    at_once = min(groups, int(launcher.datagen_containers))
    attempts = 1 + int(launcher.retries)
    hours = launcher.timeout_s / SECONDS_PER_HOUR
    return (
        f"  {shards} shards of at most {max(plan.shard_shots)} streams "
        f"(job.shard_shots {cfg.job.shard_shots}), {plan.disk_bytes / 1e9:.3g} GB "
        "on disk; a rerun keeps every whole shard\n"
        f"  {groups} worker containers of {cpus} CPUs and "
        f"{launcher.datagen_memory_mb} MiB, one sampling process per shard; at "
        f"most {at_once} at once (launcher.datagen_containers "
        f"{launcher.datagen_containers}), {at_once * cpus} CPUs\n"
        f"  worst case {groups} containers x {cpus} CPUs x {hours:g} h x "
        f"(1 + {attempts - 1} retries) = {groups * cpus * hours * attempts:g} "
        "CPU-hours\n"
    )


def _bp_comparison_plan(cfg: DictConfig, run_dir: Path, git: jobs.GitRecord) -> str:
    """The plan of `job=bp_comparison`: one GPU container per basis, no retry."""
    launcher, job = cfg.launcher, cfg.job
    containers = len(bp_comparison.BASES)
    hours = launcher.timeout_s / SECONDS_PER_HOUR
    variants = list(job.variants)
    patches = "with" if bool(job.correlation_patches) else "without"
    if str(job.decoder) == bp_comparison.RELAY:
        relays = bp_comparison.relay_settings(job)
        decodes = sum(len(named) for _, named in relays)
        expected_line = (
            f"  {decodes} relay decodes of every shot ({len(relays)} "
            "configurations x their variants); relay BP's rate is not "
            "measured: time a smoke run first\n"
        )
        read = (
            f"single-pass relay BP for {job.iters} iterations, read at every leg's "
            f"end, configurations {', '.join(s.name for s, _ in relays)}"
        )
    else:
        expected = int(job.shots) * len(variants) * BP_COMPARISON_H100_SECONDS
        expected_line = (
            f"  expected about {expected / SECONDS_PER_HOUR:.2g} container-hours on "
            f"H100 ({BP_COMPARISON_H100_SECONDS * 1e3:g} ms per shot and variant, "
            "measured); scale from a smoke run on another GPU\n"
        )
        read = f"plain BP for {job.iters} iterations read every {job.check_every}"
    return (
        f"Modal app {launcher.app}: job {BP_COMPARISON}, function "
        f"bp_comparison_basis on GPU {launcher.gpu}, {containers} containers "
        "(one per basis), no retry\n"
        f"  timeout {launcher.timeout_s} s ({hours:g} h) per container, "
        f"{launcher.cpus} CPUs and {launcher.memory_mb} MiB each; worst case "
        f"{containers} containers x {hours:g} h = {containers * hours:g} "
        f"GPU-hours of {launcher.gpu}\n"
        f"{expected_line}"
        f"  {job.circuit} at dep {job.dep}, loss {job.loss}: {job.shots} shots, "
        f"half per basis (seeds {job.seed} and {int(job.seed) + 1}), "
        f"{read}, variants {', '.join(variants)}, {patches} correlation patches\n"
        f"  writes {Path(job.out_dir) / bp_comparison.file_name(job)}\n"
        f"  run directory {run_dir}\n"
        f"{_git_lines(git)}"
    )


def modal_plan(cfg: DictConfig, run_dir: Path, git: jobs.GitRecord) -> str:
    """
    Describe what `launcher=modal` would start, for the person who confirms it.

    Args:
        cfg: The composed config with `launcher=modal`.
        run_dir: The local run directory.
        git: The host's git record the run will carry (`jobs.read_git`).

    Returns:
        The plan text.

    """
    launcher = cfg.launcher
    if cfg.job.name == UPLOAD:
        return (
            f"Modal app {launcher.app}: job upload of the checkpoint files the "
            f"cascade's ML entries name (memory {cfg.data.params.memory_basis}) to "
            "the checkpoint Volume; starts no container\n"
            f"{_git_lines(git)}"
        )
    if cfg.job.name == BP_COMPARISON:
        return _bp_comparison_plan(cfg, run_dir, git)
    items = cfg.data.num_shots
    if cfg.job.get("num_eval") is not None:
        items = min(items, cfg.job.num_eval)
    items = max(items - jobs.first_item(cfg), 0)
    hours = launcher.timeout_s / SECONDS_PER_HOUR
    limits = f"  timeout {launcher.timeout_s} s ({hours:g} h) per container"
    if cfg.job.name == "datagen":
        what = "function datagen (driver) maps datagen_shards (workers)"
        limits += "\n" + _datagen_lines(cfg)
    else:
        containers = 1 if cfg.job.name == "latency" else launcher.containers
        retries = int(launcher.retries)
        what = (
            f"function run on GPU {launcher.gpu}, {containers} containers, "
            "under function orchestrate"
        )
        limits += (
            f", {launcher.cpus} CPUs and {launcher.memory_mb} MiB each; "
            f"worst case {containers} containers x {hours:g} h x "
            f"(1 + {retries} retries) = "
            f"{containers * hours * (1 + retries):g} GPU-hours of {launcher.gpu}\n"
        )
        if cfg.job.name == "eval":
            limits += _resume_line(cfg, retries)
        if cfg.job.name == "eval" and cfg.job.get("reuse", False):
            limits += (
                "  job.reuse: when a finished run beside the run directory shares "
                "leading entries, only the shots they rejected are decoded, in "
                "fewer containers and larger parts than stated\n"
            )
    return (
        f"Modal app {launcher.app}: job {cfg.job.name}, {what}\n"
        f"{limits}"
        f"  data {cfg.data.path} on the Volume {launcher.data_volume}: "
        f"{items} items\n"
        f"  run directory {run_dir}\n"
        f"{_git_lines(git)}"
    )


def _listed_checkpoints(cfg: DictConfig) -> list[checkpoints.CheckpointFile] | None:
    """
    Print the checkpoint files the job needs, with the action for each.

    Returns:
        The files, or None when a needed one is missing locally (logged).

    """
    if cfg.job.name in ("datagen", BP_COMPARISON):
        return []
    from deploy import modal_app

    try:
        files = modal_app.checkpoint_files(cfg)
    except FileNotFoundError as e:
        log.error("%s; not submitted", e)
        return None
    sys.stdout.write(checkpoints.describe(files))
    sys.stdout.flush()
    return files


def _gpus_per_container(gpu: str) -> int:
    """The GPU count of a Modal GPU string: `H100` is 1, `H100:8` is 8."""
    _, sep, count = gpu.rpartition(":")
    return int(count) if sep else 1


def launch_modal(cfg: DictConfig, run_dir: Path) -> int:
    """
    Print the plan and submit after a typed `yes` or with `launcher.confirmed=true`.

    `job=upload` uploads the checkpoint files instead of submitting.

    Args:
        cfg: The composed config with `launcher=modal`.
        run_dir: The local run directory; its path below `run_root` is the
            remote one's below the runs Volume.

    Returns:
        0 when submitted; `REFUSED` when a precondition fails (one GPU per
        container, a git record, a terminal unless confirmed, the local
        checkpoint files); `FAILED` on an answer other than `yes`.

    """
    gpus = _gpus_per_container(str(cfg.launcher.gpu))
    if gpus != 1:
        # a rank decodes on one device, so the container's other GPUs would idle
        log.error(
            "launcher.gpu=%s gives each container %d GPUs, but a rank uses one; "
            "raise launcher.containers instead; not submitted",
            cfg.launcher.gpu,
            gpus,
        )
        return REFUSED
    git = jobs.read_git(build.REPO_ROOT)
    if git["repository"] is None or git["qec_atom"] is None:
        log.error(
            "no git record of %s: a Modal run must record its shas; not submitted",
            build.REPO_ROOT,
        )
        return REFUSED
    sys.stdout.write(modal_plan(cfg, run_dir, git))
    sys.stdout.flush()
    confirmed = bool(cfg.launcher.confirmed)
    if not confirmed and not sys.stdin.isatty():
        log.error(
            "launcher=modal needs a person at an interactive terminal; not submitted"
        )
        return REFUSED
    files = _listed_checkpoints(cfg)
    if files is None:
        return REFUSED
    if confirmed:
        log.info("launcher.confirmed=true: submitting without the question")
    elif input("Type yes to submit: ").strip() != "yes":
        log.error("not submitted")
        return FAILED
    from deploy import modal_app

    if cfg.job.name == UPLOAD:
        modal_app.upload_checkpoints(files)
    else:
        modal_app.submit(cfg, run_dir, git)
    return 0


def launch(cfg: DictConfig, run_dir: Path) -> int:
    """
    Run or submit the composed job.

    Args:
        cfg: The composed config.
        run_dir: The run directory.

    Returns:
        The exit code.

    Raises:
        ValueError: On a launcher other than `local` and `modal`.

    """
    if cfg.launcher.name == "modal":
        return launch_modal(cfg, run_dir)
    if cfg.job.name == UPLOAD:
        log.error(
            "job=upload uploads to the Modal checkpoint Volume and needs "
            "launcher=modal; nothing done"
        )
        return REFUSED
    if cfg.launcher.name != "local":
        raise ValueError(f"unknown launcher {cfg.launcher.name!r}")
    return launch_local(cfg, run_dir)


@hydra.main(config_path=str(CONF_DIR), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """The Hydra entry point; exits non-zero when the launch fails or is refused."""
    code = launch(cfg, Path(HydraConfig.get().runtime.output_dir))
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
