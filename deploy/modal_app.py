"""
The Modal app: one image, three Volumes, a GPU function per rank (`run`), a CPU
driver and workers for datagen (`datagen`, `datagen_shards`), an orchestrator that
maps the ranks and reduces (`orchestrate`), and a GPU function per basis of
`job=bp_comparison` (`bp_comparison_basis`).

The only module that imports `modal`. Nothing runs on import: `submit` starts the
containers, and `deploy.main.launch_modal` calls it only after a typed `yes` or with
`launcher.confirmed=true`. The image holds the repository at `REMOTE_ROOT` with
QEC-Atom installed from its submodule; the DEM map cache and the torch and CuPy
compile caches (`IMAGE_ENV`) live on the runs Volume. The image has no `.git`, so
`submit` passes the host's git record in the config YAML.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import TypedDict, cast

import modal
from omegaconf import DictConfig, OmegaConf

from decoder_eval.checkpoint import Checkpointer, checkpoint_name
from decoder_eval.results import reduce
from deploy import bp_comparison, build, checkpoints, jobs, resources, reuse
from deploy import datagen as sharded
from deploy.build import REPO_ROOT

__all__ = [
    "app",
    "bp_comparison_basis",
    "checkpoint_files",
    "datagen",
    "datagen_shards",
    "orchestrate",
    "remote_config",
    "result_files",
    "run",
    "submit",
    "upload_checkpoints",
]

log = logging.getLogger(__name__)

APP_NAME = "qec-blt-eval"
REMOTE_ROOT = "/root/qec-blt"
DATA_MOUNT = "/data"
#: names the data Volume; read at import, on the host from its environment and in a
#: container from `IMAGE_ENV`, so both mount the same Volume
DATA_VOLUME_ENV = "DECODE_DATA_VOLUME"
DEFAULT_DATA_VOLUME = "qec-blt-eval-data"
DATA_VOLUME = os.environ.get(DATA_VOLUME_ENV, DEFAULT_DATA_VOLUME)
RUNS_MOUNT = "/runs"
#: the ML configs' `checkpoints/...` paths resolve onto the checkpoint Volume
CHECKPOINT_MOUNT = f"{REMOTE_ROOT}/checkpoints"
CHECKPOINT_VOLUME = "qec-blt-checkpoints"
#: the files `submit` uploads; in a checkout it may be a symlink
LOCAL_CHECKPOINTS = REPO_ROOT / checkpoints.VOLUME_DIR
DEFAULT_GPU = "H100"
DAY_SECONDS = 86400
#: the datagen driver builds the context and plans; the workers sample
DRIVER_CPUS = 2
DRIVER_MEMORY_MB = 8192
#: the key of the remote config YAML that carries the submitting host's git record
GIT_KEY = "submitted_git"
#: where `bp_comparison_basis` samples its shots: the container's own disk, not a
#: Volume (LMDB's writable memory map is not reliable on a Volume)
BP_COMPARISON_SHOTS = "/tmp/bp_comparison"
#: never shipped in the image
IGNORED = [
    ".git",
    "checkpoints",
    "runs",
    "data/precomputed",
    "data/dem_maps",
    "notes",
    "**/__pycache__",
    # built on the host for the host's CPU and glibc; the image builds its own
    "**/*.so",
    "**/build",
    "**/*.egg-info",
]
CPU_KERNELS = "src/alg_decoder/cpu/kernels"
#: the C and C++ compilers of the QEC-Atom and CPU kernel builds
APT_PACKAGES = ["build-essential"]
#: x86-64-v3 (AVX2, FMA) and not `native`: the builder's CPU is not the runner's
KERNEL_BUILD = (
    "gcc -O3 -ffast-math -march=x86-64-v3 -shared -fPIC "
    "-o libcheckserial_bp.so ./*.c -lm"
)
TORCH_WHEEL = "torch==2.12.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
#: the versions of the paper's runs (the root README lists them too)
WHEELS = [
    "cupy-cuda12x[ctk]==14.1.1",
    "Cython==3.2.4",
    "numpy==2.2.6",
    "scipy==1.17.1",
    "stim==1.16.0",
    "hydra-core==1.3.2",
    "omegaconf==2.3.0",
    "psutil==7.2.2",
    "tqdm==4.67.3",
    "lmdb==2.2.0",
    "gurobipy==13.0.2",
]
#: what `orchestrate` returns to the host from the run directory: JSON only
RESULT_FILES = (
    "summary.json",
    "provenance.json",
    "latency.json",
    "resources_*.json",
)
#: a result file above this size stays on the runs Volume
MAX_COPY_BYTES = 16 * 2**20

data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME, create_if_missing=True)
runs_volume = modal.Volume.from_name("qec-blt-runs", create_if_missing=True)
VOLUMES: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    DATA_MOUNT: data_volume,
    CHECKPOINT_MOUNT: checkpoint_volume,
    RUNS_MOUNT: runs_volume,
}

IMAGE_ENV = {
    "PYTHONPATH": f"{REMOTE_ROOT}/src:{REMOTE_ROOT}",
    "QEC_DEM_CACHE": f"{RUNS_MOUNT}/dem_maps",
    "TORCHINDUCTOR_CACHE_DIR": f"{RUNS_MOUNT}/compile_cache/inductor",
    "CUPY_CACHE_DIR": f"{RUNS_MOUNT}/compile_cache/cupy",
}
if DATA_VOLUME != DEFAULT_DATA_VOLUME:
    IMAGE_ENV[DATA_VOLUME_ENV] = DATA_VOLUME

image = (
    modal.Image.micromamba(python_version="3.11")
    .apt_install(*APT_PACKAGES)
    .pip_install(TORCH_WHEEL, index_url=TORCH_INDEX)
    .pip_install(*WHEELS)
    .add_local_dir(REPO_ROOT, REMOTE_ROOT, copy=True, ignore=IGNORED)
    # pip builds QEC-Atom's extensions in an isolated environment from its
    # [build-system] requirements, not with the Cython and numpy of WHEELS
    .run_commands(
        f"pip install -e {REMOTE_ROOT}/QEC-Atom",
        f"cd {REMOTE_ROOT}/{CPU_KERNELS} && {KERNEL_BUILD}",
    )
    .workdir(REMOTE_ROOT)
    .env(IMAGE_ENV)
)
app = modal.App(APP_NAME, image=image)


def remote_config(cfg: DictConfig, run_dir: Path, git: jobs.GitRecord) -> str:
    """
    Return the resolved config a container runs, as YAML.

    The data root and run directory move onto the Volumes, the host's git record is
    added and the host's `gurobi_license` path is dropped.

    Args:
        cfg: The composed config with `launcher=modal`.
        run_dir: The local run directory, relative or absolute; its path below
            `run_root` (both resolved) is kept, else only its last component.
        git: The host's git record (`jobs.read_git`), under `GIT_KEY`.

    Returns:
        The YAML text, with `run_dir` and `GIT_KEY` keys.

    """
    raw = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(raw, dict)
    try:
        # Hydra hands the launcher an absolute run directory
        below = Path(run_dir).resolve().relative_to(Path(cfg.run_root).resolve())
    except ValueError:
        below = Path(Path(run_dir).name)
    raw["data_root"] = cfg.launcher.remote_data_root
    raw["run_dir"] = str(Path(cfg.launcher.remote_run_root) / below)
    raw[GIT_KEY] = dict(git)
    raw["gurobi_license"] = None
    log.info(
        "the ip stage has no Gurobi license on Modal unless launcher.gurobi_secret "
        "names a Secret (now %s)",
        cfg.launcher.get("gurobi_secret"),
    )
    return OmegaConf.to_yaml(OmegaConf.create(raw))


def _load(cfg_yaml: str) -> tuple[DictConfig, jobs.GitRecord]:
    """The container's config without the git record, and the record."""
    cfg = OmegaConf.create(cfg_yaml)
    assert isinstance(cfg, DictConfig)
    git = OmegaConf.to_container(cfg.pop(GIT_KEY))
    assert isinstance(git, dict)
    return cfg, cast("jobs.GitRecord", git)


def _dump(cfg: DictConfig, git: jobs.GitRecord) -> str:
    """The YAML `_load` reads back as `cfg` and `git`."""
    raw = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(raw, dict)
    raw[GIT_KEY] = dict(git)
    return OmegaConf.to_yaml(OmegaConf.create(raw))


def checkpoint_files(cfg: DictConfig) -> list[checkpoints.CheckpointFile]:
    """
    Compare the files the cascade's ML entries need with the checkpoint Volume.

    Lists the Volume only when the cascade needs any file.

    Args:
        cfg: The composed config with `launcher=modal`.

    Returns:
        One `checkpoints.CheckpointFile` per file; empty for a BP-only cascade.

    Raises:
        FileNotFoundError: Naming every needed file missing locally.

    """
    paths = build.ml_files(cfg)
    if not paths:
        return []
    present = {
        entry.path.lstrip("/"): int(entry.size)
        for entry in checkpoint_volume.listdir("/", recursive=True)
    }
    return checkpoints.plan(paths, LOCAL_CHECKPOINTS.resolve(), present)


def upload_checkpoints(files: Sequence[checkpoints.CheckpointFile]) -> None:
    """Upload the files not on the Volume with their size; log every file."""
    todo = [f for f in files if f.action is not checkpoints.Action.PRESENT]
    for f in files:
        log.info("checkpoint %s (%d bytes): %s", f.name, f.size, f.action.value)
    if not todo:
        return
    force = any(f.action is checkpoints.Action.REPLACE for f in todo)
    with checkpoint_volume.batch_upload(force=force) as batch:
        for f in todo:
            batch.put_file(f.local, f"/{f.name}")
    log.info("uploaded %d checkpoint files to %s", len(todo), CHECKPOINT_VOLUME)


class _RankOptions(TypedDict, total=False):
    """`run`'s `with_options` keywords."""

    gpu: str
    timeout: int
    retries: int
    cpu: float
    memory: int
    secrets: list[modal.Secret]


def _rank_options(launcher: DictConfig, gpu: str) -> _RankOptions:
    """
    `run`'s `with_options`: GPU, limits, retries and the Gurobi Secret.

    A retried rank resumes from its written parts and its checkpoint.
    """
    options: _RankOptions = {
        "gpu": gpu,
        "timeout": int(launcher.timeout_s),
        "retries": int(launcher.retries),
        "cpu": float(launcher.cpus),
        "memory": int(launcher.memory_mb),
    }
    if launcher.get("gurobi_secret"):
        options["secrets"] = [modal.Secret.from_name(launcher.gurobi_secret)]
    return options


@app.function(gpu=DEFAULT_GPU, volumes=VOLUMES, timeout=DAY_SECONDS)
def run(cfg_yaml: str, rank: int, world: int) -> jobs.Hardware:
    """
    Run one rank: decode the parts not yet written, or write `latency.json`.

    The runs Volume is reloaded first, so a retried rank sees an earlier attempt's
    parts and checkpoint, committed after each part and every
    `launcher.checkpoint_s` seconds, and committed at the end, also on failure.
    No signal is caught: a preempted container gets none in time to act on.

    Returns:
        The container's hardware (`build.hardware`), for `provenance.json`.

    """
    cfg, _ = _load(cfg_yaml)
    runs_volume.reload()
    try:
        if cfg.job.name == "latency":
            jobs.latency(cfg, cfg.run_dir)
        else:
            checkpoint = Checkpointer(
                Path(cfg.run_dir) / checkpoint_name(rank, world),
                float(cfg.launcher.checkpoint_s),
                on_save=runs_volume.commit,
            )
            jobs.eval_rank(
                cfg,
                rank,
                world,
                cfg.run_dir,
                on_part=runs_volume.commit,
                checkpoint=checkpoint,
            )
        return build.hardware()
    finally:
        runs_volume.commit()


@app.function(volumes=VOLUMES, timeout=DAY_SECONDS)
def datagen_shards(cfg_yaml: str, shards: list[sharded.Shard]) -> list[int]:
    """
    Sample a group of shards, one process per shard, and commit the data Volume once.

    Returns:
        The ids of the shards of the group that failed.

    """
    cfg, _ = _load(cfg_yaml)
    data_volume.reload()
    try:
        return sharded.sample_group(cfg, shards, int(cfg.launcher.datagen_cpus))
    finally:
        data_volume.commit()


class _ShardOptions(TypedDict):
    """`datagen_shards`' `with_options` keywords."""

    cpu: float
    memory: int
    retries: int
    timeout: int
    max_containers: int


def _shard_options(launcher: DictConfig) -> _ShardOptions:
    """One shard worker: its CPUs and memory, retries, timeout, containers at once."""
    return {
        "cpu": float(launcher.datagen_cpus),
        "memory": int(launcher.datagen_memory_mb),
        "retries": int(launcher.retries),
        "timeout": int(launcher.timeout_s),
        "max_containers": int(launcher.datagen_containers),
    }


def _sample_on_workers(cfg: DictConfig, cfg_yaml: str) -> sharded.Sampler:
    """
    Build the driver's sampler: groups of `launcher.datagen_cpus` shards mapped
    over `datagen_shards`. A failed container counts all its shards as failed.
    """

    def sample(shards: Sequence[sharded.Shard]) -> list[int]:
        groups = sharded.groups(shards, int(cfg.launcher.datagen_cpus))
        workers = datagen_shards.with_options(**_shard_options(cfg.launcher))
        results = workers.map([cfg_yaml] * len(groups), groups, return_exceptions=True)
        failed: list[int] = []
        for group, result in zip(groups, results, strict=True):
            if isinstance(result, BaseException):
                log.error("a worker of shards %s failed: %s", _ids(group), result)
                failed += _ids(group)
            else:
                failed += list(result)
        return failed

    return sample


def _ids(shards: Sequence[sharded.Shard]) -> list[int]:
    return [s.shard_id for s in shards]


# nonpreemptible: a preempted driver cancels its map, losing the workers' shards
@app.function(
    cpu=DRIVER_CPUS,
    memory=DRIVER_MEMORY_MB,
    volumes=VOLUMES,
    timeout=DAY_SECONDS,
    nonpreemptible=True,
)
def datagen(cfg_yaml: str) -> str:
    """
    Drive a Modal datagen: write the provenance, then `deploy.datagen.drive`.

    The submission's QEC-Atom commit and dirty flag go into the dataset identity,
    so an attempt from another commit does not continue these shards.

    Returns:
        The dataset directory on the data Volume.

    """
    cfg, git = _load(cfg_yaml)
    jobs.write_provenance(cfg, cfg.run_dir, git)
    runs_volume.commit()
    path = sharded.drive(
        cfg,
        _sample_on_workers(cfg, cfg_yaml),
        reload=data_volume.reload,
        commit=data_volume.commit,
        code={"qec_atom": git["qec_atom"], "dirty": git["repository_dirty"]},
    )
    return str(path)


# nonpreemptible: a preempted orchestrator cancels its map and every rank with it
@app.function(volumes=VOLUMES, timeout=DAY_SECONDS, nonpreemptible=True)
def orchestrate(cfg_yaml: str, world: int, gpu: str) -> dict[str, object]:
    """
    Run `world` ranks of `run` on `gpu`, then reduce and merge resource profiles.

    The provenance is written before the ranks start and again with their hardware.
    With `job.reuse`, a finished run's cascade prefix is looked up first
    (`deploy.reuse.find`) and the ranks get the config `reuse.sized` returns.

    Returns:
        `summary` (None for latency) and `files`, the run's small JSON result
        files (`result_files`), which `submit` writes into the local run directory.

    """
    cfg, git = _load(cfg_yaml)
    source = reuse.find(cfg, cfg.run_dir, git)
    if source is not None:
        cfg, world = reuse.sized(cfg, source, world)
        cfg_yaml = _dump(cfg, git)
        log.info("%d ranks decode the %d shots left", world, source.rejected)
    jobs.write_provenance(cfg, cfg.run_dir, git)
    runs_volume.commit()
    ranks = run.with_options(**_rank_options(cfg.launcher, gpu))
    rank_hardware = list(ranks.map([cfg_yaml] * world, range(world), [world] * world))
    runs_volume.reload()
    jobs.write_provenance(cfg, cfg.run_dir, git, rank_hardware=rank_hardware)
    summary = None
    if cfg.job.name != "latency":
        summary = reduce(
            cfg.run_dir,
            num_items=jobs.num_items(cfg),
            num_rounds=int(cfg.data.params.num_rounds),
            first_item=jobs.first_item(cfg),
        )
        resources.merge(cfg.run_dir)
    runs_volume.commit()
    return {"summary": summary, "files": result_files(cfg.run_dir)}


@app.function(gpu=DEFAULT_GPU, volumes=VOLUMES, timeout=DAY_SECONDS)
def bp_comparison_basis(cfg_yaml: str, basis: str) -> dict[str, object]:
    """
    Sample and decode one basis of `job=bp_comparison` as every variant.

    Commits the runs Volume at the end, also on failure, to keep DEM maps.

    Returns:
        `deploy.bp_comparison.decode_basis`'s counts.

    """
    cfg, _ = _load(cfg_yaml)
    runs_volume.reload()
    try:
        return bp_comparison.decode_basis(cfg.job, basis, BP_COMPARISON_SHOTS)
    finally:
        runs_volume.commit()


def _bp_comparison_options(launcher: DictConfig) -> dict[str, object]:
    """`bp_comparison_basis`'s `with_options`: no retry, which would start over."""
    return {
        "gpu": str(launcher.gpu),
        "timeout": int(launcher.timeout_s),
        "retries": 0,
        "cpu": float(launcher.cpus),
        "memory": int(launcher.memory_mb),
    }


def result_files(run_dir: str | Path) -> dict[str, str]:
    """
    Read the run directory's `RESULT_FILES` as `{name: text}` for the host.

    A file over `MAX_COPY_BYTES` stays on the Volume and is logged.
    """
    files: dict[str, str] = {}
    for pattern in RESULT_FILES:
        for path in sorted(Path(run_dir).glob(pattern)):
            size = path.stat().st_size
            if size > MAX_COPY_BYTES:
                log.warning("%s has %d bytes: left on the Volume", path, size)
                continue
            files[path.name] = path.read_text()
    return files


def _copy_back(run_dir: Path, files: dict[str, str]) -> None:
    """Write the returned result files into the local run directory."""
    for name, text in files.items():
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / Path(name).name
        path.write_text(text)
        log.info("copied %s back (%d bytes)", path, len(text))


def submit(cfg: DictConfig, run_dir: Path, git: jobs.GitRecord) -> None:
    """
    Upload the checkpoint files the Volume lacks, then run the job on Modal.

    With `launcher.detach=true` the app survives this client, and its result files
    then reach only the runs Volume.

    Args:
        cfg: The composed config with `launcher=modal`.
        run_dir: The local run directory (`remote_config`).
        git: The host's git record, written into the container's `provenance.json`.

    Raises:
        FileNotFoundError: A needed checkpoint file is missing locally.
        ValueError: `launcher.data_volume` is not the mounted data Volume.

    """
    if cfg.launcher.data_volume != DATA_VOLUME:
        raise ValueError(
            f"launcher.data_volume is {cfg.launcher.data_volume} and the mounted "
            f"data Volume is {DATA_VOLUME}: name the Volume with the environment "
            f"variable {DATA_VOLUME_ENV}, not with the key"
        )
    if cfg.job.name not in ("datagen", bp_comparison.NAME):
        upload_checkpoints(checkpoint_files(cfg))
    text = remote_config(cfg, run_dir, git)
    timeout = int(cfg.launcher.timeout_s)
    with modal.enable_output(), app.run(detach=bool(cfg.launcher.detach)):
        if cfg.job.name == bp_comparison.NAME:
            basis_fn = bp_comparison_basis.with_options(
                **_bp_comparison_options(cfg.launcher)  # type: ignore[arg-type]
            )
            bases = list(bp_comparison.BASES)
            counts = basis_fn.map([text] * len(bases), bases)
            per_basis = cast(
                "dict[str, dict[str, object]]", dict(zip(bases, counts, strict=True))
            )
            bp_comparison.write(cfg, per_basis, git, str(cfg.launcher.gpu), run_dir)
        elif cfg.job.name == "datagen":
            gen = datagen.with_options(timeout=timeout)
            log.info("dataset written to %s", gen.remote(text))
        else:
            world = 1 if cfg.job.name == "latency" else int(cfg.launcher.containers)
            boss = orchestrate.with_options(timeout=timeout)
            out = boss.remote(text, world, cfg.launcher.gpu)
            log.info("summary: %s", out["summary"])
            _copy_back(Path(run_dir), cast("dict[str, str]", out["files"]))
