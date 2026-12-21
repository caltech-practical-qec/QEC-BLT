"""
The jobs: an eval rank (`eval_rank`), a latency run (`latency`) and a local datagen
(`datagen`), plus the run's `provenance.json` (`write_provenance`).

What identifies a run (config, git shas, decoder identities, hardware, library
versions, the dataset's seed and record) goes to `provenance.json`; `reduce` stays a
pure function of the shards. With `cfg.reused` set by the launcher (`deploy.reuse`),
a full-shot rank takes the first `reused.prefix` entries from the acceptance record
of the run at `reused.source` and decodes only the shots they rejected.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
import subprocess
import tempfile
import zipfile
from collections.abc import Callable, Generator, Iterator, Sequence
from pathlib import Path
from typing import cast

import qec_atom
from hydra.utils import get_method
from omegaconf import DictConfig, OmegaConf
from qec_atom.data import LmdbDataset, save_precomputed_dataset
from qec_atom.experiment import WindowContext
from tqdm import tqdm

from decoder_eval.acceptance import ACCEPTANCE, Reused, read_acceptance
from decoder_eval.cascade import run_full_shot_parts, run_stream_parts
from decoder_eval.checkpoint import Checkpointer
from decoder_eval.data import (
    Streams,
    open_shots,
    open_streams,
    part_ranges,
    rank_indices,
)
from decoder_eval.latency import summarize
from decoder_eval.results import (
    RankResult,
    rank_shards,
    read_items,
    rebase,
    reduce,
    write_shard,
)
from deploy import build, keys, resources

__all__ = [
    "apply_license",
    "at_batch_one",
    "datagen",
    "dataset_path",
    "dataset_record",
    "eval_rank",
    "first_item",
    "latency",
    "num_items",
    "profiled",
    "qec_atom_import",
    "read_git",
    "write_provenance",
]

log = logging.getLogger(__name__)

PROVENANCE = "provenance.json"
LATENCY = "latency.json"
#: beside a dataset's shards: the plan and identity `deploy.datagen` recorded
PLAN_RECORD = "datagen_plan.json"
#: license file key -> the environment variable a WLS license Secret sets
WLS_VARIABLES = {
    "WLSACCESSID": "GRB_WLSACCESSID",
    "WLSSECRET": "GRB_WLSSECRET",
    "LICENSEID": "GRB_LICENSEID",
}
_WIDTH_KEYS = ("batch_size", "late_batch_size")
#: `repository`, `repository_dirty`, `qec_atom`; a field git cannot read is None
GitRecord = dict[str, str | bool | None]
#: `build.hardware()` of one host
Hardware = dict[str, object]


def dataset_path(cfg: DictConfig) -> Path:
    """The dataset directory, `<data_root>/<data.path>`."""
    path: Path = Path(cfg.data_root) / cfg.data.path
    return path


def _meta(cfg: DictConfig) -> dict[str, object]:
    meta: dict[str, object] = json.loads((dataset_path(cfg) / "meta.json").read_text())
    return meta


def dataset_record(cfg: DictConfig) -> dict[str, object]:
    """
    Return what identifies the dataset a run reads, beside its seed.

    Args:
        cfg: The composed config; its dataset has `meta.json`.

    Returns:
        `dataset_meta_sha256`, the sha256 of `meta.json`, which fixes every item
        (seed, shard seeds and sizes, circuit, record flags); and
        `dataset_sampled_by`, the identity in `PLAN_RECORD`, or None without one.

    """
    path = dataset_path(cfg)
    plan = path / PLAN_RECORD
    sampled_by = (
        json.loads(plan.read_text()).get("identity") if plan.is_file() else None
    )
    return {
        "dataset_meta_sha256": hashlib.sha256(
            (path / "meta.json").read_bytes()
        ).hexdigest(),
        "dataset_sampled_by": sampled_by,
    }


def first_item(cfg: DictConfig) -> int:
    """The dataset index of the first item a run decodes: `job.eval_start`."""
    return int(cfg.job.get("eval_start") or 0)


def num_items(cfg: DictConfig) -> int:
    """
    Count the items a run decodes: from `job.eval_start` up to `job.num_eval`.

    Raises:
        ValueError: The dataset's `num_shots` or `seed` differs from `cfg.data`.

    """
    meta = _meta(cfg)
    for key in ("num_shots", "seed"):
        if meta.get(key) != cfg.data.get(key):
            raise ValueError(
                f"{dataset_path(cfg)} holds a dataset of {key} {meta.get(key)}, and "
                f"data.{key} is {cfg.data.get(key)}: sample the dataset of this "
                "config, or name the dataset's own"
            )
    size: int = int(meta["num_shots"])  # type: ignore[call-overload]
    limit = cfg.job.get("num_eval")
    stop = size if limit is None else min(size, int(limit))
    return max(stop - first_item(cfg), 0)


def _rank_items(cfg: DictConfig, rank: int, world: int) -> range:
    """Rank `rank`'s share of the run's items, as indices of the dataset."""
    share = rank_indices(num_items(cfg), rank, world)
    first = first_item(cfg)
    return range(first + share.start, first + share.stop)


def apply_license(cfg: DictConfig) -> None:
    """
    Point `GRB_LICENSE_FILE` at `cfg.gurobi_license` or at a WLS license file.

    Without `cfg.gurobi_license`, a WLS license in the environment (`WLS_VARIABLES`,
    as a Modal Secret sets them) is written to a private temporary file, since
    gurobipy reads a license only from a file. The values are never logged.

    Raises:
        RuntimeError: Only some of `WLS_VARIABLES` are set.

    """
    if cfg.get("gurobi_license"):
        os.environ["GRB_LICENSE_FILE"] = str(cfg.gurobi_license)
        return
    missing = [var for var in WLS_VARIABLES.values() if var not in os.environ]
    if len(missing) == len(WLS_VARIABLES):
        return
    if missing:
        raise RuntimeError(f"incomplete Gurobi WLS license: {missing} not set")
    fd, path = tempfile.mkstemp(prefix="gurobi_", suffix=".lic")
    with os.fdopen(fd, "w") as handle:
        handle.writelines(
            f"{key}={os.environ[var]}\n" for key, var in WLS_VARIABLES.items()
        )
    os.environ["GRB_LICENSE_FILE"] = path
    log.info("Gurobi WLS license from the environment written to a private file")


def _decode(
    cfg: DictConfig,
    rank: int,
    world: int,
    parts: Sequence[Sequence[int]],
    prefetch: int,
    checkpoint: Checkpointer | None = None,
    skip: int = 0,
) -> Generator[RankResult, None, None]:
    """
    Build the cascade and decode `parts` in turn, yielding one result per part.

    With `skip`, items go through the entries from `skip` on (the earlier ones are
    built, never loaded) and results are renumbered for the whole cascade.
    """
    apply_license(cfg)
    patience = None if cfg.job.patience is None else float(cfg.job.patience)
    context = build.context(cfg.data)
    entries = build.cascade(cfg, context)
    names = tuple(entry.name for entry in entries)
    budget = build.device_budget(cfg)
    data: Streams | LmdbDataset
    if isinstance(context, WindowContext):
        data = open_streams(
            dataset_path(cfg),
            context,
            cfg.cascade.commit_units,
            cfg.cascade.buffer_units,
            cfg.data.lookback_blocks,
            parts,  # type: ignore[arg-type] # a stream rank's parts are ranges
        )
        windows, runner = data.num_windows, run_stream_parts
    else:
        data = open_shots(dataset_path(cfg), context)
        windows, runner = 1, run_full_shot_parts  # type: ignore[assignment]
    items = sum(len(part) for part in parts)
    log.info(
        "rank %d of %d: %d items in %d parts, %d entries",
        rank,
        world,
        items,
        len(parts),
        len(entries),
    )
    with tqdm(
        total=items * windows,
        unit="window",
        disable=not cfg.job.get("progress", True),
    ) as bar:
        # the runners return generators: closing one unloads its decoders
        results = cast(
            "Generator[RankResult, None, None]",
            runner(
                entries[skip:],
                data,  # type: ignore[arg-type]
                parts,
                prefetch=prefetch,
                budget=budget,
                progress=bar.update,
                patience=patience,
                checkpoint=checkpoint,
            ),
        )
        with contextlib.closing(results):
            for result in results:
                yield rebase(result, names, skip) if skip else result


@contextlib.contextmanager
def profiled(
    cfg: DictConfig, run_dir: str | Path, rank: int, world: int
) -> Iterator[None]:
    """
    Run the block inside the resource sampler when `profile.enabled`.

    Args:
        cfg: The composed config (`profile`, `job.name`).
        run_dir: The run directory.
        rank: This rank, in `[0, world)`.
        world: The number of ranks.

    """
    profile = cfg.get("profile") or {}
    run_dir = Path(run_dir)
    with contextlib.ExitStack() as stack:
        if profile.get("enabled", False):
            meta = {
                "job": str(cfg.job.name),
                "rank": rank,
                "world": world,
                "gpus": resources.gpu_names(),
            }
            probes = resources.default_probes()
            probes["framework"] = build.framework_memory_probe()
            stack.enter_context(
                resources.ResourceSampler(
                    probes,
                    float(profile["interval_s"]),
                    run_dir / resources.resources_name(rank, world),
                    meta,
                )
            )
        yield


def _holds(path: Path, items: range) -> bool:
    """Whether the shard at `path` reads back and holds exactly `items`."""
    try:
        runs = read_items(path)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        log.warning("%s does not read back (%s); decoding its part again", path, error)
        return False
    if runs.tolist() != ([[items.start, items.stop]] if items else []):
        log.warning("%s does not hold its part's items; decoding it again", path)
        return False
    return True


def _todo(run_dir: Path, rank: int, world: int, parts: Sequence[range]) -> list[int]:
    """The parts of the rank that have no trusted shard yet, in order."""
    done = rank_shards(run_dir, rank, world, len(parts))
    todo = []
    for part, items in enumerate(parts):
        path = done.get(part)
        if path is not None and _holds(path, items):
            log.info("rank %d: %s exists, skipped", rank, path.name)
        else:
            todo.append(part)
    return todo


def _write_parts(
    cfg: DictConfig,
    run_dir: Path,
    rank: int,
    world: int,
    parts: Sequence[range],
    todo: Sequence[int],
    on_part: Callable[[], object] | None,
    checkpoint: Checkpointer | None,
) -> None:
    """
    Decode the parts `todo`, writing each shard (which replaces the checkpoint).

    With `cfg.reused`, a part decodes only the shots the reused prefix rejected.
    """
    ids: Sequence[Sequence[int]] = [parts[p] for p in todo]
    kept: list[Reused | None] = [None] * len(todo)
    skip = 0
    source = cfg.get("reused")
    if source is not None:
        skip = int(source.prefix)
        record = read_acceptance(Path(source.source) / ACCEPTANCE)
        plans = [record.part(parts[p], skip) for p in todo]
        ids = [plan[0].tolist() for plan in plans]
        kept = [plan[1] for plan in plans]
        log.info(
            "rank %d: the first %d entries are reused from %s; %d of %d items to "
            "decode",
            rank,
            skip,
            source.source,
            sum(len(part) for part in ids),
            sum(len(parts[p]) for p in todo),
        )
    results = _decode(cfg, rank, world, ids, int(cfg.job.prefetch), checkpoint, skip)
    with contextlib.closing(results):
        for part, result, reused in zip(todo, results, kept, strict=True):
            write_shard(
                run_dir,
                rank,
                world,
                result,
                part=part,
                parts=len(parts),
                reused=reused,
            )
            if checkpoint is not None:
                checkpoint.clear()
            if on_part is not None:
                on_part()


def eval_rank(
    cfg: DictConfig,
    rank: int,
    world: int,
    run_dir: str | Path,
    on_part: Callable[[], object] | None = None,
    checkpoint: Checkpointer | None = None,
) -> dict[str, object] | None:
    """
    Decode a rank's items in parts of `job.part_items`, a shard per part, and reduce.

    A part whose shard exists and holds that part's items is skipped, so a rerun
    into the same run directory resumes; a rank with nothing left builds no decoder.

    Args:
        cfg: The composed config.
        rank: This rank, in `[0, world)`.
        world: The number of ranks.
        run_dir: The run directory every rank writes its shards to.
        on_part: Called after each part's shard is written (on Modal: commit the
            runs Volume).
        checkpoint: Saves the part being decoded as it runs, for a rerun to
            continue from; None saves nothing.

    Returns:
        The summary when every part of every rank exists, else None; with it,
        `resources_summary.json` is written.

    Raises:
        ValueError: `run_dir` holds shards of another world or part count.

    """
    run_dir = Path(run_dir)
    items = _rank_items(cfg, rank, world)
    parts = part_ranges(items, cfg.job.get("part_items"))
    todo = _todo(run_dir, rank, world, parts)
    if todo:
        with profiled(cfg, run_dir, rank, world):
            _write_parts(cfg, run_dir, rank, world, parts, todo, on_part, checkpoint)
    summary = reduce(
        run_dir,
        num_items=num_items(cfg),
        num_rounds=int(cfg.data.params.num_rounds),
        first_item=first_item(cfg),
    )
    if summary is not None:
        resources.merge(run_dir)
    return summary


def _width_keys(target: str) -> list[str]:
    """The `_WIDTH_KEYS` the builder `target` names as parameters."""
    parameters = inspect.signature(get_method(target)).parameters
    return [key for key in _WIDTH_KEYS if key in parameters]


def at_batch_one(cfg: DictConfig) -> DictConfig:
    """
    Return a copy of `cfg` with every width key each entry's builder takes set to 1.

    This includes keys the spec leaves at the builder's default.
    """
    one = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(one, dict)
    for spec in one["cascade"]["entries"]:
        for key in _width_keys(spec["_target_"]):
            spec[key] = 1
    copy = OmegaConf.create(one)
    assert isinstance(copy, DictConfig)
    return copy


def latency(cfg: DictConfig, run_dir: str | Path) -> dict[str, object]:
    """
    Decode the run's items at width 1 with no read-ahead; write `latency.json`.

    Args:
        cfg: The composed config with `job=latency`.
        run_dir: Where `latency.json` goes.

    Returns:
        The summary written.

    """
    with profiled(cfg, run_dir, 0, 1):
        (result,) = _decode(
            at_batch_one(cfg), 0, 1, [_rank_items(cfg, 0, 1)], prefetch=0
        )
    stats = summarize(result, int(cfg.job.warmup_streams))
    path = Path(run_dir) / LATENCY
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    log.info("latency of %d items written to %s", len(result.index), path)
    return stats


def datagen(cfg: DictConfig) -> Path:
    """
    Sample the data config's dataset into `<data_root>/<data.path>` with
    `data.seed`.

    Args:
        cfg: The composed config with `job=datagen`.

    Returns:
        The dataset directory.

    Raises:
        FileExistsError: When the dataset already exists.

    """
    path = dataset_path(cfg)
    context = build.context(cfg.data)
    source = context if isinstance(context, WindowContext) else context.circuit
    seed = int(cfg.data.seed)
    log.info("sampling %d shots into %s with seed %d", cfg.data.num_shots, path, seed)
    return save_precomputed_dataset(
        source,
        path.name,
        int(cfg.data.num_shots),
        path.parent,
        seed=seed,
        num_workers=int(cfg.job.num_workers),
    )


def _git(path: Path, *args: str) -> str | None:
    """`git -C path args` output, or None where `path` is no git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        log.warning("no git record of %s: %s", path, error)
        return None
    return out.stdout.strip()


def _is_own_checkout(path: Path) -> bool:
    """
    Whether `path` is the top directory of a git checkout.

    Inside another checkout git answers for that one, which is no record of `path`.
    """
    top = _git(path, "rev-parse", "--show-toplevel")
    if top is None:
        return False
    if Path(top).resolve() != path.resolve():
        log.warning("no git record of %s: it is not a checkout of its own", path)
        return False
    return True


def _own_sha(path: Path) -> str | None:
    """The sha of the checkout whose top directory is `path`, or None."""
    return _git(path, "rev-parse", "HEAD") if _is_own_checkout(path) else None


def read_git(root: Path) -> GitRecord:
    """
    Read the sha, dirty state and QEC-Atom submodule sha of the checkout at `root`.

    A field git cannot read is None, as is every field of a directory that is not
    the top of its own checkout.
    """
    own = _is_own_checkout(root)
    status = _git(root, "status", "--porcelain") if own else None
    return {
        "repository": _git(root, "rev-parse", "HEAD") if own else None,
        "repository_dirty": None if status is None else bool(status),
        "qec_atom": _own_sha(root / "QEC-Atom"),
    }


def qec_atom_import(root: Path) -> dict[str, object]:
    """
    Report where this process imports `qec_atom` from.

    The git record's QEC-Atom sha describes the code only for an import from the
    checkout's `QEC-Atom/` submodule.

    Args:
        root: The checkout.

    Returns:
        `from_submodule`, and the package's `path` for an import from elsewhere.

    """
    package = Path(inspect.getfile(qec_atom)).resolve().parent
    if package.is_relative_to((root / "QEC-Atom").resolve()):
        return {"from_submodule": True}
    return {"from_submodule": False, "path": str(package)}


def write_provenance(
    cfg: DictConfig,
    run_dir: str | Path,
    git: GitRecord | None = None,
    rank_hardware: Sequence[Hardware] | None = None,
) -> Path:
    """
    Write `provenance.json`.

    It holds the resolved config, the git record, the decoders' identities, this
    host's hardware and library versions, the `qec_atom` import, the dataset seed
    and, for a run that reads a dataset, its `dataset_record`. A full-shot run adds
    `entry_keys` (`deploy.keys`), which `deploy.reuse` matches.

    Args:
        cfg: The composed config.
        run_dir: The run directory.
        git: The record the submitting host read (`source: submission`; git is
            not run), or None to read this checkout's (`source: checkout`).
        rank_hardware: `build.hardware()` of each rank's host, in rank order,
            written as `rank_hardware`; None writes no such key.

    Returns:
        The file written.

    """
    if git is None:
        git_record = {**read_git(build.REPO_ROOT), "source": "checkout"}
    else:
        git_record = {**git, "source": "submission"}
    is_datagen = cfg.job.name == "datagen"
    seed = cfg.data.get("seed") if is_datagen else _meta(cfg).get("seed")
    record = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git": git_record,
        "decoders": [] if is_datagen else build.decoder_provenance(cfg),
        "hardware": build.hardware(),
        "versions": build.versions(),
        "qec_atom_import": qec_atom_import(build.REPO_ROOT),
        "dataset_seed": seed,
    }
    if not is_datagen:
        record.update(dataset_record(cfg))
    if not is_datagen and cfg.cascade.shape == "full_shot":
        record["entry_keys"] = keys.entry_keys(cfg)
    if rank_hardware is not None:
        record["rank_hardware"] = list(rank_hardware)
    path = Path(run_dir) / PROVENANCE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path
