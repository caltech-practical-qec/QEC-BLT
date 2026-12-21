"""
Sharded, resumable datagen: plan a dataset's shards, sample each on its own, and
write `meta.json` last. On Modal, `drive` runs in a driver container and each worker
container samples a group of shards, one process per shard (`sample_group`).

A shard is whole when its record (`SHARD_RECORDS/shard_<k>.json`, written after the
copy) holds the planned shot count and its `.mdb` has the recorded size.
`PLAN_RECORD` keeps the plan and the `identity` of what sampled the shards; a rerun
with another plan or identity is refused, since `meta.json` names one experiment.
Readers open only `meta.json` and the shards it names, so both records are
invisible to them. The dataset equals what `save_precomputed_dataset` writes for
the same shard count and seed.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import stim
from omegaconf import DictConfig
from qec_atom.circuit_maps import has_loss_instructions
from qec_atom.data.data_classes import RecordConvention

# Private QEC-Atom names, so the shards match `save_precomputed_dataset`'s; a test
# compares the two datasets and guards this use.
from qec_atom.data.lmdb_writer import (
    _MAX_SHARD_BYTES,
    _PROBE_SAMPLES,
    LMDB_FORMAT_VERSION,
    _compute_entry_size,
    _resolve_sampler_kind,
    _save_shard,
    _shard_seeds,
    _stream_meta,
    estimate_bytes_per_entry,
)
from qec_atom.experiment import WindowContext

from deploy import build
from deploy.jobs import PLAN_RECORD, dataset_path

__all__ = [
    "PLAN_RECORD",
    "PROBE_BYTES",
    "PROBE_MIN_SAMPLES",
    "SHARD_RECORDS",
    "Layout",
    "Plan",
    "Sampler",
    "Shard",
    "describe",
    "drive",
    "groups",
    "identity",
    "plan",
    "sample_shard",
    "split_shards",
]

log = logging.getLogger(__name__)

META = "meta.json"
SHARD_RECORDS = "shard_meta"
#: `save_precomputed_dataset`'s defaults, which local `job=datagen` uses
ZERO_MEAS_LOST = True
LOSS_CANCEL_PAULI = False
CONVENTION = RecordConvention.RAW.value
TABLEAU_KINDS = ("tableau", "stream_tableau")
#: most bytes the entry-size probe writes: QEC-Atom's fixed probe count would not
#: fit a container disk for long streams; up to 100 kB entries it is unchanged
PROBE_BYTES = 2_000_000_000
#: fewest probe entries; fewer entries overestimate, which keeps a shard in budget
PROBE_MIN_SAMPLES = 8


@dataclasses.dataclass(frozen=True)
class Layout:
    """
    What a data config's dataset holds, independent of its shards.

    Attributes:
        experiment: The window context of a stream, or the circuit's stim text.
        is_lossy: Whether entries hold the loss fields.
        sampler_kind: The resolved sampler kind.
        num_measurements: Measurements per item.
        num_detectors: Detectors per item.
        num_obs: Observables per item.
        entry_size: Payload bytes of one entry.

    """

    experiment: str | WindowContext
    is_lossy: bool
    sampler_kind: str
    num_measurements: int
    num_detectors: int
    num_obs: int
    entry_size: int


@dataclasses.dataclass(frozen=True)
class Shard:
    """One shard to sample: its index, its shot count and its sampler seed."""

    shard_id: int
    num_shots: int
    seed: int


@dataclasses.dataclass(frozen=True)
class Plan:
    """
    How a dataset splits into shards.

    Attributes:
        num_shots: Items of the dataset.
        seed: The base seed (`data.seed`).
        shard_shots: Items per shard, in shard order.
        shard_seeds: Sampler seed per shard.
        entry_size: Payload bytes of one entry.
        disk_bytes: The dataset's size on disk, from the measured bytes per entry.

    """

    num_shots: int
    seed: int
    shard_shots: tuple[int, ...]
    shard_seeds: tuple[int, ...]
    entry_size: int
    disk_bytes: int

    def shards(self) -> list[Shard]:
        """Every shard of the plan, in order."""
        return [
            Shard(k, n, s)
            for k, (n, s) in enumerate(
                zip(self.shard_shots, self.shard_seeds, strict=True)
            )
        ]

    def record(self) -> dict[str, object]:
        """What `PLAN_RECORD` holds: what fixes the shards on disk."""
        return {
            "num_shots": self.num_shots,
            "seed": self.seed,
            "shard_shots": list(self.shard_shots),
            "entry_size": self.entry_size,
        }


#: samples the shards it is given; returns the ids of those that failed
Sampler = Callable[[Sequence[Shard]], Sequence[int]]


def _stream_counts(context: WindowContext) -> tuple[int, int, int]:
    """Measurements, detectors and observables of the whole stream."""
    structure, tiling = context.structure, context.structure.tiling
    units = structure.body_units_for(context.params.num_rounds)
    measurements = (
        tiling.prologue.num_measurements
        + units * tiling.body.num_measurements
        + tiling.epilogue.num_measurements
    )
    detectors = (
        structure.prologue.num_detectors
        + units * structure.body.num_detectors
        + structure.epilogue.num_detectors
    )
    return measurements, detectors, tiling.num_observables


def describe(data: DictConfig) -> Layout:
    """
    Return the `Layout` of a data config, as `save_precomputed_dataset` counts it.

    Builds the config's context.
    """
    context = build.context(data)
    if isinstance(context, WindowContext):
        tiling = context.structure.tiling
        blocks = (tiling.prologue, tiling.body, tiling.epilogue)
        is_lossy = any(has_loss_instructions(b.circuit) for b in blocks)
        counts = _stream_counts(context)
        experiment: str | WindowContext = context
    else:
        circuit = context.circuit
        is_lossy = has_loss_instructions(circuit)
        counts = (
            int(circuit.num_measurements),
            int(circuit.num_detectors),
            int(circuit.num_observables),
        )
        experiment = str(circuit)
    return Layout(
        experiment=experiment,
        is_lossy=is_lossy,
        sampler_kind=_resolve_sampler_kind("auto", is_lossy, experiment is context),
        num_measurements=counts[0],
        num_detectors=counts[1],
        num_obs=counts[2],
        entry_size=_compute_entry_size(*counts, is_lossy),
    )


def bytes_per_entry(entry_size: int) -> int:
    """
    Estimate an entry's on-disk bytes with a probe of at most `PROBE_BYTES`.

    Args:
        entry_size: Payload bytes of one entry.

    Returns:
        The on-disk bytes of one entry (QEC-Atom's `estimate_bytes_per_entry`).

    """
    samples = min(_PROBE_SAMPLES, max(PROBE_MIN_SAMPLES, PROBE_BYTES // entry_size))
    return estimate_bytes_per_entry(entry_size, samples)


def split_shards(num_shots: int, entry_size: int, min_shards: int) -> tuple[int, ...]:
    """
    Split a dataset into shards as QEC-Atom's `plan_shard_shots` does.

    Sized by `bytes_per_entry`, so the split equals QEC-Atom's wherever the probe
    keeps its sample count.

    Args:
        num_shots: Items of the dataset.
        entry_size: Payload bytes of one entry.
        min_shards: Lower bound on the shard count, capped by `num_shots`.

    Returns:
        Items per shard, as equal as possible, the remainder on the leading shards.

    Raises:
        ValueError: `num_shots` or `min_shards` is below 1.

    """
    if num_shots < 1 or min_shards < 1:
        raise ValueError(
            f"num_shots {num_shots} and min_shards {min_shards} must be positive"
        )
    per_shard = max(1, _MAX_SHARD_BYTES // bytes_per_entry(entry_size))
    shards = max(math.ceil(num_shots / per_shard), min(min_shards, num_shots))
    base, extra = divmod(num_shots, shards)
    return tuple(base + (1 if k < extra else 0) for k in range(shards))


def plan(cfg: DictConfig, layout: Layout) -> Plan:
    """
    Plan the shards: at least `ceil(data.num_shots / job.shard_shots)`, seeded from
    `data.seed`.

    Args:
        cfg: The composed config with `job=datagen`.
        layout: The data config's `describe`.

    Returns:
        The plan.

    """
    num_shots, seed = int(cfg.data.num_shots), int(cfg.data.seed)
    min_shards = math.ceil(num_shots / int(cfg.job.shard_shots))
    shard_shots = split_shards(num_shots, layout.entry_size, min_shards)
    _, seeds = _shard_seeds(seed, len(shard_shots))
    return Plan(
        num_shots=num_shots,
        seed=seed,
        shard_shots=shard_shots,
        shard_seeds=tuple(seeds),
        entry_size=layout.entry_size,
        disk_bytes=num_shots * bytes_per_entry(layout.entry_size),
    )


def identity(
    layout: Layout, code: Mapping[str, object] | None = None
) -> dict[str, object]:
    """
    Return what fixes a dataset's shots beside its seeds and shards.

    `drive` continues a dataset only under the identity its shards were sampled with.

    Args:
        layout: The data config's `describe`.
        code: The submission's QEC-Atom commit (`qec_atom`) and dirty flag
            (`dirty`); None when nothing is submitted.

    Returns:
        The sha256 of the experiment (the circuit's stim text, noise included, or
        the stream section of `meta.json`), the sampler kind and its options, the
        stim version, and `code`.

    """
    experiment = layout.experiment
    text = (
        experiment
        if isinstance(experiment, str)
        else json.dumps(_stream_meta(experiment), sort_keys=True)
    )
    return {
        "experiment_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "sampler_kind": layout.sampler_kind,
        "zero_meas_lost": ZERO_MEAS_LOST,
        "loss_cancel_pauli": LOSS_CANCEL_PAULI,
        "convention": CONVENTION,
        "stim": stim.__version__,
        "code": None if code is None else dict(code),
    }


def _shard_file(path: Path, shard_id: int) -> Path:
    return path / f"data_{shard_id:05d}.mdb"


def _shard_record(path: Path, shard_id: int) -> Path:
    return path / SHARD_RECORDS / f"shard_{shard_id:05d}.json"


def _write_atomically(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary file beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def sample_shard(cfg: DictConfig, shard: Shard) -> dict[str, int]:
    """
    Sample one shard into the dataset directory, writing its record last.

    An earlier attempt's leftovers are removed first (LMDB never truncates a shard),
    and the shard is written in local staging, since LMDB's writable memory map is
    not reliable on a Volume.

    Args:
        cfg: The composed config with `job=datagen`.
        shard: The shard (`Plan.shards`).

    Returns:
        The shard record: `shard_id`, `num_shots`, `num_bytes`.

    """
    layout = describe(cfg.data)
    path = dataset_path(cfg)
    record, target = (
        _shard_record(path, shard.shard_id),
        _shard_file(path, shard.shard_id),
    )
    record.unlink(missing_ok=True)
    target.unlink(missing_ok=True)
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as staging:
        result = _save_shard(
            layout.experiment,
            shard.shard_id,
            shard.num_shots,
            staging,
            shard.seed,
            ZERO_MEAS_LOST,
            LOSS_CANCEL_PAULI,
            layout.is_lossy,
            layout.sampler_kind,
            CONVENTION,
            layout.entry_size,
        )
        shutil.copyfile(_shard_file(Path(staging), shard.shard_id), target)
    written = {**result, "num_bytes": target.stat().st_size}
    _write_atomically(record, json.dumps(written))
    log.info(
        "shard %d: %d items written to %s", shard.shard_id, shard.num_shots, target
    )
    return written


def groups(shards: Sequence[Shard], size: int) -> list[list[Shard]]:
    """`shards` cut in order into runs of at most `size`: one worker container each."""
    return [list(shards[i : i + size]) for i in range(0, len(shards), size)]


def _try_shard(cfg: DictConfig, shard: Shard) -> bool:
    """Sample one shard; log and report a failure instead of raising it."""
    try:
        sample_shard(cfg, shard)
    except Exception:
        log.exception("shard %d failed", shard.shard_id)
        return False
    return True


def sample_group(cfg: DictConfig, shards: Sequence[Shard], processes: int) -> list[int]:
    """
    Sample a group of shards, one process per shard, at most `processes` at a time.

    The sampler is single-threaded; `processes=1` samples in this process. A failed
    shard does not stop the others.

    Args:
        cfg: The composed config with `job=datagen`.
        shards: The group.
        processes: The most sampling processes at once (the container's CPUs).

    Returns:
        The ids of the shards that failed.

    """
    if processes == 1 or len(shards) == 1:
        done = [_try_shard(cfg, shard) for shard in shards]
    else:
        workers = min(processes, len(shards))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            done = list(pool.map(_try_shard, [cfg] * len(shards), shards))
    return [s.shard_id for s, ok in zip(shards, done, strict=True) if not ok]


def _is_whole(path: Path, shard: Shard) -> bool:
    """Whether the shard's record and file show a finished shard of the plan."""
    record, target = (
        _shard_record(path, shard.shard_id),
        _shard_file(path, shard.shard_id),
    )
    if not (record.exists() and target.exists()):
        return False
    written = json.loads(record.read_text())
    whole = bool(
        written["num_shots"] == shard.num_shots
        and written["num_bytes"] == target.stat().st_size
    )
    if not whole:
        log.warning(
            "shard %d is not whole (%s); sampling it again", shard.shard_id, written
        )
    return whole


def _pending(path: Path, the_plan: Plan) -> list[Shard]:
    return [s for s in the_plan.shards() if not _is_whole(path, s)]


def _check_record(path: Path, wanted: Mapping[str, object]) -> None:
    """
    Refuse shards of another plan or identity; write the record of a fresh dataset.

    Args:
        path: The dataset directory.
        wanted: `Plan.record` with the `identity` of this attempt.

    Raises:
        ValueError: The shards on disk cannot be continued by this attempt.

    """
    record = path / PLAN_RECORD
    if record.exists():
        found = json.loads(record.read_text())
        afresh = f"delete {path} to sample it afresh"
        ours, theirs = wanted["identity"], found.pop("identity", None)
        shards = {k: v for k, v in wanted.items() if k != "identity"}
        if found != shards:
            raise ValueError(
                f"{path} holds shards of another plan ({found}, now {shards}): "
                "restore data.num_shots, job.shard_shots and data.seed, or "
                f"{afresh}"
            )
        if theirs is None:
            raise ValueError(
                f"{path} holds shards of a datagen that did not record what it "
                f"sampled ({PLAN_RECORD} has no identity), so they cannot be "
                f"continued: {afresh}"
            )
        assert isinstance(ours, dict)
        changed = sorted(
            k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)
        )
        if changed:
            raise ValueError(
                f"{path} holds shards sampled under another {', '.join(changed)} "
                f"({ {k: theirs.get(k) for k in changed} } then, "
                f"{ {k: ours.get(k) for k in changed} } now); continuing would mix "
                f"the two in one dataset: restore what sampled them, or {afresh}"
            )
        code = ours.get("code")
        if isinstance(code, dict) and code.get("dirty") is not False:
            raise ValueError(
                f"{path} holds shards, and this attempt comes from a dirty checkout, "
                "whose commit does not say what samples: commit or restore the "
                f"checkout, or {afresh}"
            )
        return
    if path.exists() and any(path.glob("*.mdb")):
        raise ValueError(
            f"{path} holds shards but no plan record ({PLAN_RECORD}); they were not "
            f"written by this datagen: delete {path} to sample it afresh"
        )
    _write_atomically(record, json.dumps(dict(wanted), indent=2) + "\n")


def _meta(layout: Layout, the_plan: Plan) -> dict[str, object]:
    """`meta.json` as `save_precomputed_dataset` writes it."""
    experiment = layout.experiment
    return {
        "format_version": LMDB_FORMAT_VERSION,
        "num_shots": the_plan.num_shots,
        "num_measurements": layout.num_measurements,
        "num_detectors": layout.num_detectors,
        "num_obs": layout.num_obs,
        "is_lossy": layout.is_lossy,
        "sampler_kind": layout.sampler_kind,
        "seed": the_plan.seed,
        "shard_seeds": list(the_plan.shard_seeds),
        "zero_meas_lost": ZERO_MEAS_LOST,
        "convention": CONVENTION,
        **(
            {"loss_cancel_pauli": LOSS_CANCEL_PAULI}
            if layout.sampler_kind in TABLEAU_KINDS
            else {}
        ),
        "shard_sizes": list(the_plan.shard_shots),
        **(
            {"circuit": experiment}
            if isinstance(experiment, str)
            else {"stream": _stream_meta(experiment)}
        ),
    }


def _nothing() -> None:
    return None


def drive(
    cfg: DictConfig,
    sample: Sampler,
    reload: Callable[[], object] = _nothing,
    commit: Callable[[], object] = _nothing,
    code: Mapping[str, object] | None = None,
) -> Path:
    """
    Build or resume the data config's dataset; return at once if `meta.json` exists.

    Otherwise plan, check or write the plan record, sample the shards not yet whole,
    and write `meta.json` once every shard is whole.

    Args:
        cfg: The composed config with `job=datagen`.
        sample: Samples the shards it is given; returns the ids of the failed ones.
        reload: Makes shards written elsewhere visible here (a Volume reload).
        commit: Publishes what this process wrote (a Volume commit); called after
            the plan record and after `meta.json`.
        code: The submission's QEC-Atom commit and dirty flag (`identity`).

    Returns:
        The dataset directory.

    Raises:
        ValueError: The directory holds shards this attempt cannot continue.
        RuntimeError: A shard failed or is not whole after sampling; a rerun
            resumes.

    """
    path = dataset_path(cfg)
    if (path / META).exists():
        log.info("%s has %s: the dataset is complete", path, META)
        return path
    layout = describe(cfg.data)
    the_plan = plan(cfg, layout)
    _check_record(path, the_plan.record() | {"identity": identity(layout, code)})
    commit()
    todo = _pending(path, the_plan)
    log.info(
        "%s: %d items in %d shards, %d to sample",
        path,
        the_plan.num_shots,
        len(the_plan.shard_shots),
        len(todo),
    )
    failed = sorted(sample(todo)) if todo else []
    if failed:
        raise RuntimeError(
            f"{len(failed)} shard(s) failed: {failed[:20]}; run the same datagen "
            "again to resume, whole shards are kept"
        )
    reload()
    missing = [s.shard_id for s in _pending(path, the_plan)]
    if missing:
        raise RuntimeError(
            f"shards {missing[:20]} are not whole; run the datagen again"
        )
    _write_atomically(path / META, json.dumps(_meta(layout, the_plan), indent=2))
    commit()
    log.info("%s written: %d items", path / META, the_plan.num_shots)
    return path
