"""
Find a finished run whose leading cascade entries a full-shot eval can reuse.

A full shot leaves a cascade at the first entry that accepts it, so a run sharing
its first `prefix` entries with a finished run decodes only the shots those entries
rejected there (`decoder_eval.acceptance`). A sibling run directory qualifies when
it is reduced and its `provenance.json` holds the same clean commits of the
repository and QEC-Atom, `qec_atom` imported from the submodule, the same data
config, data root, item range and dataset, and entry keys (`deploy.keys`) that
start as this cascade's do. The prefix stops one entry short of the cascade's
length: the last entry also commits what it rejects, which no other run records.
A run directory that already holds shards keeps the choice it recorded.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from decoder_eval.acceptance import ACCEPTANCE, read_acceptance
from deploy import build, jobs, keys

__all__ = ["Source", "find", "sized", "wanted"]

log = logging.getLogger(__name__)

SUMMARY = "summary.json"
FULL_SHOT = "full_shot"


@dataclasses.dataclass(frozen=True)
class Source:
    """
    The run a prefix is taken from.

    Attributes:
        run_dir: Its run directory.
        prefix: The number of leading entries shared with it.
        rejected: The shots those entries rejected, which are left to decode.

    """

    run_dir: str
    prefix: int
    rejected: int


def _source(run_dir: str | Path, prefix: int) -> Source:
    record = read_acceptance(Path(run_dir) / ACCEPTANCE)
    return Source(str(run_dir), prefix, record.rejected(prefix))


def _earlier(run_dir: Path) -> Source | None:
    """The choice the attempt that wrote the run directory's shards recorded."""
    path = run_dir / jobs.PROVENANCE
    chosen = None
    if path.is_file():
        chosen = json.loads(path.read_text()).get("config", {}).get("reused")
    if chosen is None:
        log.info("%s holds shards decoded without reuse: none now either", run_dir)
        return None
    return _source(chosen["source"], int(chosen["prefix"]))


def _same_setting(
    cfg: DictConfig, git: jobs.GitRecord, record: dict[str, object]
) -> bool:
    """Whether a run's provenance matches this run's commits, data and item range."""
    theirs = record.get("git")
    config = record.get("config")
    if not isinstance(theirs, dict) or not isinstance(config, dict):
        return False
    dataset = jobs.dataset_record(cfg)["dataset_meta_sha256"]
    return (
        theirs.get("repository_dirty") is False
        and theirs.get("repository") == git["repository"]
        and theirs.get("qec_atom") == git["qec_atom"]
        and record.get("qec_atom_import") == {"from_submodule": True}
        and config.get("data") == OmegaConf.to_container(cfg.data, resolve=True)
        and config.get("data_root") == str(cfg.data_root)
        and config.get("job", {}).get("num_eval") == cfg.job.get("num_eval")
        and (config.get("job", {}).get("eval_start") or 0) == jobs.first_item(cfg)
        and config.get("cascade", {}).get("shape") == FULL_SHOT
        and record.get("dataset_meta_sha256") == dataset
    )


def _shared(
    cfg: DictConfig, git: jobs.GitRecord, entries: list[object], run_dir: Path
) -> int:
    """The leading entries this cascade shares with the finished run at `run_dir`."""
    files = [run_dir / name for name in (jobs.PROVENANCE, SUMMARY, ACCEPTANCE)]
    if not all(path.is_file() for path in files):
        return 0
    record = json.loads(files[0].read_text())
    if not _same_setting(cfg, git, record):
        return 0
    shared = 0
    for mine, theirs in zip(entries, record.get("entry_keys", []), strict=False):
        if mine != theirs:
            break
        shared += 1
    return min(shared, len(entries) - 1)


def wanted(cfg: DictConfig) -> bool:
    """Whether `cfg` is a full-shot eval with `job.reuse` on."""
    is_asked = cfg.job.name == "eval" and bool(cfg.job.get("reuse", False))
    return is_asked and cfg.cascade.shape == FULL_SHOT


def find(cfg: DictConfig, run_dir: str | Path, git: jobs.GitRecord) -> Source | None:
    """
    Find the sibling run sharing the most leading entries; ties go to the first name.

    Args:
        cfg: The composed config.
        run_dir: This run's directory; its siblings are searched.
        git: This run's git record (`jobs.read_git`, or the submitted one).

    Returns:
        The source, or None when reuse is off or impossible or no sibling
        qualifies. When the run directory holds shards, the choice recorded there.

    """
    if not wanted(cfg):
        return None
    run_dir = Path(run_dir)
    if any(run_dir.glob("shard_*.npz")):
        return _earlier(run_dir)
    clean = git.get("repository_dirty") is False
    if not clean or git.get("repository") is None or git.get("qec_atom") is None:
        log.warning(
            "job.reuse: the working tree is dirty or has no git record, so no sha "
            "describes this run's code: nothing is reused"
        )
        return None
    imported = jobs.qec_atom_import(build.REPO_ROOT)
    if not imported["from_submodule"]:
        log.warning(
            "job.reuse: qec_atom is imported from %s, not from the QEC-Atom "
            "submodule, so the sha in the git record does not describe it: nothing "
            "is reused",
            imported["path"],
        )
        return None
    # as a provenance file holds them
    entries = json.loads(json.dumps(keys.entry_keys(cfg)))
    best: tuple[int, Path] | None = None
    siblings = sorted(run_dir.parent.iterdir()) if run_dir.parent.is_dir() else []
    for sibling in siblings:
        if sibling.resolve() == run_dir.resolve() or not sibling.is_dir():
            continue
        shared = _shared(cfg, git, entries, sibling)
        if shared > (best[0] if best else 0):
            best = (shared, sibling)
    if best is None:
        log.info("job.reuse: no finished run in %s shares a prefix", run_dir.parent)
        return None
    source = _source(best[1], best[0])
    log.info(
        "job.reuse: the first %d entries come from %s; %d shots left to decode",
        source.prefix,
        source.run_dir,
        source.rejected,
    )
    return source


def sized(cfg: DictConfig, source: Source, world: int) -> tuple[DictConfig, int]:
    """
    Return the config of a run that reuses `source`, and its number of ranks.

    Args:
        cfg: The composed config.
        source: The run to take the prefix from.
        world: The ranks the run would have without reuse.

    Returns:
        A copy of `cfg` with `reused` (`source`, `prefix`) set and `job.part_items`
        divided by the share of shots left to decode; and the ranks:
        `job.reuse_containers` when set, else `world` times that share, at least 1.

    """
    items = jobs.num_items(cfg)
    share = source.rejected / items if items else 0.0
    raw = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(raw, dict)
    raw["reused"] = {"source": source.run_dir, "prefix": source.prefix}
    part_items = cfg.job.get("part_items")
    if part_items is not None:
        scaled = math.ceil(part_items / share) if share else items
        raw["job"]["part_items"] = max(scaled, 1)
    new = OmegaConf.create(raw)
    assert isinstance(new, DictConfig)
    named = cfg.job.get("reuse_containers")
    return new, max(1, math.ceil(world * share) if named is None else int(named))
