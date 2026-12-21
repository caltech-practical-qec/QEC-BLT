"""
Keys of what decides each entry's answer to a shot, for a full-shot cascade.

Two entries with equal keys give a shot the same prediction and acceptance flag,
whatever their names, so two runs on one dataset can tell which leading entries
they share (`deploy.reuse`). A key extends the entry's provenance record
(`build.decoder_provenance`):

    alg_stages   the config, its digest and the stage: one key per stage
    alg_block    the config, its digest and the stages: one key
    ml_stage     the config, the sha256 of the config, checkpoint and gauge file,
                 the resolved acceptance margin, the width (the compiled
                 decode's bits may differ between widths) and runtime overrides
    other        one entry, identified by its spec without `name`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

from deploy import build

__all__ = ["entry_keys"]

Key = dict[str, object]


def _sha256(path: Path) -> str | None:
    """The sha256 of a small file; None when it is missing."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _ml_key(spec: DictConfig, record: Key, is_last: bool) -> Key:
    """An ML entry's key: its provenance without the path, and what else decides."""
    config = build.ML_CONFIG_DIR / f"{spec.config}.json"
    margin = spec.get("accept_margin", build.AUTO)
    if margin == build.AUTO:
        margin = None if is_last else build.INTERMEDIATE_MARGIN
    gauge = json.loads(config.read_text()).get("readout_gauge_fixing")
    runtime = spec.get("runtime")
    return {k: v for k, v in record.items() if k != "checkpoint"} | {
        "config_sha256": _sha256(config),
        "gauge_sha256": None if gauge is None else _sha256(build.REPO_ROOT / gauge),
        "accept_margin": margin,
        "batch_size": int(spec.batch_size),
        "runtime": {} if runtime is None else OmegaConf.to_container(runtime),
    }


def entry_keys(cfg: DictConfig) -> list[Key]:
    """
    The key of each built entry of a full-shot cascade, in cascade order.

    Args:
        cfg: The composed config of a full-shot cascade.

    Returns:
        JSON data, one key per entry.

    """
    specs = list(cfg.cascade.entries)
    records = build.decoder_provenance(cfg)
    keys: list[Key] = []
    for i, (spec, record) in enumerate(zip(specs, records, strict=True)):
        builder = str(record["target"]).removeprefix(f"{build.__name__}.")
        if builder == "alg_stages":
            stages = cast("list[str]", record["stages"])
            keys += [record | {"stages": [stage]} for stage in stages]
        elif builder == "ml_stage":
            keys.append(_ml_key(spec, record, is_last=i == len(specs) - 1))
        elif builder == "alg_block":
            keys.append(record)
        else:
            plain = cast("Key", OmegaConf.to_container(spec, resolve=True))
            keys.append({k: v for k, v in plain.items() if k != "name"})
    return keys
