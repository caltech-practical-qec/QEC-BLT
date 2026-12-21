#!/usr/bin/env python
r"""
Export the readout gauge fixing an ML decoder was trained with, as the `.npz` its
config names in `readout_gauge_fixing` (`ml_decoder.gauge_fixing`).

This script needs the ML training code, which is not part of this repository.

    PYTHONPATH=<training code>/src python scripts/export_readout_gauge.py \
        --training-repo <training code> --kind window --memory-basis X \
        --rounds 24 --circuit-type onebit --tele-period 4 \
        --out checkpoints/readout_gauge_window_onebit4_memX.npz

`--kind window` takes the window template's rounds, `--kind full_shot` the full
shot's. The loss DEM library holds no probabilities, so any lossy noise level of
the circuit gives the same fixing. The file holds the arrays
`ReadoutGaugeFixing.load` reads and `provenance`, a JSON string naming the
circuit, the training code's commit and its loss DEM library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from qec_atom.experiment import AtomicNoiseParams
from qec_atom.experiment.noise_model import inject_noise_atomic
from qec_data.experiment import MemoryExperiment, unit_spec_of
from qec_data.loss_dem.cache import DEFAULT_CACHE
from qec_data.loss_dem.full_shot_gauge_fixing import full_shot_gauge_fixing
from qec_data.loss_dem.gauge_fixing import readout_gauge_fixing
from qec_data.loss_dem.loss_structure import parse_loss_structure
from qec_data.loss_library import loss_dem_library

logger = logging.getLogger("export_readout_gauge")

_CODE = "QEC-Atom/data/codes/gross_144_12_12.npz"
_NOISE_REGISTRY = "configs/experiment/noise_levels.yaml"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--training-repo", type=Path, required=True)
    parser.add_argument("--kind", choices=("window", "full_shot"), required=True)
    parser.add_argument("--memory-basis", choices=("X", "Z"), required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--circuit-type", choices=("onebit", "knill"), required=True)
    parser.add_argument("--tele-period", type=int, required=True)
    parser.add_argument("--code", default=_CODE, help="relative to --training-repo")
    parser.add_argument("--noise-level", default="dep_3e-3_loss_3e-3")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _noise(repo: Path, level: str) -> AtomicNoiseParams:
    """Return a noise level of the training repository's registry."""
    registry = OmegaConf.to_container(OmegaConf.load(repo / _NOISE_REGISTRY))
    if not isinstance(registry, dict) or level not in registry:
        raise KeyError(f"noise level {level!r} is not in {repo / _NOISE_REGISTRY}")
    params = {k: v for k, v in registry[level].items() if k != "_target_"}
    return AtomicNoiseParams(**params)


def _commit(repo: Path) -> str:
    """Return the training repository's HEAD, marked when the tree is dirty."""
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return f"{head}-dirty" if dirty else head


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    args = _arguments()
    repo = args.training_repo.resolve()
    experiment = MemoryExperiment.from_code(
        repo / args.code,
        args.memory_basis,
        args.rounds,
        circuit_type=args.circuit_type,
        tele_period=args.tele_period,
    )
    circuit = inject_noise_atomic(
        experiment.full_shot.circuit, _noise(repo, args.noise_level)
    )
    library = loss_dem_library(circuit, repo / "data", args.num_workers)
    if args.kind == "full_shot":
        full = full_shot_gauge_fixing(circuit, DEFAULT_CACHE.get(library))
        arrays = {
            "num_detectors": full.num_detectors,
            "num_measurements": full.num_measurements,
            "span": 0,
            "measurement": full.measurement,
            "pivot": full.pivot,
            "other_indptr": full.other_indptr,
            "other_unit": np.zeros_like(full.other_flat),
            "other_flat": full.other_flat,
            "level_indptr": full.level_indptr,
            "det_baseline": full.det_baseline,
        }
    else:
        unit_rounds, unit_offset = unit_spec_of(args.circuit_type, args.tele_period)
        structure, loss = parse_loss_structure(
            circuit, library, unit_rounds=unit_rounds, unit_offset=unit_offset
        )
        body = readout_gauge_fixing(loss)
        arrays = {
            "num_detectors": body.num_detectors,
            "num_measurements": body.num_measurements,
            "span": body.span,
            "measurement": body.measurement,
            "pivot": body.pivot,
            "other_indptr": body.other_indptr,
            "other_unit": body.other_unit,
            "other_flat": body.other_flat,
            "level_indptr": body.level_indptr,
            "det_baseline": np.asarray(structure.body.det_baseline, dtype=np.bool_),
        }
    provenance = {
        "training_commit": _commit(repo),
        "code": args.code,
        "memory_basis": args.memory_basis,
        "rounds": args.rounds,
        "circuit_type": args.circuit_type,
        "tele_period": args.tele_period,
        "noise_level": args.noise_level,
        "loss_dem_library": Path(library).name,
        "circuit_sha256": hashlib.sha256(str(circuit).encode()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        kind=np.asarray(args.kind),
        provenance=np.asarray(json.dumps(provenance)),
        **arrays,
    )
    logger.info(
        "%s: %d readout directions over %d detectors, %s",
        args.out,
        len(arrays["pivot"]),
        arrays["num_detectors"],
        json.dumps(provenance),
    )


if __name__ == "__main__":
    main()
