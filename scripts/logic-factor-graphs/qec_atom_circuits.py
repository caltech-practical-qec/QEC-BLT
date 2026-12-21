"""
Write the full-shot circuits of this repository for the factor-graph checks.

Writes `full_shot_mem<B>.stim` for memory Z and X, built from the data configs
`deploy/conf/data/gross144_prod_onebit4_r12_dep1e-3_lossy_<B>.yaml` as
`deploy.build.context` builds them, without Hydra. `check_factor_graphs.py`
strips their noise and injects the same noise again.

Usage:

    python scripts/logic-factor-graphs/qec_atom_circuits.py [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from qec_atom.codes import CSSCode
from qec_atom.experiment import (
    AtomicNoiseParams,
    MemoryCircuitParams,
    build_full_shot_context,
)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "deploy" / "conf" / "data"
CODES = REPO / "QEC-Atom" / "data" / "codes"  # `deploy.build.CODES_DIR`
FULL_SHOT = "gross144_prod_onebit4_r12_dep1e-3_lossy_{}.yaml"


def _parts(config: str) -> tuple[CSSCode, MemoryCircuitParams, AtomicNoiseParams]:
    """A data config's code, params and noise, as `deploy.build.context` reads them."""
    data = yaml.safe_load((DATA / config).read_text())
    code = CSSCode.load(CODES / f"{data['code']}.npz")
    return (
        code,
        MemoryCircuitParams(**data["params"]),
        AtomicNoiseParams(**data["noise"]),
    )


def main() -> None:
    """Write the two circuits (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    default = REPO / "external-circuits" / "qec_atom_circuits"
    parser.add_argument("--out", type=Path, default=default)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for basis in ("Z", "X"):
        path = args.out / f"full_shot_mem{basis}.stim"
        build_full_shot_context(*_parts(FULL_SHOT.format(basis))).circuit.to_file(path)
        print(path)


if __name__ == "__main__":
    main()
