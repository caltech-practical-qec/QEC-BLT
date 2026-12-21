"""
Tiny precomputed datasets for the `decoder_eval` tests, written with QEC-Atom's own
writer: the Steane code's Knill teleportation memory, 21 rounds, 5 body units.
"""

from __future__ import annotations

from pathlib import Path

from qec_atom.codes import steane
from qec_atom.data import save_precomputed_dataset
from qec_atom.experiment import (
    FullShotContext,
    MemoryCircuitParams,
    WindowContext,
    build_full_shot_context,
    build_window_context,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams

#: loss rates high enough that most windows hold a lost measurement
LOSSY = AtomicNoiseParams(
    p_reset=1e-3,
    p_meas=1e-3,
    p_dep_single=1e-3,
    p_dep_two=1e-3,
    p_dep_idle=1e-4,
    p_loss_idle=5e-3,
    p_loss_single=5e-2,
    p_loss_two=5e-2,
)
LOSSLESS = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)
ROUNDS = 21
SHOTS = 12
SEED = 7


def params(rounds: int = ROUNDS) -> MemoryCircuitParams:
    return MemoryCircuitParams(
        memory_basis="Z", num_rounds=rounds, circuit_type="knill", tele_period=3
    )


def window_context(noise: AtomicNoiseParams, rounds: int = ROUNDS) -> WindowContext:
    return build_window_context(steane(), params(rounds), noise)


def full_shot_context(noise: AtomicNoiseParams) -> FullShotContext:
    return build_full_shot_context(steane(), params(), noise)


def write_streams(
    context: WindowContext, root: Path, name: str, shots: int = SHOTS
) -> Path:
    """A stream dataset of `context` in two shards."""
    return save_precomputed_dataset(
        context, name, shots, root, seed=SEED, num_workers=2
    )


def write_shots(
    context: FullShotContext, root: Path, name: str, shots: int = SHOTS
) -> Path:
    """A full-shot dataset of `context`'s circuit in two shards."""
    return save_precomputed_dataset(
        context.circuit, name, shots, root, seed=SEED, num_workers=2
    )
