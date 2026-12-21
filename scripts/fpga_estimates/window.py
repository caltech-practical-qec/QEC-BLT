"""
The decoding problem every FPGA estimate is counted on: the body window of
the gross-code memory with atom loss, as the tuned loss decoder sees it.

A body window is 24 rounds (commit 12, buffer 12) of a long stream of the
[[144,12,12]] memory with one-bit teleportation every 4 rounds. The factor
graph is the decoder's own (`alg_decoder.loss.graph.factor_graph`) under the
tuned decoder's loss model (correlation patches on).

Rates are the paper's `p` (section "Noise Model"): every operation has a Pauli error
with probability p / 2 and loses its atom with probability p / 2; idling has
a tenth of both; half of a two-qubit gate's loss is of both atoms at once.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from alg_decoder import config, problem
from alg_decoder.loss.graph import FactorGraph, factor_graph
from alg_decoder.loss.loss_model import LossModel

#: The code, its teleportation period and the stream the window is cut from.
CODE = "gross_144_12_12"
TELE_PERIOD = 4
STREAM_ROUNDS = 1000
#: A body window: 3 units of 4 rounds committed, 3 more as buffer.
COMMIT_UNITS = 3
BUFFER_UNITS = 3
#: The tuned loss decoder (`config.TUNED`): nine passes, read up to 8 ms.
CONFIG = "loss_relay_vote_8ms_2026_11"
#: The paper's physical error rates.
RATES = (0.001, 0.002, 0.003, 0.004, 0.005, 0.006)
#: The rate the graph is built at where only its shape is read.
SHAPE_RATE = 0.004


def noise(p: float) -> dict[str, float]:
    """
    Give the paper's noise at physical error rate `p`.

    Args:
        p: the paper's physical error rate.

    Returns:
        QEC-Atom's `AtomicNoiseParams` fields.

    """
    half = p / 2
    return {
        "p_reset": half, "p_meas": half, "p_data_meas": half,
        "p_dep_single": half, "p_dep_two": half, "p_dep_idle": half / 10,
        "p_loss_idle": half / 10, "p_loss_single": half, "p_loss_two": half,
        "loss_two_corr": 0.5,
    }  # fmt: skip


def loss_model() -> LossModel:
    """Return the tuned decoder's loss model (correlation patches on)."""
    return config.named(CONFIG).decoder.loss_model


@lru_cache(maxsize=8)
def body_context(p: float = SHAPE_RATE, basis: str = "Z") -> Any:
    """
    Build the body window's DEM context at rate `p`.

    Args:
        p: the paper's physical error rate.
        basis: the memory, "Z" or "X".

    Returns:
        The body window's `DemContext` (the plan's second window kind).

    """
    import qec_atom
    from qec_atom.codes import CSSCode
    from qec_atom.experiment import (
        AtomicNoiseParams,
        MemoryCircuitParams,
        build_window_context,
    )

    codes = Path(qec_atom.__file__).resolve().parents[2] / "data" / "codes"
    stream = build_window_context(
        CSSCode.load(codes / f"{CODE}.npz"),
        MemoryCircuitParams(
            memory_basis=basis,  # type: ignore[arg-type]
            num_rounds=STREAM_ROUNDS,
            circuit_type="onebit",
            tele_period=TELE_PERIOD,
        ),
        AtomicNoiseParams(**noise(p)),
    )
    plan = problem.window_problem(
        stream,
        commit_units=COMMIT_UNITS,
        buffer_units=BUFFER_UNITS,
        loss_model=loss_model().as_dict(),
    )
    return plan.window_ctxs[1]


@lru_cache(maxsize=8)
def body_graph(p: float = SHAPE_RATE, patches: bool = True) -> FactorGraph:
    """
    Build the body window's factor graph.

    Args:
        p: the paper's physical error rate.
        patches: with the correlation patch factors (the tuned decoder's
            model), which split a ladder at each patch's position.

    Returns:
        The decoder's factor graph.

    """
    return factor_graph(body_context(p), LossModel(correlation_patches=patches))
