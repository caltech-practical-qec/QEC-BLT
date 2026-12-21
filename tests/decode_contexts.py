"""
The DEMs the decoder tests run on.

- `committed_dem(tag)` loads one of the five committed DEM fixtures in
  `tests/data/dems/`. `r04_dem` is the smallest (`R04_TAG`): QEC-Atom's gross
  [[144,12,12]] Z memory, 4 rounds, one-bit teleportation every 2, dep 1e-3,
  single-qubit loss 5e-4, two-qubit loss 1e-3 (half of it pair loss), idle loss
  1e-4; the `dem_ctx` fixture in `conftest.py`.
- `memory_dem` builds a gross144 memory's DEM at the fixtures' noise
  (`problems.noise()`) through the DEM map cache (`alg_decoder.problem`).
- `steane_circuit`: the 3-round [[7,1,3]] Steane memory with pair loss
  (`tests/alg_decoder/dem_tools/small_loss_circuits.py`), without pair loss on
  the last round's Z-check gates: 60 correlated pairs. `steane_dem` is its
  `DemContext` and `steane_graph` its factor graph; under `FULL`, the
  `patched_ctx` fixture.
- `steane_full_dem`: the same memory with pair loss on every gate, 72 pairs.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.loss.loss_model import LossModel

#: the decoder's full loss model's options (`LossModel.as_dict`)
FULL = {"correlation_patches": True}
#: the smallest committed DEM
R04_TAG = "gross144_z_r04_onebit2_dep0.001_ls0.0005_l20.001_c0.5_li0.0001"
#: the committed DEM directories
DEM_ROOT = Path(__file__).resolve().parent / "data" / "dems"


def committed_dem(tag: str) -> DemContext:
    """
    Load a committed DEM fixture's context, with detector check types from its circuit.

    The check types are attached as `problem.circuit_dem` attaches them.

    Args:
        tag: The directory's name under `tests/data/dems`.

    Returns:
        The `DemContext`.

    """
    import stim

    from alg_decoder.dem_tools.context import detector_check_types
    from alg_decoder.dem_tools.store import load_dem_context

    ctx = load_dem_context(DEM_ROOT / tag / "context.npz")
    circuit = DEM_ROOT / tag / "noisy_circuit.stim"
    if ctx.det_check_type is None and circuit.is_file():
        ctx.det_check_type = detector_check_types(stim.Circuit.from_file(str(circuit)))
    return ctx


@functools.cache
def memory_dem(
    rounds: int,
    *,
    period: int = 4,
    gadget: str = "onebit",
    lost_readout: str = "erase_determined",
    **noise: float,
) -> DemContext:
    """
    Build QEC-Atom's gross144 Z memory DEM through the DEM map cache.

    The noise is the fixtures' (`problems.noise(**noise)`). Cached: do not
    change the result.

    Args:
        rounds: The memory's rounds.
        period: Its teleportation period.
        gadget: Its teleportation gadget.
        lost_readout: The DEM's lost-readout model.
        **noise: `AtomicNoiseParams` fields that differ from the family's.

    Returns:
        The `DemContext`.

    """
    from alg_decoder import problem
    from alg_decoder.dem_tools.map_to_context import map_to_context

    sys.path.insert(0, str(Path(__file__).resolve().parent / "alg_decoder"))
    from problems import full_shot_context
    from problems import noise as family_noise

    circuit = full_shot_context(
        "gross_144_12_12",
        rounds=rounds,
        gadget=gadget,  # type: ignore[arg-type]
        period=period,
        noise_params=family_noise(**noise),
    ).circuit
    return map_to_context(problem.dem_map(circuit, lost_readout), circuit)


def steane_circuit() -> stim.Circuit:
    """
    Build the Steane r3 memory with pair loss except on the last round's Z checks.

    Returns:
        The circuit.

    """
    import stim

    sys.path.append(str(Path(__file__).resolve().parent / "alg_decoder" / "dem_tools"))
    from small_loss_circuits import steane_memory

    insts = list(steane_memory(rounds=3, p3=5e-4))
    mr = [i for i, x in enumerate(insts) if x.name == "MR"]
    lo, hi = mr[-2], mr[-1]  # the last round's X-check and Z-check readouts
    out = stim.Circuit()
    for i, x in enumerate(insts):
        if not (x.name == "II_ERROR" and lo < i < hi):
            out.append(x)
    return out


@functools.lru_cache(maxsize=1)
def steane_dem() -> DemContext:
    """
    Build `steane_circuit`'s `DemContext` (cached: copy before changing it).

    Returns:
        The `DemContext`.

    """
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map
    from alg_decoder.dem_tools.map_to_context import map_to_context

    circuit = steane_circuit()
    return map_to_context(circuit_to_map(circuit, n_workers=1), circuit)


def steane_graph(
    loss_model: LossModel | dict[str, bool] | None = None,
) -> FactorGraph:
    """
    Build `steane_dem`'s factor graph under a loss model.

    Under `FULL` the rounds are split at the correlated pairs' cells and the
    pairs are on the graph (`FactorGraph.corr`).

    Args:
        loss_model: The loss model; None: the default model.

    Returns:
        The factor graph.

    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    g = factor_graph(steane_dem(), LossModel.of(loss_model))
    assert loss_model is None or g.corr is not None
    return g


@functools.lru_cache(maxsize=1)
def r04_dem() -> DemContext:
    """
    Load the r04 DEM fixture's context (cached: copy before changing it).

    Returns:
        The `DemContext`.

    """
    return committed_dem(R04_TAG)


@functools.lru_cache(maxsize=1)
def steane_full_dem() -> DemContext:
    """
    Build the context of the Steane r3 memory with pair loss on every gate.

    72 pairs, 12 of them on one-round wires with no member. Cached: do not
    change the result.

    Returns:
        The `DemContext`.

    """
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map
    from alg_decoder.dem_tools.map_to_context import map_to_context

    sys.path.append(str(Path(__file__).resolve().parent / "alg_decoder" / "dem_tools"))
    from small_loss_circuits import steane_memory

    circuit = steane_memory(rounds=3, p3=5e-4)
    return map_to_context(circuit_to_map(circuit, n_workers=1), circuit)


__all__ = [
    "FULL",
    "R04_TAG",
    "committed_dem",
    "memory_dem",
    "r04_dem",
    "steane_circuit",
    "steane_dem",
    "steane_full_dem",
    "steane_graph",
]
