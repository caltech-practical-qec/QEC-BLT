"""
DEM tools: a noisy stim circuit with atom loss to its `DemContext`.

    stim_to_context(circuit) = build_map(circuit).context()

`build_map` (stage 1, once per circuit structure, slow) returns a `DemMap`;
`DemMap.context` (stage 2, per noise point) returns a `DemContext` under the
"ladder" (default) or "linear" loss model. Names resolve lazily, so importing
`alg_decoder.dem_tools.context` alone needs no stim.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # the lazily resolved names, for the type checker
    import stim

    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map as build_map
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.dem_tools.cross_check import cross_check_stim
    from alg_decoder.dem_tools.map_to_context import lossless_context

_MODULE_OF = {
    "DemMap": "circuit_to_map.dem_map",
    "DemContext": "context",
    "build_map": "circuit_to_map",
    "lossless_context": "map_to_context",
    "cross_check_stim": "cross_check",
}


def stim_to_context(
    circuit: stim.Circuit,
    *,
    lost_readout: str = "erase_determined",
    commute: bool = True,
    n_workers: int | None = None,
    model: str = "ladder",
    anti_commons: bool = False,
) -> DemContext:
    """
    Build the context of `circuit` at its own noise, through its DEM map.

    Args:
        circuit: The noisy circuit.
        lost_readout: The lost-readout model: "erase_determined" (a readout
            the detectors determine is compiled with the conjugate-basis
            reset) or "zeroed".
        commute: Merge each qubit's loss slots between barriers into one
            location.
        n_workers: Processes for the per-location loss DEMs; None for every
            core.
        model: The loss model, "ladder" or "linear".
        anti_commons: Put each suffix-support loss error on an anti-common
            node (`circuit_to_map.ladder`).

    Returns:
        The circuit's `DemContext`, stamped with its sha256.

    """
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map
    from alg_decoder.dem_tools.context import circuit_sha256
    from alg_decoder.dem_tools.map_to_context import map_to_context

    m = circuit_to_map(
        circuit,
        lost_readout=lost_readout,
        commute=commute,
        n_workers=n_workers,
        anti_commons=anti_commons,
    )
    ctx = map_to_context(m, model=model)
    ctx.circuit_sha256 = circuit_sha256(circuit)
    return ctx


def __getattr__(name: str) -> Any:
    if name not in _MODULE_OF:
        raise AttributeError(name)
    mod = importlib.import_module(f"{__name__}.{_MODULE_OF[name]}")
    return getattr(mod, "circuit_to_map" if name == "build_map" else name)


# spelled out, not `[*_MODULE_OF]`, so the type checker sees the exports
__all__ = [
    "stim_to_context",
    "DemMap",
    "DemContext",
    "build_map",
    "lossless_context",
    "cross_check_stim",
]
