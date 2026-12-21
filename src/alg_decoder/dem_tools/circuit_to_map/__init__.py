"""
Stage 1, once per circuit structure (slow): a stim circuit to its `DemMap`.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from alg_decoder.dem_tools.circuit_to_map import (
    circuit,
    correlated,
    dem_map,
    ladder,
    locations,
    loss_dems,
    loss_mechanisms,
    pauli,
)

if TYPE_CHECKING:
    import os

    import stim


def circuit_to_map(
    stim_circuit: stim.Circuit | str | os.PathLike[str],
    *,
    lost_readout: str = "erase_determined",
    commute: bool = True,
    n_workers: int | None = None,
    anti_commons: bool = False,
) -> dem_map.DemMap:
    """
    Build the `DemMap` of a circuit.

    The structure hash and the noise are read off the circuit with its SWAPs
    kept; every other step reads it with SWAPs relabeled. Loss with no later
    measurement of its atom is unheralded and outside the model; a warning is
    issued when such a loss sits on an atom a later two-qubit gate uses.

    Args:
        stim_circuit: A `stim.Circuit` or the path of a .stim file.
        lost_readout: "erase_determined" (a readout the detectors determine is
            compiled with the conjugate-basis reset) or "zeroed".
        commute: Merge each qubit's loss slots between barriers into one
            location.
        n_workers: Processes for the per-location loss DEMs; None for every
            core.
        anti_commons: Put each suffix-support loss error on an anti-common
            node (`ladder`); recorded in `meta` only when on.

    Returns:
        The circuit's DEM map, with its own noise.

    Raises:
        ContextBuildError: If the loss model cannot read the circuit.
        ValueError: If `lost_readout` is not a lost-readout model.

    """
    raw = circuit.flatten(stim_circuit)
    flat = circuit.read(raw)
    circuit.check(flat)
    locs = locations.locations(flat, commute)
    n_unheralded, n_affecting = locs.num_unheralded, locs.num_unheralded_affecting
    if n_affecting:
        warnings.warn(
            f"{n_affecting} of the circuit's {n_unheralded} unheralded loss slots "
            "(no later measurement of their atom) sit on an atom a later "
            "two-qubit gate uses: that loss can change other measurements, and "
            "the model cannot hold it (it is not heralded). Our circuits should herald "
            "every such loss.",
            stacklevel=2,
        )
    rows, erased = loss_dems.loss_dems(flat, locs, lost_readout, n_workers)
    loss_mechs = loss_mechanisms.loss_mechanisms(
        locs, rows, flat.num_detectors, flat.num_observables
    )
    meta = dict(
        structure_hash=circuit.structure_hash(raw),
        lost_readout=lost_readout,
        commute=commute,
    )
    if anti_commons:
        meta["anti_commons"] = True
    return dem_map.DemMap(
        meta=meta,
        pauli=pauli.pauli_map(flat),
        locations=locs,
        loss_mechanisms=loss_mechs,
        ladder=ladder.ladder(locs, loss_mechs, anti_commons),
        corr_loc=correlated.correlated(flat, locs),
        erased=erased,
        noise=circuit.read_noise(raw),
    )
