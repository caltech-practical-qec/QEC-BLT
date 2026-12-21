"""
Pick and validate the noise point: read off a same-structure circuit or given.

A circuit is accepted only if its structure hash and noise-vector lengths
match the map's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.circuit_to_map.circuit import (
    Noise,
    flatten,
    read_noise,
    structure_hash,
)

if TYPE_CHECKING:
    import os

    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap


def _check_probabilities(pauli: PauliMap, noise: Noise) -> None:
    """
    Refuse a probability outside [0, 1] or not finite, and a Pauli channel
    whose component probabilities sum to more than 1.

    Downstream these would silently become NaN priors or meaningless hazards.
    """
    for name, p in zip(Noise._fields, noise):
        bad = np.flatnonzero(~np.isfinite(p) | (p < 0) | (p > 1))
        if bad.size:
            k = int(bad[0])
            raise ValueError(
                f"{name}[{k}] = {p[k]}: a probability must be finite and in [0, 1] "
                f"({bad.size} such entries)"
            )
    ptr = np.asarray(pauli.ch_comp_ptr)
    for channel in range(len(ptr) - 1):
        total = float(noise.p_pauli[ptr[channel] : ptr[channel + 1]].sum())
        if total > 1.0 + 1e-12:
            raise ValueError(
                f"Pauli channel {channel}: its components' probabilities sum to "
                f"{total} > 1"
            )


def noise(
    m: DemMap,
    circuit: stim.Circuit | str | os.PathLike[str] | None = None,
    p_pauli: npt.ArrayLike | None = None,
    p_I: npt.ArrayLike | None = None,
    p_II: npt.ArrayLike | None = None,
) -> Noise:
    """
    Pick the `Noise` to parametrize `m` with.

    Uses `circuit`'s noise if given, else each array given, falling back to
    the map's own noise for any not given.

    Args:
        m: The DEM map.
        circuit: A circuit (or .stim path) with the map's structure; None to
            use the arrays.
        p_pauli: Per Pauli component, its disjoint probability (DEPOLARIZE1(p)
            gives p/3 each); None: the map's.
        p_I: Per `I_ERROR` target; None: the map's.
        p_II: Per `II_ERROR` pair; None: the map's.

    Returns:
        The noise, each vector float64 in circuit order.

    Raises:
        ValueError: If both a circuit and arrays are given, the structure or a
            shape differs from the map's, or a probability is invalid.

    """
    if circuit is not None:
        if any(x is not None for x in (p_pauli, p_I, p_II)):
            raise ValueError("give a circuit or noise arrays, not both")
        flat = flatten(circuit)
        if structure_hash(flat) != m.meta["structure_hash"]:
            raise ValueError(
                "the circuit is not the map's up to its noise (structure hash): "
                "build a map for it"
            )
        out = read_noise(flat)
        # equal structure hashes imply equal shapes; this names any mismatch
        for name, own, got in zip(Noise._fields, m.noise, out):
            if got.shape != own.shape:
                raise ValueError(
                    f"the circuit has {got.size} {name} entries, the map "
                    f"{own.size}: not the map's noise channels, build a map for it"
                )
    else:
        given = {"p_pauli": p_pauli, "p_I": p_I, "p_II": p_II}
        arrays: dict[str, Any] = {}
        for name, own in zip(Noise._fields, m.noise):
            x = own if given[name] is None else np.asarray(given[name], np.float64)
            if x.shape != own.shape:
                raise ValueError(f"{name} of shape {x.shape}, the map's is {own.shape}")
            arrays[name] = x
        out = Noise(**arrays)
    _check_probabilities(m.pauli, out)
    return out
