"""`map_to_context.noise`: noise from a same-structure circuit or given directly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from small_loss_circuits import steane_memory

from alg_decoder.dem_tools.map_to_context.noise import noise

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


def test_noise_from_a_circuit_or_arrays(steane_map: DemMap) -> None:
    m = steane_map
    p, pI, pII = noise(m, steane_memory(rounds=3, p=2e-3, p3=1e-3))
    assert (
        p.shape == m.noise.p_pauli.shape
        and np.allclose(pI, 2e-3)
        and np.allclose(pII, 1e-3)
    )
    own = noise(m)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(own, (m.noise.p_pauli, m.noise.p_I, m.noise.p_II))
    )
    with pytest.raises(ValueError, match="shape"):
        noise(m, p_I=np.zeros(3))


def test_another_structure_is_refused(steane_map: DemMap) -> None:
    with pytest.raises(ValueError, match="structure hash"):
        noise(steane_map, steane_memory(rounds=2, p3=5e-4))


def test_a_readout_given_a_flip_is_another_structure(steane_map: DemMap) -> None:
    """
    A flip argument on one readout adds a Pauli component.

    It is refused by the structure hash, and by the vectors' lengths when the
    map carries that circuit's hash.
    """
    import dataclasses
    import re

    import stim

    from alg_decoder.dem_tools.circuit_to_map.circuit import flatten, structure_hash

    text, n = re.subn(
        r"^(\s*MR?) ",
        r"\1(0.01) ",
        str(steane_memory(rounds=3)),
        count=1,
        flags=re.M,
    )
    assert n == 1
    flipped = stim.Circuit(text)
    with pytest.raises(ValueError, match="structure hash"):
        noise(steane_map, flipped)
    meta = {**steane_map.meta, "structure_hash": structure_hash(flatten(flipped))}
    with pytest.raises(ValueError, match="p_pauli entries"):
        noise(dataclasses.replace(steane_map, meta=meta), flipped)


def test_bad_probabilities_are_refused(steane_map: DemMap) -> None:
    """
    Probabilities outside [0, 1], NaN, or channel sums past 1 are refused.
    """
    import pytest

    from alg_decoder.dem_tools.map_to_context.noise import noise

    m = steane_map
    p_I = m.noise.p_I.copy()
    p_I[0] = 0.0
    noise(m, p_I=p_I)  # a channel switched off
    for value in (-1e-3, 1.5, np.nan):
        p_I[0] = value
        with pytest.raises(ValueError, match=r"p_I\[0\]"):
            noise(m, p_I=p_I)
    p = m.noise.p_pauli.copy()
    sizes = np.diff(m.pauli.ch_comp_ptr)
    channel = int(np.flatnonzero(sizes > 1)[0])  # a channel of several components
    lo, hi = m.pauli.ch_comp_ptr[channel], m.pauli.ch_comp_ptr[channel + 1]
    p[lo:hi] = 0.9  # each in [0, 1], their sum is not
    with pytest.raises(ValueError, match=f"Pauli channel {channel}:"):
        noise(m, p_pauli=p)


def test_noise_is_a_noise_from_either_source(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    from alg_decoder.dem_tools.circuit_to_map.circuit import Noise
    from alg_decoder.dem_tools.map_to_context.noise import noise

    assert isinstance(noise(steane_map), Noise)
    assert isinstance(noise(steane_map, steane_corr), Noise)
