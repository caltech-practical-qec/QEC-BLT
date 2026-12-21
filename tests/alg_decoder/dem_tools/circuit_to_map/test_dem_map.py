"""`DemMap` files: a map saved and loaded gives the same context."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sp

from alg_decoder.dem_tools import DemMap

if TYPE_CHECKING:
    from pathlib import Path


def same(a: Any, b: Any) -> bool:
    """
    Compare two context fields: sparse matrices by their non-zero difference,
    arrays by value, anything else by `==`.

    Args:
        a: a field of one context.
        b: the same field of the other.

    Returns:
        Whether the two are equal.

    """
    if sp.issparse(a):
        return cast(bool, (a != b).nnz == 0)
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def test_save_load_round_trip(steane_map: DemMap, tmp_path: Path) -> None:
    steane_map.save(tmp_path / "m.npz")
    back = DemMap.load(tmp_path / "m.npz")
    assert back.meta == steane_map.meta
    a, b = steane_map.context(), back.context()
    assert all(
        same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
    )


def test_a_map_file_with_missing_or_unknown_fields_is_refused(
    steane_map: DemMap, tmp_path: Path
) -> None:
    """
    Loading a file that lacks a declared field, or holds an undeclared one,
    fails at load time.
    """
    import pytest

    path = tmp_path / "m.npz"
    steane_map.save(path)
    with np.load(path) as z:
        saved = {k: z[k] for k in z.files}

    lacking = dict(saved)
    del lacking["loc_slot"]
    np.savez(path, **lacking)
    with pytest.raises(ValueError, match="missing \\['loc_slot'\\]"):
        DemMap.load(path)

    extra = dict(saved, bogus=np.zeros(1))
    np.savez(path, **extra)
    with pytest.raises(ValueError, match="unknown \\['bogus'\\]"):
        DemMap.load(path)


def test_the_map_is_its_parts(steane_map: DemMap) -> None:
    """Each part is the step output that declares its fields."""
    from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import LossMechanisms
    from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap

    m = steane_map
    assert isinstance(m.pauli, PauliMap) and isinstance(m.locations, Locations)
    assert isinstance(m.loss_mechanisms, LossMechanisms) and isinstance(
        m.ladder, Ladder
    )


def test_a_map_of_the_previous_format_is_refused(
    steane_map: DemMap, tmp_path: Path
) -> None:
    import pytest

    path = tmp_path / "m.npz"
    steane_map.save(path)
    with np.load(path) as z:
        saved = {k: z[k] for k in z.files}
    saved["format"] = np.array("dem_map/1")
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="is not a dem_map/2 file"):
        DemMap.load(path)
