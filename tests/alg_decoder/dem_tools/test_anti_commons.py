"""
Anti-common nodes (`circuit_to_map.ladder`, `anti_commons`): off by default and
invisible when off, no-ops on a memory circuit, and refused by every engine and
by the windows.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import stim

from alg_decoder.dem_tools import build_map
from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
from alg_decoder.dem_tools.circuit_to_map.ladder import OPTIONAL
from alg_decoder.dem_tools.store import load_dem_context, save_context


def test_a_map_without_the_option_is_the_map_before_it(
    steane_map: DemMap, tmp_path: Path
) -> None:
    path = tmp_path / "map.npz"
    steane_map.save(path)
    with np.load(path) as z:
        assert not set(OPTIONAL) & set(z.files)
    assert "anti_commons" not in steane_map.meta
    loaded = DemMap.load(path)
    assert all(len(getattr(loaded.ladder, f)) == 0 for f in OPTIONAL)


def test_a_context_without_anti_commons_stores_none(
    steane_map: DemMap, steane_corr: stim.Circuit, tmp_path: Path
) -> None:
    ctx = steane_map.context()
    assert len(ctx.anti_mech) == 0
    path = tmp_path / "ctx.npz"
    save_context(path, ctx, steane_corr)
    with np.load(path) as z:
        assert not any("anti" in k for k in z.files)
    assert len(load_dem_context(path, steane_corr).anti_mech) == 0


def test_on_a_memory_circuit_the_option_changes_nothing(
    steane_map: DemMap, steane_corr: stim.Circuit
) -> None:
    """The Steane memory has no suffix error: the same arrays either way."""
    on = build_map(steane_corr, n_workers=1, anti_commons=True)
    assert on.meta.pop("anti_commons") is True
    assert on.meta == steane_map.meta
    a, b = on.arrays(), steane_map.arrays()
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        same = (x != y).nnz == 0 if hasattr(x, "nnz") else np.array_equal(x, y)
        assert same, k


def _with_an_anti_common(ctx: Any) -> Any:
    """`ctx` with its first common turned into an anti-common (structure only)."""
    return dataclasses.replace(
        ctx,
        common_round=ctx.common_round[1:],
        common_mech=ctx.common_mech[1:],
        common_p=ctx.common_p[1:],
        anti_round=ctx.common_round[:1],
        anti_mech=ctx.common_mech[:1],
        anti_p=ctx.common_p[:1],
    )


def test_engines_refuse_a_graph_with_anti_commons(steane_map: DemMap) -> None:
    from alg_decoder.loss.graph import factor_graph, graph_of

    ctx = _with_an_anti_common(steane_map.context())
    g = factor_graph(ctx)  # the structure is built
    assert g.num_anti == 1 and g.anti_mech[0] == ctx.anti_mech[0] + ctx.num_mech_pauli
    with pytest.raises(ValueError, match="anti-common nodes, which no kernel"):
        graph_of(g)
    with pytest.raises(ValueError, match="anti-common nodes, which no kernel"):
        graph_of(ctx)


def test_windows_refuse_a_dem_with_anti_commons(steane_map: DemMap) -> None:
    from alg_decoder.dem_tools.windows.context import restrict

    ctx = _with_an_anti_common(steane_map.context())
    with pytest.raises(ValueError, match="anti-common errors, which windows"):
        restrict(ctx, None)  # type: ignore[arg-type]  # refused before reading it
