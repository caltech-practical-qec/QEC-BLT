"""
One shot's ladder factor graph for the C kernel: `ladder_graph.h`'s
`LadderGraph`.

`ladder_graph` points a `LadderGraph` at the CSR arrays of the decoder's
factor graph restricted to the shot's view (`cpu.views.ladder_view`).
`sweep_scratch` allocates the sweep's scratch, sized from the graph's widest
wire, round and member, so no layout bound is compiled in.
"""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from .checkserial_bp import FLOAT_PTR, INT_PTR, load_lib

#: The CSR arrays a `LadderGraph` points at, and their dtypes, in its order.
GRAPH_ARRAYS: dict[str, type[np.generic]] = {
    "round_ptr": np.int32,
    "round_P": np.float32,
    "round_p_empty": np.float32,
    "common_ptr": np.int32,
    "common_mech": np.int32,
    "common_p": np.float32,
    "member_ptr": np.int32,
    "member_p": np.float32,
    "member_mech_ptr": np.int32,
    "member_mechs": np.int32,
    "member_mech_p": np.float32,
}


class LadderGraph(ctypes.Structure):
    """Mirrors `LadderGraph` in `ladder_graph.h`; the field order must match."""

    _fields_ = [
        ("n_wire", ctypes.c_int),
        ("max_rounds", ctypes.c_int),
        ("max_members", ctypes.c_int),
        ("max_dummy", ctypes.c_int),
        *[
            (name, INT_PTR if dt is np.int32 else FLOAT_PTR)
            for name, dt in GRAPH_ARRAYS.items()
        ],
    ]


def _c(a: npt.ArrayLike, dtype: type[np.generic]) -> npt.NDArray[Any]:
    """C-contiguous, never empty (a zero-size array has no address to pass)."""
    a = np.ascontiguousarray(np.asarray(a).reshape(-1), dtype=dtype)
    return a if a.size else np.zeros(1, dtype=dtype)


def ladder_graph(
    arrays: Mapping[str, npt.ArrayLike],
    max_rounds: int,
    max_members: int,
    max_dummy: int,
) -> tuple[LadderGraph, dict[str, npt.NDArray[Any]]]:
    """
    Point a `LadderGraph` at a graph's CSR arrays.

    Args:
        arrays: `GRAPH_ARRAYS`' arrays, in the kernel's columns.
        max_rounds: Most rounds of one wire of the graph, at least.
        max_members: Most members of one round, at least.
        max_dummy: Most mechanisms of one member, at least.

    Returns:
        `(LadderGraph, arrays)`: keep `arrays` alive as long as the struct is
        in use, since the struct points into them.

    """
    a = {name: _c(arrays[name], dt) for name, dt in GRAPH_ARRAYS.items()}
    n_wire = int(np.asarray(arrays["round_ptr"]).size) - 1
    g = LadderGraph(
        n_wire=n_wire,
        max_rounds=int(max_rounds),
        max_members=int(max_members),
        max_dummy=int(max_dummy),
        **{
            name: v.ctypes.data_as(INT_PTR if v.dtype == np.int32 else FLOAT_PTR)
            for name, v in a.items()
        },
    )
    return g, a


def sweep_scratch(
    max_rounds: int, max_members: int, max_dummy: int
) -> npt.NDArray[np.float32]:
    """
    Allocate the sweep's scratch for a graph of these widths.

    The size is the C `ladder_scratch_floats`, which owns the layout.

    Args:
        max_rounds: Most rounds of one wire.
        max_members: Most members of one round.
        max_dummy: Most mechanisms of one member.

    Returns:
        float32 scratch, at least one entry.

    """
    n = load_lib().ladder_scratch_floats(
        int(max_rounds), int(max_members), int(max_dummy)
    )
    return np.empty(max(int(n), 1), dtype=np.float32)


__all__ = ["GRAPH_ARRAYS", "LadderGraph", "ladder_graph", "sweep_scratch"]
