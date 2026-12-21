"""
The soft-conditional merge, a mechanism of the GPU ladder sweep.

`sweep.LadderSweepGpu` composes it once `enable_soft` hands it a soft plan's
tables (`soft_merge.soft_tables`). A twin is a loss mechanism on an edge of the
factor graph: a common edge or a member edge. The kernels' `SWEEP_SOFT` section
turns a soft edge's factor into the general conditional at a = xor_p(q, s),
c = s, with q the edge's own probability. The tables hold one entry per edge:
`p1c` and its blockers over the common edges (`common_mech` order), `p1x` over
the member edges (`member_mechs` order). A twin on no edge merges by prior XOR
on the host (`soft_merge.PriorXorMerge`), never here.

An edge is soft on a lane iff it has a Pauli twin and none of that Pauli's
earlier twins is live, where live means the lane's prior is below the freeze
threshold. No writer changes a mechanism's liveness during a decode (the sweep
writes only active wires' mechanisms, capped below the threshold; the host's
prior XOR leaves a live twin live). The kernels read liveness where needed
(`soft_p1`), so there is no per-lane state: the relay's rebatch and a reused
bundle need nothing more.
"""

from __future__ import annotations

from typing import Any

import numpy.typing as npt

from alg_decoder.gpu.kernels.sweep import SweepState, upload

#: One table set on the device: `(p1, ptr, col)`.
DeviceTables = tuple[Any, Any, Any]


def device_tables(
    tables: dict[str, npt.NDArray[Any]],
) -> tuple[DeviceTables, DeviceTables]:
    """
    Put the soft plan's host arrays on the device.

    Args:
        tables: the soft plan's host arrays (`soft_merge.soft_tables`), keys
            `p1<k>`, `ptr<k>`, `col<k>` for k in `c` (the common edges) and
            `x` (the member edges).

    Returns:
        `(p1, ptr, col)` of the common edges and of the member edges; an
        empty array uploads as one zero.

    """
    import cupy as cp

    c, x = (
        (
            upload(tables[f"p1{k}"], cp.float32),
            upload(tables[f"ptr{k}"], cp.int32),
            upload(tables[f"col{k}"], cp.int32),
        )
        for k in "cx"
    )
    return c, x


class SoftState(SweepState):
    """
    The soft plan's device tables, passed to both kernels after the plain
    arguments; no per-batch state.

    Args:
        tables: the soft plan's host arrays (`soft_merge.soft_tables`).

    """

    def __init__(self, tables: dict[str, npt.NDArray[Any]]) -> None:
        self.c, self.x = device_tables(tables)

    def chain_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the common edges' and the member edges' tables.

        Args:
            n_lanes: batch width (unused: nothing per batch).

        Returns:
            The kernel arguments.

        """
        return self.c + self.x

    def one_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the same tables; the one-round kernel reads only the member
        edges' but takes both (`SOFT_ARGS`).

        Args:
            n_lanes: batch width (unused: nothing per batch).

        Returns:
            The kernel arguments.

        """
        return self.c + self.x


__all__ = ["SoftState", "device_tables"]
