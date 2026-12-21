"""
Read off a GPU relay's schedule the order in which each captured iteration
visits the checks, for tests of the check-order rules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP


def iteration_orders(relay: GpuRelayBP) -> list[npt.NDArray[np.int32]]:
    """
    Write out a relay's check order per captured iteration.

    Args:
        relay: the relay.

    Returns:
        int32 `[m]` per iteration, on the host: leg 0's `gamma0_iters`
        iterations, then a later leg's `leg_max_iter`. Under a
        `layer_shuffle` an entry is the cut's layers in that iteration's
        sequence.

    """
    import cupy as cp

    from alg_decoder.gpu.kernels.common import layer_ranges

    ranges = layer_ranges(relay.m, relay.K)
    out = []
    for orders, seqs, n_iters in (
        (relay._orders0, relay._seq0, int(relay.phase.gamma0_iters)),
        (relay._ordersN, relay._seqN, int(relay.phase.leg_max_iter)),
    ):
        for it in range(n_iters):
            order = cp.asnumpy(orders[it % len(orders)][0])
            if seqs is not None:
                seq = seqs[it % len(seqs)]
                order = np.concatenate([order[slice(*ranges[int(k)])] for k in seq])
            out.append(order.astype(np.int32))
    return out
