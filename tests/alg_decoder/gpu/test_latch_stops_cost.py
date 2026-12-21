"""
`LatchStops` counts the iterations each stop ran (`n_iters_used`), not the
stop's cap, and reports the most any piece of a stop ran.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from alg_decoder.gpu.stage import LatchStops


class _FakeTier:
    """
    A latched BP that converges every lane and reports `used[call]` iterations
    for its `call`-th run, against a cap of `n_iters`.
    """

    def __init__(self, n_iters: int, used: list[int]) -> None:
        self.n_iters, self.used, self.calls = n_iters, used, 0

    def run(
        self,
        det_values: npt.NDArray[Any],
        channel_llr: object = None,
        **kw: Any,
    ) -> dict[str, Any]:
        n = det_values.shape[0]
        used = self.used[self.calls]
        self.calls += 1
        return {
            "converged": np.ones(n, dtype=bool),
            "correction": np.zeros((n, 2), dtype=np.uint8),
            "best_residual": np.zeros(n, dtype=np.int32),
            "n_iters_used": used,
            "posterior_llr": np.empty((n, 0), dtype=np.float32),
        }


def test_stops_count_the_iterations_run_not_the_cap() -> None:
    tier = _FakeTier(n_iters=100, used=[7, 3])
    stops = LatchStops([tier], width=4)  # type: ignore[list-item]
    out = stops.run(np.zeros((6, 3), dtype=np.uint8))  # two pieces: 4 + 2 shots
    assert stops.cost_lane_iters == 4 * 7 + 4 * 3  # padded to 4 lanes each
    assert stops.cost_real_lane_iters == 4 * 7 + 2 * 3
    assert out["n_iters_used"] == 7  # the most any piece ran
