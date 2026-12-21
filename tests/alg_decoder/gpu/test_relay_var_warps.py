"""
T2's per-variable kernels at one warp per block and at four
(`gpu.kernels.common.var_warps`). Each thread does the same arithmetic in the
same order either way, so the decode is bit-identical; forcing both widths
checks this on any card.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from alg_decoder.loss.graph import FactorGraph

    #: The `loss_shots` fixture: `(det_values, channel_llr, wire_active)` of
    #: `n_shots` shots of a context.
    LossShots = Callable[..., tuple[npt.NDArray[Any], ...]]


@pytest.mark.gpu
@pytest.mark.parametrize("blend_alpha", [0.0, 1.0])
def test_four_warps_per_block_decode_as_one(
    cupy: Any,
    dem_graph: FactorGraph,
    loss_shots: LossShots,
    monkeypatch: pytest.MonkeyPatch,
    blend_alpha: float,
) -> None:
    from legacy_specs import tier_of

    from alg_decoder.gpu import relay

    if blend_alpha:  # shots with loss, the ladder sweeping inside the legs
        det_values, llr, wa = loss_shots(dem_graph, 256, 20261022)
        kw: dict[str, Any] = {"channel_llr": llr, "wire_active": wa}
    else:  # Pauli errors at the base priors, as in `test_relay_latch.py`
        rng = np.random.default_rng(20261022)
        llr = dem_graph.channel_llr_base.astype(np.float64)
        p = np.clip(2.0 / (1.0 + np.exp(llr)), 0.0, 0.5)
        err = (rng.random((256, p.size)) < p).astype(np.uint8)
        det_values, kw = ((dem_graph.H_csr @ err.T).T % 2).astype(np.uint8), {}
    knobs = {"num_sets": 8, "leg_max_iter": 20, "gamma0_iters": 40}
    outs = []
    for warps in (1, 4):
        monkeypatch.setattr(relay, "var_warps", lambda warps=warps: warps)
        tier = tier_of(dem_graph, "gpu_relay", knobs, blend_alpha=blend_alpha)
        assert tier._var_warps == warps
        outs.append(tier.run(det_values, **kw))
    one, four = outs
    assert one["converged"].any()
    for k, a in one.items():
        if isinstance(a, np.ndarray) and a.dtype != object:
            np.testing.assert_array_equal(a, four[k], err_msg=k)
