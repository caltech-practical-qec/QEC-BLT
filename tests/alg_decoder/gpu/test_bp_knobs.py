"""
T1's message-passing knobs, which are `gpu_bp` stage knobs.

The kind's defaults in `legacy_specs` equal `GpuBP`'s own, and each knob that
is set reaches the tier.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import scipy.sparse as sp

#: The `gpu_bp` knobs that are `GpuBP` arguments of the same name.
KNOBS = ("algorithm", "hybrid_sp_iters", "alpha_max", "alpha_tau", "offset")


def test_the_kind_defaults_were_t1s_own() -> None:
    from legacy_specs import KINDS

    from alg_decoder.gpu.bp import GpuBP

    bp = inspect.signature(GpuBP.__init__).parameters
    for knob in KNOBS:
        assert KINDS["gpu_bp"]["knobs"][knob] == bp[knob].default, knob


def test_each_t1_knob_reaches_the_tier(cupy: Any) -> None:
    from legacy_specs import tier_of

    from alg_decoder.dem_tools.map_to_context import lossless_context

    H = sp.csr_matrix(
        np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    )
    L = sp.csr_matrix(np.array([[1, 0, 0, 1]], dtype=np.uint8))
    ctx = lossless_context(H, L, np.array([1e-3, 2e-3, 5e-4, 1e-3]))
    knobs = {
        "algorithm": "min_sum",
        "hybrid_sp_iters": 2,
        "alpha_max": 0.8,
        "alpha_tau": 2.0,
        "offset": 0.25,
    }
    t1 = tier_of(ctx, "gpu_bp", {"k": 3, "iters": 6, **knobs}, blend_alpha=0.0)
    assert (t1.algorithm, t1.hybrid_sp_iters, t1.offset) == ("min_sum", 2, 0.25)
    ramp = 0.8 * (1.0 - np.exp(-(np.arange(6) + 1) / 2.0))
    np.testing.assert_allclose(t1.alpha, ramp.astype(np.float32))
