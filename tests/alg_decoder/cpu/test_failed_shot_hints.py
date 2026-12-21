"""A failed shot carries its warm start out of the CPU engine."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from cpu_batch import decode_batch


def test_a_failed_shot_always_carries_its_warm_start() -> None:
    """
    The result always carries the best posterior of each failed row.

    The fourth check is the parity of the other three, so an odd-weight
    syndrome has no correction: that shot fails and carries its posterior; the
    other converges and carries none.
    """
    from legacy_specs import engine

    H = sp.csr_matrix(
        np.array(
            [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]], dtype=np.uint8
        )
    )
    dec = engine(H, np.full(4, 1e-3))
    det = np.array([[1, 0, 0, 1], [1, 0, 0, 0]], dtype=np.uint8)
    r = decode_batch(dec, det, n_threads=1)
    assert r.converged.tolist() == [True, False]
    assert sorted(r.best_llr) == [1]
    hint = r.best_llr[1]
    assert hint.dtype == np.float32 and hint.shape == (4,)
    assert np.isfinite(hint).all()


def test_a_shot_keeps_the_posterior_of_its_lowest_residual() -> None:
    """
    `ShotState.track` keeps a posterior only when its residual is lower than
    the kept one's: a later leg that does no better leaves the warm start.
    """
    from typing import cast

    from alg_decoder.cpu.bp import LegContext
    from alg_decoder.cpu.strategies import ShotState

    shot = ShotState(
        det_values=np.zeros(2, np.uint8),
        channel_llr=np.zeros(3, np.float32),
        key=0,
        buffers=cast(LegContext, None),
        num_mech=3,
    )
    posteriors = [np.full(3, float(i), np.float32) for i in range(4)]
    for res, llr in zip([5, 3, 4, 3], posteriors, strict=True):
        shot.track(res, llr)
    assert shot.best_res == 3 and shot.best_llr is posteriors[1]
