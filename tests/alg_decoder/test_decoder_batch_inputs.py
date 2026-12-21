"""
The loss flags a decoder's batch takes: a loss context needs them, a lossless
one has nothing to read them with, and both mismatches are a `ValueError`.
"""

from __future__ import annotations

import local_configs
import numpy as np
import pytest

from alg_decoder.decoder import Decoder, prepare_loss_batch


def _lossless_decoder() -> Decoder:
    import scipy.sparse as sp

    from alg_decoder.dem_tools.map_to_context import lossless_context

    rng = np.random.default_rng(1)
    H = sp.csr_matrix((rng.random((12, 30)) < 0.2).astype(np.uint8))
    L = sp.csr_matrix((rng.random((1, 30)) < 0.3).astype(np.uint8))
    ctx = lossless_context(H, L, np.full(30, 1e-2))
    return Decoder(local_configs.named("lossfree_items_2026_10_q3"), ctx)


def test_a_loss_context_refuses_missing_loss_flags() -> None:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    ctx = factor_graph(r04_dem())
    det = np.zeros((2, ctx.H_csr.shape[0]), dtype=np.uint8)
    with pytest.raises(ValueError, match="loss flags"):
        prepare_loss_batch(ctx, det, None, blend_alpha=0.0)


def test_a_lossless_context_refuses_loss_flags_it_would_ignore() -> None:
    dec = _lossless_decoder()
    det = np.zeros((2, dec.ctx.num_detectors), dtype=np.uint8)
    flags = np.ones((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="lossless"):
        dec._batch(det, flags)
    assert dec._batch(det, None).det_values.shape == det.shape
    assert dec._batch(det, np.zeros((2, 0), dtype=bool)).det_values.shape == det.shape
