"""
`protocol.ShotBatch`: a sub-batch keeps every field's rows aligned, with the
priors on the host or on the card (a window decoder that takes device priors,
`window.AlgWindowDecoder`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from alg_decoder.protocol import ShotBatch


def _batch(llr: Any) -> ShotBatch:
    n = int(llr.shape[0])
    return ShotBatch(
        det_values=np.arange(n * 3, dtype=np.uint8).reshape(n, 3),
        channel_llr=llr,
        shot_ids=np.arange(10, 10 + n),
        wire_active=np.arange(2 * n).reshape(2, n) % 3 == 0,
    )


@pytest.mark.gpu
def test_a_sub_batch_of_priors_on_the_card_stays_on_the_card(cupy: Any) -> None:
    llr = np.random.default_rng(2).random((6, 5)).astype(np.float32)
    host, card = _batch(llr), _batch(cupy.asarray(llr))
    rows = [4, 0, 2]
    for take in (
        lambda b: b.select(rows),
        lambda b: b.without([{"shot_id": 11}, {"shot_id": 13}]),
    ):
        want, got = take(host), take(card)
        assert isinstance(got.channel_llr, cupy.ndarray)
        assert got.channel_llr.flags.c_contiguous
        assert cupy.asnumpy(got.channel_llr).tobytes() == want.channel_llr.tobytes()
        assert np.array_equal(got.shot_ids, want.shot_ids)
        assert np.array_equal(got.det_values, want.det_values)
        assert np.array_equal(got.wire_active, want.wire_active)
    assert len(card.select([])) == 0
