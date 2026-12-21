"""
`GpuStage.run` cuts a batch into calls of `chunk_size` shots: each call gets
its own shots' detector values, priors and wire activity, and each accept is
written back to the shot it came from. Checked over a decoder that records
what it is handed; no device.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


class _Recorder:
    """
    A decoder that keeps what each call hands it and accepts the call's
    odd-numbered shots, their correction their own detector values.
    """

    cost_lane_iters = cost_real_lane_iters = cost_shots = 0
    E = 1

    def __init__(self) -> None:
        self.calls: list[tuple[npt.NDArray[Any], ...]] = []

    def run(
        self,
        det_values: npt.NDArray[Any],
        channel_llr: npt.NDArray[Any],
        *,
        wire_active: npt.NDArray[Any],
    ) -> dict[str, Any]:
        self.calls.append((det_values.copy(), channel_llr.copy(), wire_active.copy()))
        n = len(det_values)
        return {"converged": np.arange(n) % 2 == 1, "correction": det_values.copy()}


def test_every_chunk_decodes_its_own_shots_and_masks() -> None:
    from alg_decoder.gpu.stage import GpuStage
    from alg_decoder.protocol import ShotBatch

    rng = np.random.default_rng(5)
    n_shots, n_det, n_mech, n_wire, chunk = 8, 6, 5, 4, 3
    batch = ShotBatch(
        det_values=rng.integers(0, 2, (n_shots, n_det), dtype=np.uint8),
        channel_llr=rng.normal(size=(n_shots, n_mech)).astype(np.float32),
        shot_ids=np.arange(100, 100 + n_shots, dtype=np.int64),
        wire_active=rng.random((n_wire, n_shots)) < 0.5,
    )
    assert batch.wire_active is not None
    rec = _Recorder()
    out = GpuStage("t2", "T2", rec, chunk).run(batch)

    starts = range(0, n_shots, chunk)
    assert len(rec.calls) == len(starts)
    for st, (det, llr, wa) in zip(starts, rec.calls, strict=True):
        en = min(st + chunk, n_shots)
        assert np.array_equal(det, batch.det_values[st:en])
        assert np.array_equal(llr, batch.channel_llr[st:en])
        assert np.array_equal(wa, batch.wire_active[:, st:en])
    for r in out.results:
        row = int(r["shot_id"]) - 100
        assert (row % chunk) % 2 == 1
        assert np.array_equal(r["correction"], batch.det_values[row])
    assert len(out.results) == sum(
        (np.arange(min(chunk, n_shots - st)) % 2 == 1).sum() for st in starts
    )
