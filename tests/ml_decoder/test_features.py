"""FeatureGather and scatter_index: the features as one gather of a shot's bits."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_decoder.models.common.features import (  # noqa: E402
    FeatureGather,
    SourceLayout,
    scatter_index,
)

LOSSY = SourceLayout(num_det=2, det_states=3, num_meas=1)


def _lossy_gather() -> FeatureGather:
    # Token 0 holds detector 0's three states and the loss flag; token 1 holds
    # detector 1's dirty state and a static one.
    writes = [
        (0, np.arange(3), LOSSY.det_cell(np.zeros(3, dtype=int), np.arange(3))),
        (0, 3, LOSSY.meas_cell(np.array(0))),
        (1, 0, LOSSY.det_cell(np.array(1), 1)),
        (1, 3, LOSSY.one),
    ]
    return FeatureGather(LOSSY, scatter_index(LOSSY, (2, 4), writes))


def test_a_lossy_shot_gathers_its_state_one_hot_loss_flags_and_constants():
    det = torch.tensor([[True, False], [False, False]])
    dirty = torch.tensor([[True, True], [False, True]])
    lost = torch.tensor([[True], [False]])

    features = _lossy_gather()(det, dirty, lost)

    assert features.dtype == torch.float32 and features.is_contiguous()
    assert features.tolist() == [
        [[0, 0, 1, 1], [1, 0, 0, 1]],
        [[0, 0, 0, 0], [1, 0, 0, 1]],
    ]


def test_missing_flags_contribute_nothing():
    det = torch.tensor([[True, True]])
    zeros = torch.zeros(1, 2, dtype=torch.bool)

    gather = _lossy_gather()

    assert torch.equal(
        gather(det, None, None), gather(det, zeros, torch.zeros(1, 1, dtype=torch.bool))
    )


def test_a_lossless_layout_reads_the_fired_bit_only():
    layout = SourceLayout(num_det=3, det_states=1, num_meas=0)
    index = scatter_index(layout, (1, 3), [(0, np.arange(3), np.array([2, 0, 1]))])
    det = torch.tensor([[True, False, True]])
    dirty = torch.ones(1, 3, dtype=torch.bool)

    features = FeatureGather(layout, index)(det, dirty, None)

    assert features.tolist() == [[[1.0, 1.0, 0.0]]]


def test_a_cell_written_twice_is_refused():
    with pytest.raises(ValueError, match="no gather"):
        scatter_index(LOSSY, (1, 2), [(0, 1, 0), (0, 1, 1)])


def test_a_cell_out_of_range_is_refused():
    with pytest.raises(ValueError, match="out of range"):
        scatter_index(LOSSY, (1, 2), [(0, 2, 0)])
