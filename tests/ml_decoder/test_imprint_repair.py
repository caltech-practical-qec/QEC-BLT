"""ImprintRepair: the metacheck parity of a window and the OSD repair of an imprint."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_decoder.models.common.window.imprint_repair import ImprintRepair  # noqa: E402
from ml_decoder.models.common.window.metacheck import (  # noqa: E402
    imprint_metacheck_basis,
)

ROUND_WIDTH = 6
IMPRINT_ROUNDS = 2
COMMIT_ROUNDS = 3
WINDOW_ROUNDS = 5
CPU = torch.device("cpu")


def _basis(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = rng.random((5, IMPRINT_ROUNDS * ROUND_WIDTH)) < 0.4
    return imprint_metacheck_basis(rows)


def _repair(basis: np.ndarray, osd_order: int = 3) -> ImprintRepair:
    return ImprintRepair(basis, COMMIT_ROUNDS, ROUND_WIDTH, osd_order, CPU)


def test_parity_is_the_basis_on_the_xor_of_the_commit_rounds():
    basis = _basis()
    rng = np.random.default_rng(1)
    det = rng.random((32, WINDOW_ROUNDS * ROUND_WIDTH)) < 0.3

    parity = _repair(basis).parity(torch.from_numpy(det)).numpy()

    one_round = basis.reshape(basis.shape[0], IMPRINT_ROUNDS, ROUND_WIDTH)
    one_round = one_round.astype(np.int64).sum(axis=1) % 2
    commit = det[:, : COMMIT_ROUNDS * ROUND_WIDTH].astype(np.int64)
    folded = commit.reshape(-1, COMMIT_ROUNDS, ROUND_WIDTH).sum(axis=1) % 2
    expected = (folded @ one_round.T) % 2 == 1
    assert parity.dtype == np.bool_
    assert np.array_equal(parity, expected)


def test_the_repaired_imprint_meets_every_parity_and_keeps_the_met_rows():
    basis = _basis()
    rng = np.random.default_rng(2)
    logits = torch.from_numpy(
        rng.normal(0.0, 3.0, (64, basis.shape[1])).astype(np.float32)
    )
    imprint = logits > 0
    parity = torch.from_numpy(rng.random((64, basis.shape[0])) < 0.5)

    repaired = _repair(basis).repair(imprint, logits, parity).numpy()

    as_int = basis.T.astype(np.int64)
    met = ((imprint.numpy().astype(np.int64) @ as_int) % 2 == 1) == parity.numpy()
    assert not met.all(axis=1).all()
    assert np.array_equal((repaired.astype(np.int64) @ as_int) % 2 == 1, parity)
    kept = met.all(axis=1)
    assert np.array_equal(repaired[kept], imprint.numpy()[kept])


def test_an_imprint_that_meets_its_parity_is_returned_unchanged():
    basis = _basis()
    imprint = torch.from_numpy(np.random.default_rng(3).random((4, 12)) < 0.5)
    parity = torch.from_numpy(
        (imprint.numpy().astype(np.int64) @ basis.T.astype(np.int64)) % 2 == 1
    )

    repaired = _repair(basis).repair(imprint, torch.zeros(4, 12), parity)

    assert torch.equal(repaired, imprint)


def test_a_negative_osd_order_is_refused():
    with pytest.raises(ValueError, match="osd_order"):
        _repair(_basis(), osd_order=-1)


def test_a_basis_that_does_not_split_into_rounds_is_refused():
    with pytest.raises(ValueError, match="rounds"):
        ImprintRepair(_basis()[:, :-1], COMMIT_ROUNDS, ROUND_WIDTH, 3, CPU)
