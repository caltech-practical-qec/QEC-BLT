"""
`gpu.stage.Consensus` with `agree` (a `gpu_relay_agree` stage): a shot is
accepted once any `agree` of the passes have accepted it with the same
observables. Checked against that definition on random fake passes.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

from alg_decoder.gpu.stage import Consensus


class _Pass:
    """
    A pass that accepts fixed shots with fixed corrections (the shot id
    rides in detector column 0) and records the shots, priors and wire masks
    it was run with.
    """

    def __init__(self, converged: npt.ArrayLike, correction: npt.ArrayLike) -> None:
        self.converged = np.asarray(converged, dtype=bool)
        self.correction = np.asarray(correction)
        self.seen: list[npt.NDArray[np.int64]] = []
        self.masks: list[npt.NDArray[Any]] = []
        self.priors: list[npt.NDArray[Any]] = []

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kw: Any,
    ) -> dict[str, npt.NDArray[Any]]:
        idx = np.asarray(det_values)[:, 0].astype(np.int64)
        self.seen.append(idx)
        if channel_llr is not None:
            self.priors.append(np.asarray(channel_llr))
        if "wire_active" in kw:
            self.masks.append(np.asarray(kw["wire_active"]))
        corr = self.correction[idx].copy()
        return {
            "converged": self.converged[idx].copy(),
            "correction": corr,
            "best_weight": corr.sum(axis=1).astype(np.float64),
        }


def _ids(n: int) -> npt.NDArray[np.int64]:
    det_values = np.zeros((n, 3), dtype=np.int64)
    det_values[:, 0] = np.arange(n)
    return det_values


def _by_definition(
    conv: npt.NDArray[np.bool_],
    corr: npt.NDArray[np.uint8],
    L: sp.csr_matrix,
    agree: int,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """
    The passes in turn: a shot is accepted at the first pass that brings a
    group of passes with equal observables to `agree`; its first pass leads.
    """
    n_pass, n = conv.shape
    obs = [np.asarray(L @ corr[p].T % 2).T for p in range(n_pass)]
    accepted, lead = np.zeros(n, dtype=bool), np.full(n, -1, dtype=np.int64)
    for s in range(n):
        for p in range(n_pass):
            if not conv[p, s]:
                continue
            group = [
                q for q in range(p + 1) if conv[q, s] and (obs[q][s] == obs[p][s]).all()
            ]
            if len(group) >= agree:
                accepted[s], lead[s] = True, group[0]
                break
    return accepted, lead


@pytest.mark.parametrize(
    ("n_pass", "agree"),
    [(n, k) for n, k in itertools.product((2, 3, 5, 9), (1, 2, 3)) if k < n],
)
def test_a_shot_is_accepted_once_that_many_passes_agree(
    n_pass: int, agree: int
) -> None:
    rng = np.random.default_rng(100 * n_pass + agree)
    n = 300
    L = sp.csr_matrix(rng.integers(0, 2, (2, 6), dtype=np.uint8))
    conv = rng.random((n_pass, n)) < 0.6
    # few distinct corrections, so passes often agree
    some = rng.random((n_pass, n, 1)) < 0.5
    corr = (rng.integers(0, 2, (n_pass, n, 6)) * some).astype(np.uint8)
    passes = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
    wire = np.arange(n)[None, :].repeat(2, axis=0)
    llr = np.arange(n * 6, dtype=np.float64).reshape(n, 6)  # one row a shot

    out = Consensus(passes, L, agree).run(_ids(n), llr, wire_active=wire)

    accepted, lead = _by_definition(conv, corr, L, agree)
    assert np.array_equal(out["converged"], accepted)
    assert accepted.any()
    for s in np.flatnonzero(accepted):
        # every row of an accepted shot is its group's first pass's
        assert np.array_equal(out["correction"][s], corr[lead[s], s])
        assert out["best_weight"][s] == corr[lead[s], s].sum()
    # a pass runs on the shots no group has accepted before it, with their
    # priors and masks
    open_ = np.ones(n, dtype=bool)
    for p in range(n_pass):
        if not open_.any():
            assert not passes[p].seen
            continue
        assert np.array_equal(passes[p].seen[0], np.flatnonzero(open_))
        assert np.array_equal(passes[p].priors[0], llr[open_])
        assert np.array_equal(passes[p].masks[0], wire[:, open_])
        open_ &= ~_by_definition(conv[: p + 1], corr[: p + 1], L, agree)[0]


def test_one_pass_alone_is_the_first_to_accept() -> None:
    L = sp.csr_matrix(np.array([[1, 0]], dtype=np.uint8))
    corr = [np.array([[1, 0], [1, 0], [0, 0]]), np.array([[0, 0], [0, 1], [1, 0]])]
    passes = [_Pass([0, 1, 0], corr[0]), _Pass([1, 1, 1], corr[1])]
    out = Consensus(passes, L, 1).run(_ids(3))
    assert out["converged"].tolist() == [True, True, True]
    # shot 1 from pass 0, which accepted it first; the others from pass 1
    assert out["correction"].tolist() == [[0, 0], [1, 0], [1, 0]]
    assert passes[1].seen[0].tolist() == [0, 2]


def test_a_call_with_no_shot_returns_the_first_pass_s_empty_result() -> None:
    L = sp.csr_matrix(np.array([[1, 0]], dtype=np.uint8))
    empty = np.zeros((0, 2), dtype=np.uint8)
    passes = [_Pass(np.zeros(0, dtype=bool), empty) for _ in range(3)]
    out = Consensus(passes, L, 2).run(_ids(0), np.zeros((0, 2)))
    assert out["converged"].shape == (0,) and out["correction"].shape == (0, 2)
    assert len(passes[0].seen) == 1 and not passes[1].seen


@pytest.mark.parametrize("agree", [None, 2])
def test_all_of_the_passes_is_the_rule_of_a_plain_consensus(
    agree: int | None,
) -> None:
    L = sp.csr_matrix(np.array([[1, 0, 0, 0]], dtype=np.uint8))
    c0 = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]])
    c1 = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    p0, p1 = _Pass([1, 1, 0, 1], c0), _Pass([1, 1, 1, 0], c1)
    out = Consensus([p0, p1], L, agree).run(_ids(4), np.zeros((4, 4)))
    assert out["converged"].tolist() == [True, False, False, False]
    # pass 1 ran only on what pass 0 accepted
    assert p1.seen[0].tolist() == [0, 1, 3]


@pytest.mark.parametrize("agree", [0, 3])
def test_an_agree_no_group_could_reach_is_refused(agree: int) -> None:
    with pytest.raises(ValueError, match="agree"):
        Consensus([_Pass([1], [[0]]), _Pass([1], [[0]])], None, agree)
