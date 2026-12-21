"""
Consensus on the CPU sweeps (P0, P1, P3): converged attempts vote on the
observables; k agreeing votes accept, and any disagreement escalates the shot.

A disagreement leaves the block even if later attempts would rebuild a
majority.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.cpu.strategies import P0Sweep, P1PriorRelay, P3SingleSweep, ShotState

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

N = 6
#: the observable is bit 0 of the correction
L = np.zeros((1, N), dtype=np.uint8)
L[0, 0] = 1
A = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)  # observable 0
A2 = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)  # observable 0, another rep
B = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # observable 1


class _Dec:
    """
    Every leg returns the next scripted outcome: a correction (converged)
    or None (not converged).
    """

    base_seed = 0

    def __init__(self, script: Iterable[npt.NDArray[np.uint8] | None]) -> None:
        self.script, self.calls = list(script), 0

    def _alpha_for(
        self, iters: int, alpha_max: float, tau: float
    ) -> npt.NDArray[np.float32]:
        return np.ones(iters, dtype=np.float32)

    def _next(self) -> tuple[bool, int, npt.NDArray[np.float32]]:
        out = self.script[self.calls]
        self.calls += 1
        llr = np.ones(N, dtype=np.float32)
        if out is None:
            return False, 3, llr
        llr[out.astype(bool)] = -1.0
        return True, 0, llr

    def _call_bp(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iters: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: object,
    ) -> tuple[bool, int, npt.NDArray[np.float32]]:
        return self._next()

    def _relay_bp(
        self, *a: object, **k: object
    ) -> tuple[bool, npt.NDArray[np.uint8] | None, int, npt.NDArray[np.float32]]:
        conv, res, llr = self._next()
        return conv, ((llr < 0).astype(np.uint8) if conv else None), res, llr

    def _coset_key(self, corr: npt.NDArray[np.uint8]) -> bytes:
        return ((L @ corr.astype(np.int64)) % 2).astype(np.uint8).tobytes()


def _shot() -> ShotState:
    return ShotState(
        det_values=np.zeros(3, dtype=np.uint8),
        channel_llr=np.full(N, 5.0, dtype=np.float32),
        key=0,
        buffers=None,  # type: ignore[arg-type]  # the scripted legs read none
        num_mech=N,
    )


def _p0(consensus: int, n: int = 5) -> P0Sweep:
    return P0Sweep(
        variants=[(f"v{i}", 1.0, 0.0, 0) for i in range(n)],
        iters=2,
        alpha_max=0.9,
        tau=5.0,
        consensus=consensus,
    )


def _p1(consensus: int) -> P1PriorRelay:
    return P1PriorRelay(
        priors=[1.0, 0.8, 1.2],
        runs=2,
        iters=2,
        alpha_max=0.9,
        tau=5.0,
        consensus=consensus,
    )


def _p3(consensus: int) -> P3SingleSweep:
    return P3SingleSweep(
        variants=[(f"gc{i}", 1.0, 2, 0.0, 0.9) for i in range(5)],
        n_seeds=1,
        tau=5.0,
        consensus=consensus,
    )


#: a factory of one consensus strategy, from its consensus count
_Make = Callable[[int], P0Sweep | P1PriorRelay | P3SingleSweep]


@pytest.mark.parametrize("make", [_p0, _p1, _p3])
def test_one_is_first_converged_wins(make: _Make) -> None:
    dec = _Dec([None, B, A, A, A])
    hit = make(1).run(cast("CpuEngine", dec), _shot())
    assert hit is not None
    assert np.array_equal(hit, B) and dec.calls == 2


@pytest.mark.parametrize("make", [_p0, _p1, _p3])
def test_agreeing_votes_accept_the_first(make: _Make) -> None:
    dec = _Dec([A, None, A2, A, A])
    hit = make(2).run(cast("CpuEngine", dec), _shot())
    assert hit is not None
    assert np.array_equal(hit, A)
    assert dec.calls == 3  # stops at the second agreeing vote


@pytest.mark.parametrize("make", [_p0, _p3])
def test_a_disagreement_escalates_even_if_later_ones_agree(make: _Make) -> None:
    """Variant 2 disagrees, 3-4 agree: the shot still escalates."""
    dec = _Dec([A, B, A, A, A])
    assert make(3).run(cast("CpuEngine", dec), _shot()) is None
    assert dec.calls == 2


def test_p1_disagreement_escalates() -> None:
    dec = _Dec([A, B, A])
    assert _p1(2).run(cast("CpuEngine", dec), _shot()) is None


def test_too_few_votes_escalate() -> None:
    dec = _Dec([A, None, None, A, None])
    assert _p0(3).run(cast("CpuEngine", dec), _shot()) is None


def test_a_configs_consensus_reaches_the_blocks() -> None:
    from legacy_specs import config_of

    from alg_decoder.stages.cpu import strategy

    cfg = config_of(
        [
            {"kind": "cpu_sweep", "name": "p0", "knobs": {"consensus": 2}},
            {"kind": "cpu_prior_relay", "name": "p1", "knobs": {"consensus": 3}},
            {"kind": "cpu_single_sweep", "name": "p3", "knobs": {"consensus": 3}},
        ]
    )
    by: dict[str, Any] = {
        type(b).__name__: b for b in (strategy(s.knobs) for s in cfg.decoder.stages)
    }
    assert by["P0Sweep"].consensus == 2
    assert by["P1PriorRelay"].consensus == 3
    assert by["P3SingleSweep"].consensus == 3
