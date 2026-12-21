"""
What P0 (`cpu.strategies.P0Sweep`) of the shipped boundary fallback hands each
scripted leg: variants in config order, prior
`channel_llr * scale * (1 + N(0, noise_std))`, seed, and one normalization
schedule. At consensus 1 the first variant to converge is the answer.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from alg_decoder import config
from alg_decoder.cpu.strategies import P0Sweep, ShotState
from alg_decoder.stages.cpu import strategy

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

N = 7
KEY = 3
BASE_SEED = 17
#: the observable is bit 0 of the correction
L = np.zeros((1, N), dtype=np.uint8)
L[0, 0] = 1
A = np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.uint8)  # observable 0
B = np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.uint8)  # observable 1
#: the schedule `_alpha_for` hands out, to be found again at every leg
ALPHA = np.array([0.5, 0.25], dtype=np.float32)


class _Dec:
    """Scripted legs that record what each was handed."""

    base_seed = BASE_SEED

    def __init__(self, script: Iterable[npt.NDArray[np.uint8] | None]) -> None:
        self.script = list(script)
        self.schedules: list[tuple[int, float, float]] = []
        self.legs: list[dict[str, object]] = []

    def _alpha_for(
        self, iters: int, alpha_max: float, tau: float
    ) -> npt.NDArray[np.float32]:
        self.schedules.append((iters, alpha_max, tau))
        return ALPHA

    def _call_bp(
        self,
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iters: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: object,
    ) -> tuple[bool, int, npt.NDArray[np.float32]]:
        self.legs.append(
            {"prior": prior.copy(), "iters": iters, "alpha": alpha, "seed": seed}
        )
        out = self.script[len(self.legs) - 1]
        llr = np.ones(N, dtype=np.float32)
        if out is None:
            return False, 3, llr
        llr[out.astype(bool)] = -1.0
        return True, 0, llr

    def _coset_key(self, corr: npt.NDArray[np.uint8]) -> bytes:
        return ((L @ corr.astype(np.int64)) % 2).astype(np.uint8).tobytes()


def _shipped_p0() -> P0Sweep:
    stage = config.named("loss_fallback_cpu_ip_2026_11").decoder.stage("BP_P0")
    p0 = strategy(stage.knobs)
    assert isinstance(p0, P0Sweep)
    return p0


def _shot() -> ShotState:
    return ShotState(
        det_values=np.zeros(3, dtype=np.uint8),
        channel_llr=np.linspace(-2.0, 6.0, N).astype(np.float32),
        key=KEY,
        buffers=None,  # type: ignore[arg-type]  # the scripted legs read none
        num_mech=N,
    )


def _want_prior(
    llr: npt.NDArray[np.float32], scale: float, noise_std: float, seed: int
) -> npt.NDArray[np.float32]:
    if noise_std == 0:
        return llr * scale
    noise = np.random.default_rng(seed).normal(0, noise_std, size=N)
    return llr * scale * (1.0 + noise.astype(np.float32))


def test_the_shipped_variants_are_the_ones_pinned_here() -> None:
    p0 = _shipped_p0()
    assert [tuple(v) for v in p0.variants] == [
        ("std", 1.0, 0.0, 0),
        ("rnd", 1.0, 0.0, 1000000),
        ("opt", 0.8, 0.0, 100000),
        ("pes", 1.2, 0.0, 200000),
        ("thm", 1.0, 0.2, 300000),
    ]
    assert (p0.iters, p0.alpha_max, p0.tau, p0.consensus) == (100, 0.99, 5.0, 1)


def test_each_leg_gets_its_variants_prior_seed_and_the_schedule() -> None:
    p0, shot = _shipped_p0(), _shot()
    dec = _Dec([None] * len(p0.variants))
    assert p0.run(cast("CpuEngine", dec), shot) is None
    assert dec.schedules == [(p0.iters, p0.alpha_max, p0.tau)]
    assert len(dec.legs) == len(p0.variants)
    for vi, (leg, (label, scale, noise_std, offset)) in enumerate(
        zip(dec.legs, p0.variants, strict=True)
    ):
        seed = (BASE_SEED + offset + KEY * 7 + vi * 13) & 0xFFFFFFFF
        assert leg["seed"] == seed, label
        assert leg["iters"] == p0.iters, label
        assert leg["alpha"] is ALPHA, label
        want = _want_prior(shot.channel_llr, scale, noise_std, seed)
        assert np.array_equal(cast("np.ndarray", leg["prior"]), want), label
    # the noisy variant's prior is not its noise-free one
    thm = cast("np.ndarray", dec.legs[4]["prior"])
    assert not np.array_equal(thm, shot.channel_llr)


def test_the_first_variant_in_config_order_to_converge_is_the_answer() -> None:
    """
    `opt` (scale 0.8) converges to A and `thm` to B: the answer is A, and
    no leg after `opt` runs.
    """
    p0, shot = _shipped_p0(), _shot()
    dec = _Dec([None, None, A, None, B])
    hit = p0.run(cast("CpuEngine", dec), shot)
    assert hit is not None and np.array_equal(hit, A)
    assert len(dec.legs) == 3
    priors = [cast("np.ndarray", leg["prior"]) for leg in dec.legs]
    assert np.array_equal(priors[0], shot.channel_llr)
    assert np.array_equal(priors[1], shot.channel_llr)
    assert np.array_equal(priors[2], shot.channel_llr * np.float32(0.8))
