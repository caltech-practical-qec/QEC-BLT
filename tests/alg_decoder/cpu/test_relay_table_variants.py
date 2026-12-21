"""
A relay table's variants must each really run.

A knob that is accepted and then ignored reads back correctly, so the
multi-variant tier-4 relay is checked by counting BP calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

H = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8))
L = sp.csr_matrix(np.array([[1, 0, 0, 1]], dtype=np.uint8))
PRIORS = np.full(4, 1e-3)

#: Everything but tier 4 switched off, so BP-call counts attribute cleanly.
ONLY_TIER4: dict[str, list[Any]] = dict(
    phase0_variants=[], phase1_priors=[], phase2_variants=[], phase3_single_variants=[]
)


def _counting_decoder(**tiers: Any) -> tuple[CpuEngine, list[int]]:
    dec = engine(H, PRIORS, {**ONLY_TIER4, **tiers}, L=L)
    calls: list[int] = []

    def never_converges(
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iters: int,
        alpha: float,
        seed: int,
        buffers: Any,
    ) -> tuple[bool, int, npt.NDArray[np.float32]]:
        calls.append(iters)
        return False, 3, np.zeros(4, dtype=np.float32)

    dec._call_bp = never_converges
    return dec, calls


def test_every_relay_variant_actually_runs() -> None:
    """Three configured variants cost three variants of BP calls."""
    one, calls_one = _counting_decoder(phase3_relay=[("a", 1.0, 0.0, 3, 20, 0.99)])
    decode_batch(one, np.array([[1, 0, 1]], dtype=np.uint8), n_threads=1)

    three, calls_three = _counting_decoder(
        phase3_relay=[
            ("a", 1.0, 0.0, 3, 20, 0.99),
            ("b", 1.0, 0.0, 3, 50, 0.99),
            ("c", 1.0, 0.0, 5, 50, 0.99),
        ]
    )
    decode_batch(three, np.array([[1, 0, 1]], dtype=np.uint8), n_threads=1)

    assert len(calls_one) == 3
    assert len(calls_three) == 11  # 3 + 3 + 5 legs
    # ... and the per-variant iteration counts reached BP, not just leg counts.
    assert sorted(set(calls_three)) == [20, 50]
