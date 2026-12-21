"""
T2 decodes a shot the same in any batch: every relay batch draws one gamma
schedule, keyed by the prior entry and the leg only. The shots are hard enough
(a 2-iteration first leg) that most accepts come from the drawn legs.

The shipped relay-vote stages are held to the same on lossy shots.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from alg_decoder.config import Config
    from alg_decoder.decoder import CascadeResult
    from alg_decoder.dem_tools.context import DemContext

KNOBS = {"quorum": 1, "num_sets": 8, "gamma0_iters": 2, "leg_max_iter": 12}


def _shots(
    ctx: DemContext, n: int, rng: np.random.Generator
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    e = np.zeros((n, ctx.num_mech), dtype=np.int64)
    for b in range(n):
        e[b, rng.choice(ctx.num_mech_pauli, size=8 + b % 10, replace=False)] = 1
    det = (np.asarray(ctx.H_csr @ e.T) % 2).T.astype(np.uint8)
    meas_lost = rng.random((n, ctx.num_measurements)) < 3e-3
    return det, meas_lost


def _run(
    ctx: DemContext,
    det: npt.NDArray[np.uint8],
    meas_lost: npt.NDArray[np.bool_],
    batch_size: int,
    chunk_size: int,
) -> Any:
    from legacy_specs import decoder_of

    from alg_decoder.decoder import Decoder

    knobs = {**KNOBS, "batch_size": batch_size, "chunk_size": chunk_size}
    spec = [{"kind": "gpu_relay", "name": "T2", "knobs": knobs}]
    dec = decoder_of(ctx, spec, blend_alpha=1.0)
    assert isinstance(dec, Decoder)
    return dec.decode(det, meas_lost, project=False).result


def _same(a: Any, b: Any) -> None:
    np.testing.assert_array_equal(a.corrections, b.corrections)
    np.testing.assert_array_equal(a.accept_tier, b.accept_tier)


def test_a_shot_decodes_the_same_in_any_batch(dem_ctx: DemContext, cupy: Any) -> None:
    det, meas_lost = _shots(dem_ctx, 64, np.random.default_rng(3))
    ref = _run(dem_ctx, det, meas_lost, 16, 16)
    assert ref.accept_tier.tolist().count("T2") >= 16  # the relay did the work
    _same(_run(dem_ctx, det, meas_lost, 16, 64), ref)  # one call, four relay batches
    _same(_run(dem_ctx, det, meas_lost, 16, 1), ref)  # batch-1 calls
    _same(_run(dem_ctx, det, meas_lost, 64, 64), ref)  # a wider relay batch
    perm = np.random.default_rng(4).permutation(len(det))
    shuffled = _run(dem_ctx, det[perm], meas_lost[perm], 16, 64)
    np.testing.assert_array_equal(shuffled.corrections, ref.corrections[perm])
    np.testing.assert_array_equal(shuffled.accept_tier, ref.accept_tier[perm])


def _vote_config(
    batch_size: int | None = None, chunk_size: int | None = None
) -> Config:
    """
    The relay-vote config, every stage at `batch_size` and `chunk_size`
    (None: the shipped one).
    """
    from alg_decoder import config

    cfg = config.named("loss_relay_vote_8ms_2026_11")
    stages = {
        name: replace(
            ex,
            batch_size=ex.batch_size if batch_size is None else batch_size,
            chunk_size=ex.chunk_size if chunk_size is None else chunk_size,
        )
        for name, ex in cfg.execution.stages.items()
    }
    return replace(cfg, execution=replace(cfg.execution, stages=stages))


def _same_shots(
    got: CascadeResult, ref: CascadeResult, rows: npt.NDArray[np.int64]
) -> None:
    """`got` decoded `ref`'s `rows`, in that order, as `ref` did."""
    np.testing.assert_array_equal(got.corrections, ref.corrections[rows])
    np.testing.assert_array_equal(got.accept_tier, ref.accept_tier[rows])
    np.testing.assert_array_equal(got.accept_weight, ref.accept_weight[rows])


@pytest.mark.slow
def test_the_shipped_vote_stages_decode_a_shot_the_same_in_any_batch(
    dem_ctx: DemContext, cupy: Any
) -> None:
    from alg_decoder.decoder import Decoder

    n = 48
    rng = np.random.default_rng(5)
    meas_lost = rng.random((n, dem_ctx.num_measurements)) < 0.02
    e = np.zeros((n, dem_ctx.num_mech), dtype=np.int64)
    for b in range(n):
        e[b, rng.choice(dem_ctx.num_mech_pauli, size=10 + b % 16, replace=False)] = 1
    det = (np.asarray(dem_ctx.H_csr @ e.T) % 2).T.astype(np.uint8)

    def run(dec: Decoder, rows: npt.NDArray[np.int64]) -> CascadeResult:
        return dec.decode(det[rows], meas_lost[rows], project=False).result

    rows = np.arange(n)
    shipped = Decoder(_vote_config(), dem_ctx)
    ref = run(shipped, rows)
    drawn = [str(t).startswith(("LR", "R1")) for t in ref.accept_tier]
    assert sum(drawn) >= 1, f"no accept from the drawn legs: {ref.accept_tier}"
    for part in np.array_split(rows, [5, 23]):  # calls of 5, 18 and 25 shots
        _same_shots(run(shipped, part), ref, part)
    narrow = Decoder(_vote_config(4, 16), dem_ctx)
    _same_shots(run(narrow, rows), ref, rows)  # calls of four relay batches
    perm = np.random.default_rng(6).permutation(n)
    _same_shots(run(narrow, perm), ref, perm)  # shuffled
    single = Decoder(_vote_config(1, 1), dem_ctx)
    _same_shots(run(single, rows), ref, rows)  # batch-1 calls
