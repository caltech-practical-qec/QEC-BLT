"""
`masking.loss_masks` (one gather over `mech_meas`) equals a per-shot loop, value
for value, on random loss patterns over the r04 factor graph at three blends.
The r04 all-round mechanisms have `all_llr == cond_llr == 0`, so the test gives
them distinct `all_llr` to make the blends differ.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph


def _loop_masks(
    ctx: FactorGraph, meas_lost: npt.NDArray[np.bool_], blend_alpha: float
) -> npt.NDArray[np.float32]:
    """
    Shot by shot: each lost measurement opens the loss mechanisms it owns at
    their static prior; the gauge mechanisms of a lost measurement then take the
    blended all-round LLR `all_llr`.
    """
    n_shots, n_P = meas_lost.shape[0], ctx.num_mech_pauli
    llr = np.tile(ctx.channel_llr_base, (n_shots, 1)).astype(np.float32)
    owner = np.asarray(ctx.mech_meas)
    for b in range(n_shots):
        for m in np.nonzero(meas_lost[b])[0]:
            cols = np.nonzero(owner == m)[0]
            llr[b, n_P + cols] = ctx.cond_llr[cols]
    if blend_alpha > 0:
        for c, m, v in zip(ctx.all_mech, ctx.all_meas, ctx.all_llr):
            static = float(ctx.cond_llr[int(c) - n_P])
            v = float(v)
            val = (
                v if blend_alpha >= 1 else blend_alpha * v + (1 - blend_alpha) * static
            )
            llr[meas_lost[:, int(m)], int(c)] = np.float32(val)
    return llr


@pytest.mark.parametrize("rate", [0.0, 0.002, 0.05])
@pytest.mark.parametrize("blend", [0.0, 0.5, 1.0])
def test_the_gather_is_the_loop(
    dem_graph: FactorGraph, rate: float, blend: float
) -> None:
    from alg_decoder.loss.masking import FROZEN_THR, loss_masks

    n_all = np.asarray(dem_graph.all_mech).size
    assert n_all, "the graph has no all-round mechanism: the blend is untested"
    all_llr = np.random.default_rng(7).uniform(1.0, 8.0, n_all).astype(np.float32)
    dem_ctx = dataclasses.replace(dem_graph, all_llr=all_llr)

    meas_lost: npt.NDArray[np.float64] | npt.NDArray[np.bool_]
    meas_lost = np.random.default_rng(int(rate * 1e4)).random(
        (64, dem_ctx.num_measurements)
    )
    meas_lost = meas_lost < rate
    llr, wa = loss_masks(dem_ctx, meas_lost, blend_alpha=blend)
    assert llr.dtype == np.float32
    np.testing.assert_array_equal(llr, _loop_masks(dem_ctx, meas_lost, blend))
    np.testing.assert_array_equal(wa, meas_lost[:, dem_ctx.wire_meas].T)
    if rate:  # not vacuous: loss mechanisms opened
        assert (llr[:, dem_ctx.num_mech_pauli :] < FROZEN_THR).any()
        # ... and the blend moved the opened all-round mechanisms off cond_llr
        cols = np.asarray(dem_ctx.all_mech, dtype=np.int64)
        opened = meas_lost[:, np.asarray(dem_ctx.all_meas, dtype=np.int64)]
        static = np.asarray(dem_ctx.cond_llr)[cols - dem_ctx.num_mech_pauli]
        moved = llr[:, cols] != static
        assert opened.any()
        assert moved[opened].all() if blend else not moved[opened].any()


def test_every_gauge_column_is_owned_by_its_own_measurement(
    dem_graph: FactorGraph,
) -> None:
    """
    The gather seeds a gauge mechanism wherever its OWNER was lost; a rule by
    `all_meas` seeds it wherever its `all_meas` was. One rule only if they
    agree.
    """
    dem_ctx = dem_graph
    n_P = dem_ctx.num_mech_pauli
    owner = np.asarray(dem_ctx.mech_meas)[np.asarray(dem_ctx.all_mech) - n_P]
    np.testing.assert_array_equal(owner, dem_ctx.all_meas)
