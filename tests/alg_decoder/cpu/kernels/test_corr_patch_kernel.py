"""
The CPU kernel's correlation patches (`patch.h`, `ladder_sweep_patched.c` and
its dispatch in `checkserial_bp.c`) on the Steane memory's factor graph: the
patched sweep's plain path, the split rounds' distribution, and a CPU decode
with patches.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from decode_contexts import FULL, steane_graph
from graph_sweeps import GraphSweeps

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph

#: float32 message passing along the split rounds
TOL = 1e-4


@pytest.fixture(scope="module")
def ctx(patched_ctx: FactorGraph) -> FactorGraph:
    """The Steane memory's factor graph with its correlated pairs."""
    assert patched_ctx.corr is not None
    return patched_ctx


def _owned(g: FactorGraph) -> npt.NDArray[np.bool_]:
    """The mechanisms a sweep writes: every common and member mechanism."""
    m = np.zeros(g.num_mech, dtype=bool)
    m[np.asarray(g.common_mech, dtype=np.int64)] = True
    m[np.asarray(g.member_mechs, dtype=np.int64)] = True
    return m


def _extrinsics(g: FactorGraph, seed: int = 0) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    chk = np.zeros(g.num_mech, dtype=np.float32)
    chk[g.num_mech_pauli :] = rng.normal(0.0, 2.0, g.num_mech - g.num_mech_pauli)
    return chk


def test_no_active_patch_is_the_plain_kernel_bit_for_bit(ctx: FactorGraph) -> None:
    """
    Within `ladder_sweep_patched.c`, an all-inactive plan equals no plan.
    """
    chk = _extrinsics(ctx, seed=2)
    assert ctx.corr is not None
    off = GraphSweeps(ctx, np.zeros(ctx.corr.num_pairs, bool))
    for _ in range(3):
        assert np.array_equal(off.patched(chk), off.patched(chk, with_patches=False))


@pytest.mark.parametrize("which", ["ctx", "dem_graph"])
def test_the_patched_copys_plain_path_is_ladder_sweep_c_to_float_rounding(
    which: str, request: pytest.FixtureRequest
) -> None:
    """
    The patched copy is a separate translation unit that -ffast-math compiles
    differently, so it agrees with `ladder_sweep.c` only to float rounding; a
    shot without patches runs `ladder_sweep.c` itself.
    """
    ctx = request.getfixturevalue(which)
    sw, owned = GraphSweeps(ctx), _owned(ctx)
    for seed in range(3):
        chk = _extrinsics(ctx, seed=10 + seed)
        copy = sw.patched(chk, with_patches=False)
        orig = sw.plain(chk)
        assert np.abs(orig[owned]).max() > 1.0, "the sweep wrote nothing"
        np.testing.assert_allclose(copy, orig, atol=1e-5, rtol=0)


def test_the_split_rounds_are_the_same_distribution() -> None:
    """
    Splitting rounds at the pairs' cells changes the representation, not the
    model: with no pair on the graph, the split rounds' messages equal the DEM's.
    """
    base = steane_graph()
    split = dataclasses.replace(steane_graph(FULL), corr=None)
    assert len(split.round_P) > len(base.round_P)
    chk, owned = _extrinsics(base, seed=3), _owned(base)
    assert np.array_equal(owned, _owned(split))
    a = GraphSweeps(base).plain(chk)
    b = GraphSweeps(split).plain(chk)
    assert np.abs(a[owned]).max() > 1.0, "the sweep wrote nothing"
    np.testing.assert_allclose(a[owned], b[owned], atol=TOL, rtol=0)


def test_the_cpu_stack_decodes_with_patches(
    ctx: FactorGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    End to end through the CPU stages in loss_mode "ladder": the per-shot views
    carry their active patches, and a shot whose lost wires share a gate decodes.
    """
    from legacy_specs import config_of, cpu

    from alg_decoder.cpu import views
    from alg_decoder.decoder import escalate
    from alg_decoder.loss.masking import loss_masks
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.build import build_stages

    built: list[int] = []
    real = views.ladder_view

    def spy(*a: Any, **k: Any) -> dict[str, Any]:
        v = real(*a, **k)
        built.append(0 if v["patch"] is None else v["patch"][0].n_patch)
        return v

    monkeypatch.setattr(views, "ladder_view", spy)

    corr = ctx.corr
    assert corr is not None
    # Lose both wires of a few correlated gates: their patches are active.
    meas = ctx.wire_meas[corr.wire[:5]].ravel()
    meas_lost = np.zeros((2, ctx.num_measurements), dtype=bool)
    meas_lost[0, meas] = True
    llr, wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    assert (wa[corr.wire[:, 0], 0] & wa[corr.wire[:, 1], 0]).sum() >= 5
    # An all-zero syndrome is accepted before any leg and builds no view.
    err = np.zeros((2, ctx.num_mech), dtype=np.uint8)
    err[:, 0] = 1
    det = ((ctx.H_csr @ err.T) % 2).T.astype(np.uint8)
    cfg = config_of(
        cpu({"loss_mode": "ladder"}, threads=1), blend_alpha=1.0, loss_model=FULL
    )
    stages = build_stages(ctx, cfg)
    batch = ShotBatch(det_values=det, channel_llr=llr, shot_ids=np.arange(2))
    out = escalate(stages, batch, ctx.num_mech)
    assert not out.failed.any()
    np.testing.assert_array_equal((ctx.H_csr @ out.corrections.T % 2).T, det)
    assert max(built) >= 5, f"no shot view carried its patches: {built}"
