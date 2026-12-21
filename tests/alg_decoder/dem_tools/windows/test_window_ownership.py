"""
Which window commits each mechanism at a seam: its earliest detector's, as in
QEC-Atom and as an ML window's handoff requires. Pinned on gross r12 at Knill
period 4, c1/b1 (two windows, one interior seam): split ladders, unseen loss
flags, and wires committed without inference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from window_layouts import dem_dir, dem_plan, loss_point

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.windows.plan import WindowPlan

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

#: The committed r12 Knill (period 4) DEM, erase_determined (the default).
POINT = loss_point(12, gadget="knill")
R12 = dem_dir(POINT)
#: R12's windows at c1/b1 over its four units
WINDOWS = ((0, 1, 2), (1, 4, 4))


@pytest.fixture(scope="module")
def r12() -> tuple[DemContext, WindowPlan]:
    # c1/b1 over its four units, QEC-Atom's layout
    plan: WindowPlan = dem_plan(R12, commit=1, buffer=1, windows=WINDOWS)
    return plan.ctx, plan


#: Ladders split across the seam, inferred by the later window with the
#: earlier one's mechanisms absent: one code instance's.
N_PARTIAL = 144


def _rounds(c: DemContext) -> dict[int, list[tuple[float, int]]]:
    """
    Each chain's rounds (by its wire's measurement): `(round_p_empty + the
    members' member_p, number of members)` per round.
    """
    out = {}
    member_p = np.asarray(c.member_p)
    ptr = np.asarray(c.member_ptr)
    for w, m in enumerate(np.asarray(c.wire_meas).tolist()):
        rounds = range(c.round_ptr[w], c.round_ptr[w + 1])
        if len(rounds) >= 2:
            out[m] = [
                (
                    float(c.round_p_empty[r] + member_p[ptr[r] : ptr[r + 1]].sum()),
                    int(ptr[r + 1] - ptr[r]),
                )
                for r in rounds
            ]
    return out


def test_every_column_goes_to_its_earliest_detector(
    r12: tuple[DemContext, WindowPlan],
) -> None:
    """
    Nothing is carried across a seam: each mechanism's owner is its earliest
    detector's window, so no window holds a row an earlier window owns.
    """
    ctx, p = r12
    H = ctx.H_csr.tocsc()
    for c in range(0, H.shape[1], 97):  # a stride keeps the loop quick
        rows = H.indices[H.indptr[c] : H.indptr[c + 1]]
        assert p.owner[c] == p.det_owner[rows].min()
    for g in p.graphs:
        assert (p.det_owner[g.rows] >= g.spec.index).all(), g.spec.index


def test_split_ladders_keep_rungs_normalized(
    r12: tuple[DemContext, WindowPlan],
) -> None:
    """
    A chain split at a seam keeps its rounds and each round's total mass.

    Members an earlier window committed are absent; their probability moves
    into `round_p_empty`.
    """
    ctx, p = r12
    whole = _rounds(ctx)
    n_partial = 0
    for wc in p.window_ctxs:
        for m, rounds in _rounds(wc).items():
            assert len(rounds) == len(whole[m])
            for (mass, n), (gmass, gn) in zip(rounds, whole[m]):
                assert mass == pytest.approx(gmass, abs=1e-12)
                assert n <= gn
            n_partial += any(n < gn for (_, n), (_, gn) in zip(rounds, whole[m]))
    assert n_partial == N_PARTIAL


def test_a_lost_measurement_the_owner_never_sees_is_refused(
    r12: tuple[DemContext, WindowPlan],
) -> None:
    """
    A loss mechanism owned by a window that is never sent its flag would be
    frozen (never selectable) in every shot.
    """
    from alg_decoder.dem_tools.windows import graphs as W

    ctx, p = r12
    n_P = int(ctx.num_mech_pauli)
    W.assert_loss_meas_reach_owner(ctx, p.owner, p.windows)
    loss_meas = W.loss_mech_meas(ctx)
    late = n_P + int(np.nonzero(loss_meas >= p.windows[0].window[1])[0][0])
    bad = p.owner.copy()
    bad[late] = 0
    with pytest.raises(ValueError, match="never sees their lost measurement"):
        W.assert_loss_meas_reach_owner(ctx, bad, p.windows)


def test_a_group_committed_without_its_inference_is_refused(
    r12: tuple[DemContext, WindowPlan],
) -> None:
    from alg_decoder.dem_tools.windows.context import assert_owned_groups_inferred

    ctx, p = r12
    assert_owned_groups_inferred(ctx, p.window_ctxs, p.graphs)
    shuffled = p.window_ctxs[1:] + p.window_ctxs[:1]
    with pytest.raises(ValueError, match="does not infer"):
        assert_owned_groups_inferred(ctx, shuffled, p.graphs)


def test_a_plan_whose_window_drops_a_wire_it_commits_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A plan build refuses a window committing mechanisms of a wire it drops.

    `restrict` without `later` drops the wires each window's end cuts; the
    one-bit Steane memory's windows commit from such wires.
    """
    from problems import circuit_plan, steane_window_context

    from alg_decoder.dem_tools.windows import context as wctx
    from alg_decoder.dem_tools.windows.graphs import WindowGraph

    real = wctx.restrict

    def without_later(
        dem: DemContext,
        graph: WindowGraph,
        *,
        decided: npt.ArrayLike | None = None,
        later: npt.ArrayLike | None = None,
    ) -> DemContext:
        return real(dem, graph, decided=decided)

    monkeypatch.setattr(wctx, "restrict", without_later)
    with pytest.raises(ValueError, match="does not infer"):
        circuit_plan(steane_window_context(12), commit_units=1, buffer_units=1)


# Decode level, through the CPU arm.


@pytest.mark.slow
def test_split_ladder_corrections_reproduce_the_detector_values() -> None:
    """
    Every converged shot's committed correction explains its full detector
    values: the handover composes across windows with ladders split at a seam.
    """
    import stim
    from legacy_specs import cpu, cpu_loss_policy, decoder_of
    from problems import PlanDecoder, decode_plan

    c = stim.Circuit.from_file(f"{R12}/noisy_circuit.stim")
    det, _ = c.compile_detector_sampler(seed=3).sample(64, separate_observables=True)
    meas_lost = np.random.default_rng(1).random((64, c.num_measurements)) < 3e-4
    plan = dem_plan(R12, commit=1, buffer=1, windows=WINDOWS)
    win = decoder_of(plan, cpu(cpu_loss_policy(1.0), threads=8), blend_alpha=1.0)
    assert isinstance(win, PlanDecoder)
    run = decode_plan(win, det, meas_lost, keep_corrections=True)
    H = plan.ctx.H_csr.astype(np.int64)
    assert run.committed is not None
    det_values = ((H @ run.committed.T) % 2).T.astype(np.uint8)
    ok = ~run.failed
    assert ok.any()
    assert np.array_equal(det_values[ok], det.astype(np.uint8)[ok])
