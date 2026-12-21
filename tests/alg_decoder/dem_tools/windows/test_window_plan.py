"""
`WindowPlan` tested as built, not re-implemented. Its failure modes (a window
reading future loss flags, a vote on the wrong coset, a prior on the wrong
mechanism, an uncommitted mechanism) still decode, so each is pinned on the
object the decoder uses: gross r12 with Knill every 4 rounds, the smallest
committed circuit where a window has a real future.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import numpy.typing as npt
import pytest
from window_layouts import dem_dir, dem_of, dem_plan, loss_point, units_layout

from alg_decoder.dem_tools.windows.plan import WindowPlan

if TYPE_CHECKING:
    from problems import PlanDecoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from problems import stub_run  # noqa: E402

#: The committed r12 Knill (period 4) DEM, erase_determined (the default).
R12 = dem_dir(loss_point(12, gadget="knill"))

#: R12's windows at (commit, buffer), in its four units: c1/b1 is QEC-Atom's.
WINDOWS = {
    (1, 1): ((0, 1, 2), (1, 4, 4)),
    (2, 1): ((0, 2, 3), (2, 4, 4)),
    (1, 0): ((0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4)),
    (4, 0): ((0, 4, 4),),
}


def _plan(d: str, commit_units: int, buffer_units: int) -> WindowPlan:
    return dem_plan(
        d,
        commit=commit_units,
        buffer=buffer_units,
        windows=WINDOWS[(commit_units, buffer_units)],
    )


@pytest.fixture(scope="module")
def r12() -> WindowPlan:
    return _plan(R12, 1, 1)


def test_qec_atom_lays_out_a_short_circuit_through_a_longer_template() -> None:
    """
    QEC-Atom lays out r12 (one body unit) through a longer circuit's structure.

    At c1/b1 this gives the unit windows these tests use.
    """
    from problems import window_context

    from alg_decoder import problem
    from alg_decoder.dem_tools import circuit_meas as R
    from alg_decoder.dem_tools.windows import graphs as W
    from alg_decoder.dem_tools.windows.layout import UnitLayout

    path = f"{R12}/noisy_circuit.stim"
    flat = R.flat_circuit(path)
    on: dict[str, Any] = dict(
        seams=R.seam_meas(flat, 3 * 144),
        det_max=R.detector_max_meas(flat),
        n_meas=R.n_measurements(flat),
    )
    context = window_context("gross_144_12_12", rounds=12, gadget="knill")
    # QEC-Atom's data roles: Knill's three code instances
    assert problem.data_qubits(context) == 3 * 144
    got = UnitLayout(
        **problem.unit_layout(
            context.structure, rounds=12, commit_units=1, buffer_units=1
        )
    )
    assert got.n_units == 3  # the prologue, one body unit, a 2-unit epilogue
    assert W.windows_of(got, **on) == W.windows_of(
        units_layout(path, WINDOWS[(1, 1)]), **on
    )


def test_a_circuit_with_no_body_unit_is_not_windowed() -> None:
    """
    r04 at one-bit period 2 has no body unit, so QEC-Atom gives no layout.
    """
    from problems import window_context

    with pytest.raises(ValueError, match="cannot tile"):
        window_context("gross_144_12_12", rounds=4, period=2)


def test_plan_graphs_carry_the_base_llrs(r12: WindowPlan) -> None:
    """
    The graphs' priors are the Pauli LLRs, loss mechanisms at `LOSS_BASE_LLR`.

    Kinds match on priors, so zeros would pair mechanisms that differ in prior.
    """
    from alg_decoder.dem_tools.windows.plan import LOSS_BASE_LLR

    ctx = r12.ctx
    base = np.concatenate(
        [ctx.pauli_llr, np.full(ctx.num_mech_loss, LOSS_BASE_LLR, np.float32)]
    ).astype(np.float64)
    for g in r12.graphs:
        assert np.array_equal(g.priors, base[g.mechs])


def test_no_window_reads_a_loss_flag_past_its_end(r12: WindowPlan) -> None:
    """
    Loss flags for measurements after a window's end must not reach its masks.

    Window 0 holds loss mechanisms heralded past its end. A batch losing only
    those measurements leaves window 0's priors unchanged, and changes a later
    window's.
    """
    ctx, g0 = r12.ctx, r12.graphs[0]
    hi = g0.spec.window[1]
    n_P = int(ctx.num_mech_pauli)
    in_w0 = set((g0.mechs[g0.mechs >= n_P] - n_P).tolist())
    future = sorted(
        {int(m) for c, m in enumerate(ctx.mech_meas) if m >= hi and c in in_w0}
    )
    assert future, "fixture no longer has a far-edge ladder: test is vacuous"

    def run(meas_lost: npt.NDArray[np.bool_]) -> list[npt.NDArray[Any]]:
        seen: list[npt.NDArray[Any]] = []

        def decode(kind: int, batch: Any) -> types.SimpleNamespace:
            seen.append(batch.channel_llr.copy())
            shape = batch.channel_llr.shape
            return types.SimpleNamespace(corrections=np.zeros(shape, np.int32))

        det = np.zeros((2, ctx.H_csr.shape[0]), dtype=np.uint8)
        stub_run(r12, det, meas_lost, decode, blend_alpha=1.0)
        return seen

    none = np.zeros((2, ctx.num_measurements), dtype=bool)
    fut = none.copy()
    fut[:, future] = True
    a, b = run(none), run(fut)
    assert np.array_equal(a[0], b[0]), "window 0 read a flag past its end"
    assert any(not np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))


def test_a_plan_streams_only_through_a_gated_template(r12: WindowPlan) -> None:
    """
    Scheduling a longer circuit needs the lost-readout model and a gated template.

    r12 is not gated (two windows, no interior to repeat).
    """
    assert r12.schedule()[0]  # its own circuit needs no gate
    with pytest.raises(ValueError, match="lost_readout="):
        r12.schedule(len(r12.graphs) + 1)
    r12.lost_readout = "erase_determined"
    try:
        with pytest.raises(ValueError, match="has not passed assert_matches_template"):
            r12.schedule(len(r12.graphs) + 1)
    finally:
        r12.lost_readout = None


def test_the_fingerprint_is_the_plans(r12: WindowPlan) -> None:
    """
    Same DEM and window config: same fingerprint (a container's plan is
    compared to the driver's by it); another window config: another.
    """
    again = _plan(R12, 1, 1)
    assert again.fingerprint == r12.fingerprint
    assert _plan(R12, 2, 1).fingerprint != r12.fingerprint


def test_a_plan_refuses_inputs_that_are_not_its_circuit_s(r12: WindowPlan) -> None:
    """
    The driver's loop refuses detector values or loss flags of another
    width, and loss flags for another number of shots, before any window is
    decoded.
    """
    det = np.zeros((4, r12.ctx.H_csr.shape[0]), dtype=np.uint8)
    meas_lost = np.zeros((4, r12.ctx.num_measurements), dtype=bool)

    def never(*_args: object) -> NoReturn:
        raise AssertionError("a window was decoded")

    for d, ls, match in (
        (det[:, 1:], meas_lost, "detector values of shape"),
        (det, meas_lost[:, 1:], "loss flags of shape"),
        (det, meas_lost[:3], r"loss flags of shape \(3, \d+\) for 4 shots"),
    ):
        with pytest.raises(ValueError, match=match):
            stub_run(r12, d, ls, never, blend_alpha=1.0)


def test_a_body_unit_unlike_the_body_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `problem.check_boundary_units` refuses a boundary body unit unlike the body.
    """
    from problems import window_context

    from alg_decoder import problem
    from alg_decoder.dem_tools.windows import boundary_body_units as bbu

    context = window_context("gross_144_12_12", rounds=12, gadget="knill")
    problem.check_boundary_units(dem_of(R12), context.structure, 12)
    monkeypatch.setattr(bbu, "boundary_body_units", lambda *a: (1, 0))
    with pytest.raises(ValueError, match="1 leading and 0 trailing body units"):
        problem.check_boundary_units(dem_of(R12), context.structure, 12)


def test_zero_buffer_is_refused_on_a_loss_dem() -> None:
    """
    With no buffer, a window would own a rung whose loss flag it never sees.

    `assert_loss_meas_reach_owner` refuses it instead of freezing the mechanism.
    """
    with pytest.raises(ValueError, match="never sees their lost measurement"):
        _plan(R12, 1, 0)


def test_kind_contexts_vote_on_commit_columns_only(r12: WindowPlan) -> None:
    """
    A kind's L holds only committed columns, so buffer mechanisms cannot split
    the T2/T3 coset vote.
    """
    for r, kc in zip(r12.kind_reps, r12.kind_ctxs):
        g = r12.graphs[r]
        commit = np.zeros(g.mechs.size, dtype=bool)
        commit[r12.commit_local[r]] = True
        used = np.zeros(g.mechs.size, dtype=bool)
        used[kc.L_csr.tocsc().nonzero()[1]] = True
        assert not (used & ~commit).any(), f"window {r} votes on buffer mechanisms"
        assert used.any()


@pytest.mark.slow
def test_identity_plan_keeps_the_full_L() -> None:
    whole = _plan(R12, 4, 0)
    (kc,) = whole.kind_ctxs
    assert (kc.L_csr != whole.ctx.L_csr).nnz == 0


# Decode level, through the CPU arm.


@pytest.fixture(scope="module")
def r12_inputs() -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    import stim

    c = stim.Circuit.from_file(f"{R12}/noisy_circuit.stim")
    det, obs = c.compile_detector_sampler(seed=3).sample(64, separate_observables=True)
    n_meas = c.num_measurements
    meas_lost = np.random.default_rng(1).random((64, n_meas)) < 3e-4
    return det.astype(np.uint8), meas_lost


def _r12_specs() -> list[dict[str, Any]]:
    """The CPU stack alone (ladder mode, blend 1)."""
    from legacy_specs import cpu, cpu_loss_policy

    return cpu(cpu_loss_policy(1.0), threads=8)


def _r12_decoder(commit_units: int, buffer_units: int) -> PlanDecoder:
    """
    The CPU stack on the r12 DEM, windowed by `WINDOWS[(commit_units, buffer_units)]`.

    c4/b0 (one window) is given by hand: QEC-Atom's layout always has a
    prologue and an epilogue window.
    """
    from legacy_specs import decoder_of
    from problems import PlanDecoder

    plan = _plan(R12, commit_units, buffer_units)
    dec = decoder_of(plan, _r12_specs(), blend_alpha=1.0)
    assert isinstance(dec, PlanDecoder)
    return dec


@pytest.mark.slow
def test_identity_window_is_ladder_cpu_bit_for_bit(
    r12_inputs: tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]],
) -> None:
    """
    One window over the whole circuit equals the batch decoder, bit for bit.
    """
    from legacy_specs import decoder_of
    from problems import decode_plan

    from alg_decoder.decoder import Decoder

    det, meas_lost = r12_inputs
    batch = decoder_of(dem_of(R12), _r12_specs(), blend_alpha=1.0)
    assert isinstance(batch, Decoder)
    r0 = batch.decode(det, meas_lost, project=False)
    one = _r12_decoder(4, 0)
    assert len(one.plan.windows) == 1
    r1 = decode_plan(one, det, meas_lost, keep_corrections=True)
    assert np.array_equal(r0.obs, r1.obs)
    assert r1.committed is not None
    assert np.array_equal(r0.result.corrections, r1.committed)
    assert np.array_equal(r0.result.failed, r1.failed)


@pytest.mark.slow
def test_windowed_corrections_reproduce_the_detector_values(
    r12_inputs: tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]],
) -> None:
    """
    Every converged shot's committed correction explains its full detector
    values: the handover `sigma' = sigma ^ H @ xi` composes across windows.
    """
    from problems import decode_plan

    det, meas_lost = r12_inputs
    win = _r12_decoder(1, 1)
    # 4 units: the prologue's, then the epilogue window committing the other 3
    assert len(win.plan.windows) == 2
    run = decode_plan(win, det, meas_lost, keep_corrections=True)
    H = win.plan.ctx.H_csr.astype(np.int64)
    assert run.committed is not None
    det_values = ((H @ run.committed.T) % 2).T.astype(np.uint8)
    ok = ~run.failed
    assert ok.any()
    assert np.array_equal(det_values[ok], det[ok])


def test_a_window_reads_only_the_loss_flags_it_is_sent(r12: WindowPlan) -> None:
    """
    Masks from `gather_loss` equal those from the full flags cleared past the end.

    A distributed driver sends a window only `loss_visible(t)`.
    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(3)
    meas_lost = rng.random((6, r12.ctx.num_measurements)) < 0.05
    residual = np.zeros((6, 1), np.uint8)
    steps, _, _ = r12.schedule()
    for step in steps:
        g, wc, km = r12.graphs[step.t], r12.window_ctxs[step.t], r12.kind_maps[step.t]
        full = meas_lost.copy()
        full[:, g.spec.window[1] :] = False
        assert np.all(r12.loss_visible(step.t) < g.spec.window[1])
        llr, wa = loss_masks(factor_graph(wc), full, blend_alpha=1.0)
        from alg_decoder.window import window_inputs

        _kind, got = window_inputs(
            r12, step, residual, r12.gather_loss(step, meas_lost), blend_alpha=1.0
        )
        want = np.asarray(llr, np.float64)[:, km.perm].astype(np.float32)
        assert np.array_equal(want, got.channel_llr)
        assert np.array_equal(wa, got.wire_active)


@pytest.mark.parametrize("blend", [1.0, 0.5, 0.0])
def test_window_inputs_lays_out_the_masks_rows_in_the_kind_s_order(
    r12: WindowPlan, blend: float
) -> None:
    """
    `window_inputs` equals `window_masks`' rows in the kind's order, bit for bit.
    """
    from alg_decoder.dem_tools.windows.plan import WindowStep
    from alg_decoder.window import window_inputs, window_masks

    rng = np.random.default_rng(17)
    opened = 0
    for t in range(len(r12.graphs)):
        km = r12.kind_maps[t]
        n_vis = r12.loss_visible(t).size
        loss = np.concatenate(
            [
                np.zeros((2, n_vis), dtype=bool),
                rng.random((5, n_vis)) < 0.004,
                rng.random((3, n_vis)) < 0.4,
                np.ones((1, n_vis), dtype=bool),
            ]
        )
        residual = np.zeros((loss.shape[0], 1), np.uint8)
        llr, wires = window_masks(r12, t, loss, blend_alpha=blend)
        want = np.take(np.asarray(llr, dtype=np.float32), km.perm, axis=1)
        kind, got = window_inputs(
            r12, WindowStep(t, t, 0, 0), residual, loss, blend_alpha=blend
        )
        assert kind == km.kind
        assert got.channel_llr.dtype == np.float32
        assert got.channel_llr.flags.c_contiguous
        assert got.channel_llr.tobytes() == want.tobytes()
        assert np.array_equal(got.wire_active, wires)
        opened += int((want[2:] != want[0]).sum())
    assert opened, "some lost measurement opens a loss mechanism"


@pytest.mark.gpu
def test_window_inputs_lays_out_the_same_priors_on_the_device(
    r12: WindowPlan, cupy: Any
) -> None:
    """
    With `device_base`, `window_inputs` builds the priors on the GPU.

    They match the host layout bit for bit; the other fields stay host arrays.
    """
    from alg_decoder.dem_tools.windows.plan import WindowStep
    from alg_decoder.window import prior_base, window_inputs

    rng = np.random.default_rng(23)
    for t in range(len(r12.graphs)):
        n_vis = r12.loss_visible(t).size
        loss = np.concatenate(
            [
                np.zeros((2, n_vis), dtype=bool),
                rng.random((5, n_vis)) < 0.004,
                np.ones((1, n_vis), dtype=bool),
            ]
        )
        residual = np.zeros((loss.shape[0], 1), np.uint8)
        step = WindowStep(t, t, 0, 0)
        base = cupy.asarray(prior_base(r12, t, blend_alpha=1.0))
        _, host = window_inputs(r12, step, residual, loss, blend_alpha=1.0)
        _, card = window_inputs(
            r12, step, residual, loss, blend_alpha=1.0, device_base=base
        )
        llr = card.channel_llr
        assert isinstance(llr, cupy.ndarray)
        assert llr.dtype == cupy.float32 and llr.flags.c_contiguous
        assert cupy.asnumpy(llr).tobytes() == host.channel_llr.tobytes()
        assert np.array_equal(card.wire_active, host.wire_active)
        assert np.array_equal(card.det_values, host.det_values)
        assert np.array_equal(card.shot_ids, host.shot_ids)
        with pytest.raises(ValueError, match="lossless row"):
            window_inputs(
                r12, step, residual, loss, blend_alpha=1.0, device_base=base[:-1]
            )


def test_window_priors_are_kept_per_blend_and_per_type_of_blend() -> None:
    """
    A plan keeps one set of rows per blend value and type.

    The window's `all_p` is scaled so the blend matters; numpy may round the
    float32 masking product differently by the blend's type.
    """
    import dataclasses

    from problems import steane_window_context

    from alg_decoder import problem
    from alg_decoder.dem_tools.windows.plan import WindowStep
    from alg_decoder.window import _window_priors, window_inputs, window_masks

    plan = problem._template_plan(steane_window_context(12), 1, 1, {})
    t = 1
    ctx = plan.window_ctxs[t]
    plan.window_ctxs[t] = dataclasses.replace(ctx, all_p=np.asarray(ctx.all_p) * 0.37)
    perm = plan.kind_maps[t].perm
    loss = np.random.default_rng(5).random((6, plan.loss_visible(t).size)) < 0.5
    residual = np.zeros((loss.shape[0], 1), np.uint8)
    blends: list[Any] = [1.0, 0.5, np.float32(0.5), 0.3, np.float64(0.3), 0.0]
    rows: dict[str, bytes] = {}
    for _ in range(2):
        for blend in blends:
            llr, _wires = window_masks(plan, t, loss, blend_alpha=blend)
            want = np.take(np.asarray(llr, dtype=np.float32), perm, axis=1)
            _kind, got = window_inputs(
                plan, WindowStep(t, t, 0, 0), residual, loss, blend_alpha=blend
            )
            assert got.channel_llr.tobytes() == want.tobytes(), repr(blend)
            rows[repr(blend)] = want.tobytes()
    assert len({rows["1.0"], rows["0.5"], rows["0.3"], rows["0.0"]}) == 4
    kept = [_window_priors(plan, t, blend) for blend in blends]
    assert len({id(p) for p in kept}) == len(blends)
    assert kept[0] is _window_priors(plan, t, 1.0)


def test_a_plan_s_priors_go_with_the_plan() -> None:
    """The priors are kept by plan and hold no plan alive (`problem.clear_cache`)."""
    import gc
    import weakref

    from problems import steane_window_context

    from alg_decoder import problem, window

    plan = problem._template_plan(steane_window_context(12), 1, 1, {})
    window._window_priors(plan, 0, 1.0)
    assert plan in window._PRIORS
    gone = weakref.ref(plan)
    del plan
    gc.collect()
    assert gone() is None


def test_commit_bits_are_zero_where_no_kind_column_holds_the_mechanism() -> None:
    """
    A committed mechanism that no column of the kind maps to reads 0, as the
    scatter into window order leaves it.
    """
    from alg_decoder.dem_tools.windows.plan import WindowStep

    perm, commit_local = np.array([3, 0, 4]), np.array([0, 1, 4])
    plan = types.SimpleNamespace(
        window_ctxs=[types.SimpleNamespace(num_mech=5)],
        kind_maps=[types.SimpleNamespace(perm=perm)],
        commit_local=[commit_local],
        _commit_srcs={},
    )
    plan._commit_src = lambda t: WindowPlan._commit_src(plan, t)
    corr = np.array([[1, 1, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    local = np.zeros((3, 5), dtype=np.uint8)
    local[:, perm] = corr
    got = WindowPlan.commit_bits(plan, WindowStep(0, 0, 0, 0), corr)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got, local[:, commit_local])
    assert not got[:, 1].any()


def test_loss_model_options_lists_only_the_options_that_are_on() -> None:
    from alg_decoder.dem_tools.windows.plan import loss_model_options

    assert loss_model_options(None) == {}
    assert loss_model_options({"correlation_patches": False}) == {}
    assert loss_model_options({"correlation_patches": True}) == {
        "correlation_patches": True
    }


def test_loss_model_options_refuses_an_unknown_or_non_bool_option() -> None:
    from alg_decoder.dem_tools.windows.plan import loss_model_options

    with pytest.raises(ValueError, match="unknown loss-model option"):
        loss_model_options({"anc_location_priors": True})  # no such option
    with pytest.raises(TypeError, match="must be a bool"):
        loss_model_options({"correlation_patches": 1})


def test_commit_bits_gather_the_scatter_s_bits(r12: WindowPlan) -> None:
    """
    `commit_bits` gathers the committed kind columns; it must give exactly
    what scattering every kind column into window order and reading the
    committed positions gives, on every template window.
    """
    from alg_decoder.dem_tools.windows.plan import WindowStep

    rng = np.random.default_rng(3)
    for t in range(len(r12.graphs)):
        perm = r12.kind_maps[t].perm
        corr = rng.integers(0, 2, size=(5, perm.size)).astype(np.uint8)
        local = np.zeros((5, r12.window_ctxs[t].num_mech), np.int32)
        local[:, perm] = corr
        want = local[:, r12.commit_local[t]].astype(np.uint8)
        got = r12.commit_bits(WindowStep(t, t, 0, 0), corr)
        assert got.dtype == np.uint8
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.int32])
def test_window_commit_is_the_dense_rule_on_the_committed_bits(
    r12: WindowPlan, dtype: type
) -> None:
    """
    `window_commit` gives `L[:, commit] @ xi` and the imprint `H[:, commit] @ xi`.

    `xi` is `commit_bits`; checked on sparse, dense and empty batches.
    """
    from alg_decoder.dem_tools.windows.plan import WindowStep

    rng = np.random.default_rng(11)
    imprints = 0
    for t in range(len(r12.graphs)):
        step = WindowStep(t, t, 0, 0)
        n_kind = np.asarray(r12.kind_maps[t].perm).size
        cols = r12.graphs[t].commit_mechs
        hc = r12.H[:, cols].astype(np.int64)
        lc = r12.ctx.L_csr[:, cols].astype(np.int64)
        imprint = r12.spans[t][2]
        for n, density in ((7, 0.003), (3, 0.5), (4, 0.0), (0, 0.5)):
            corr = (rng.random((n, n_kind)) < density).astype(dtype)
            xi = r12.commit_bits(step, corr).astype(np.int64)
            obs, nxt = r12.window_commit(step, corr)
            assert obs.dtype == np.uint8 and obs.shape == (n, lc.shape[0])
            np.testing.assert_array_equal(obs, (lc @ xi.T % 2).T)
            # the same commit off entries the decoder hands over (no scan)
            rows, at = np.nonzero(corr)
            given = (rows, at, corr[rows, at].astype(np.uint8))
            obs_e, nxt_e = r12.window_commit(step, corr, entries=given)
            assert obs_e.tobytes() == obs.tobytes()
            assert (nxt is None) == (nxt_e is None)
            assert nxt is None or nxt_e.tobytes() == nxt.tobytes()
            if imprint is None:
                assert nxt is None
                continue
            a, b = imprint
            assert nxt is not None and nxt.dtype == np.uint8
            np.testing.assert_array_equal(nxt, (hc[a:b] @ xi.T % 2).T)
            imprints += bool(n and density and nxt.any())
    assert imprints, "some window's commit reaches the next window's rows"


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (5, 8), (4, 29), (64, 1001), (0, 5)])
def test_set_entries_is_nonzero_in_its_order(shape: tuple[int, int]) -> None:
    from alg_decoder.dem_tools.windows.plan import _set_entries

    rng = np.random.default_rng(shape[0] * 1000 + shape[1])
    for dtype in (np.uint8, np.bool_, np.int16, np.int32, np.int64, np.float32):
        for density in (0.0, 0.01, 0.5, 1.0):
            c = (rng.random(shape) < density).astype(dtype)
            if dtype is np.float32 and c.size:
                c.reshape(-1)[0] = -0.0  # set bits, and not an entry
            rows, cols = _set_entries(c)
            want_r, want_c = np.nonzero(c)
            assert rows.tolist() == want_r.tolist()
            assert cols.tolist() == want_c.tolist()
    for dtype in (np.uint8, np.int32):
        view = np.ones((6, 20), dtype=dtype)[::2, 3:17]  # not contiguous
        assert _set_entries(view)[1].tolist() == np.nonzero(view)[1].tolist()
