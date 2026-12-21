"""
One decoder per window KIND: the grouping, its guard, and the arm end to end, on
gross144 r24 with Knill every 4 rounds (`knill_r24`; at c1/b1 windows 1-3 are
BODY windows). A window decoded by the wrong instance, or with its mechanisms in
the wrong order, would put priors on the wrong mechanisms with no error.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from window_layouts import dem_dir, dem_plan, loss_point

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.windows import graphs as W
from alg_decoder.dem_tools.windows.context import restrict
from alg_decoder.dem_tools.windows.kinds import (
    assert_same_kind,
    assign_kinds,
    loss_model_differs,
)
from alg_decoder.dem_tools.windows.plan import WindowPlan

if TYPE_CHECKING:
    from problems import PlanDecoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

#: The circuit `knill_r24` is the DEM of.
POINT = loss_point(24, gadget="knill")

#: A plan's window graphs and inference contexts (`r24`).
_Windows = tuple[list[W.WindowGraph], list[DemContext]]


@pytest.fixture(scope="module")
def plan(knill_r24: str) -> WindowPlan:
    """The plan at QEC-Atom's c1/b1 layout."""
    return dem_plan(knill_r24, commit=1, buffer=1)


def _shuffled(
    g: W.WindowGraph, wc: DemContext, seed: int = 0
) -> tuple[W.WindowGraph, DemContext]:
    """
    Window `g` with its lossless mechanisms randomly reordered.

    Everything `assign_kinds` reads is permuted alike; `mechs` stays ascending.
    The circuits' windows already list mechanisms alike, so the guards need this.
    """
    n_P = int(wc.num_mech_pauli)
    rng = np.random.default_rng(seed)
    sigma = np.concatenate([rng.permutation(n_P), np.arange(n_P, g.H.shape[1])])
    return _reordered(g, wc, sigma)


def _reordered(
    g: W.WindowGraph, wc: DemContext, sigma: npt.NDArray[np.int64]
) -> tuple[W.WindowGraph, DemContext]:
    """
    Window `g` with mechanism k taking mechanism sigma[k]'s content.

    `sigma` permutes the lossless mechanisms and leaves the loss block in place.
    """
    n_P = int(wc.num_mech_pauli)
    committed = np.isin(g.mechs, g.commit_mechs)
    g2 = dataclasses.replace(
        g,
        commit_mechs=g.mechs[committed[sigma]],
        H=g.H[:, sigma],
        L=g.L[:, sigma],
        priors=np.asarray(g.priors)[sigma],
    )
    wc2 = copy.copy(wc)
    wc2.pauli_p = np.asarray(wc.pauli_p)[sigma[:n_P]]
    wc2.pauli_llr = np.asarray(wc.pauli_llr)[sigma[:n_P]]
    inv = np.argsort(sigma)  # old mechanism j is now mechanism inv[j]
    pairs = inv[np.asarray(wc.twin_pairs)]
    wc2.twin_pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return g2, wc2


@pytest.fixture(scope="module")
def r24(plan: WindowPlan) -> _Windows:
    """
    The graphs and INFERENCE contexts a real WindowPlan builds, what the
    kinds share.
    """
    return plan.graphs, plan.window_ctxs


def test_body_windows_share_one_kind(r24: _Windows) -> None:
    """
    Three instances for five windows: PROLOGUE, BODY (windows 1-3), EPILOGUE.

    The EPILOGUE window commits units 4-6; the rotation of the live code
    instances shows no period-3 effect.
    """
    gs, wcs = r24
    reps, maps = assign_kinds(gs, wcs)
    assert reps == [0, 1, 4]
    assert [m.kind for m in maps] == [0, 1, 1, 1, 2]


def test_same_kind_is_a_permutation_not_an_offset(r24: _Windows) -> None:
    """
    A reordered window is still its kind, under the permutation that undoes it.

    The loss block is never permuted.
    """
    gs, wcs = list(r24[0]), list(r24[1])
    gs[3], wcs[3] = _shuffled(gs[3], wcs[3])
    _, maps = assign_kinds(gs, wcs)
    n_P = int(wcs[1].num_mech_pauli)
    assert np.array_equal(maps[2].perm, np.arange(maps[2].perm.size))
    assert maps[3].kind == maps[1].kind
    p3 = maps[3].perm
    assert not np.array_equal(p3[:n_P], np.arange(n_P))
    assert np.array_equal(p3[n_P:], np.arange(n_P, p3.size))


def test_every_window_s_perm_is_a_bijection_of_its_mechanisms(
    r24: _Windows,
) -> None:
    """
    Each window's `perm` holds each of its mechanisms once, even when reordered.
    """
    gs, wcs = list(r24[0]), list(r24[1])
    gs[3], wcs[3] = _shuffled(gs[3], wcs[3])
    _, maps = assign_kinds(gs, wcs)
    for g, m in zip(gs, maps, strict=True):
        perm = np.asarray(m.perm)
        assert np.array_equal(np.sort(perm), np.arange(g.H.shape[1]))


def test_permutation_carries_the_observables(r24: _Windows) -> None:
    """
    The shared instance votes on cosets through ITS L, so L must match too.

    Pairing by H alone would hand T2 and T3 a permuted L with no error.
    """
    gs, wcs = r24
    reps, maps = assign_kinds(gs, wcs)
    for m in maps:
        rep = gs[reps[m.kind]]
        assert (gs[m.index].L[:, m.perm] != rep.L).nnz == 0, m.index


def _alike_but_in_L(g: W.WindowGraph, wc: DemContext) -> tuple[int, int]:
    """
    Two lossless mechanisms of window `g`, neither a soft-merge twin, alike in
    rows, prior and commit status but not in which observables they flip.
    """
    Hc, Lc = g.H.tocsc(), g.L.tocsc()
    committed = np.isin(g.mechs, g.commit_mechs)
    twinned = set(np.asarray(wc.twin_pairs)[:, 0].tolist())
    first: dict[tuple[bytes, float, bool], int] = {}
    for k in range(int(wc.num_mech_pauli)):
        if k in twinned:
            continue
        rows = np.sort(Hc.indices[Hc.indptr[k] : Hc.indptr[k + 1]]).tobytes()
        key = (rows, float(g.priors[k]), bool(committed[k]))
        j = first.setdefault(key, k)
        if (Lc[:, j] != Lc[:, k]).nnz:
            return j, k
    raise AssertionError("no two mechanisms alike but in L: the test is vacuous")


def test_mechanisms_alike_but_in_L_are_paired_by_their_L(r24: _Windows) -> None:
    """
    Two BODY-window mechanisms alike except in L, swapped, are paired by L.

    Paired by order alone, each would take the other's observables.
    """
    gs, wcs = list(r24[0]), list(r24[1])
    a, b = _alike_but_in_L(gs[3], wcs[3])
    sigma = np.arange(gs[3].H.shape[1])
    sigma[[a, b]] = [b, a]
    gs[3], wcs[3] = _reordered(gs[3], wcs[3], sigma)
    reps, maps = assign_kinds(gs, wcs)
    assert maps[3].kind == maps[1].kind
    assert (gs[3].L[:, maps[3].perm] != gs[reps[maps[3].kind]].L).nnz == 0


def test_matching_without_priors_is_caught(plan: WindowPlan) -> None:
    """
    Zero priors let H alone pair mechanisms: the per-array check must refuse it.

    Rebuilt from the plan's own ownership with only the priors zeroed.
    """
    ctx = plan.ctx
    gs = W.build_window_graphs(
        ctx.H_csr,
        ctx.L_csr,
        np.zeros(ctx.num_mech),
        plan.owner,
        plan.det_max,
        plan.windows,
    )
    wcs = [restrict(ctx, g, decided=plan.owner < g.spec.index) for g in gs]
    gs[3], wcs[3] = _shuffled(gs[3], wcs[3])
    with pytest.raises(ValueError, match="pauli_p differs"):
        assign_kinds(gs, wcs)


def test_same_kind_guard_rejects_a_changed_prior(r24: _Windows) -> None:
    gs, wcs = r24
    _, maps = assign_kinds(gs, wcs)
    import copy

    wc = copy.copy(wcs[2])
    llr = np.asarray(wc.pauli_llr).copy()
    llr[0] += 1.0
    wc.pauli_llr = llr
    with pytest.raises(ValueError, match="pauli_llr differs"):
        assert_same_kind(gs[1], wcs[1], gs[2], wc, maps[2].perm)


def test_same_kind_guard_rejects_other_twin_pairs(r24: _Windows) -> None:
    """
    A kind's instance fixes its twin pairs: a window with other pairs raises.
    """
    gs, wcs = r24
    _, maps = assign_kinds(gs, wcs)
    wc = copy.copy(wcs[2])
    assert wc.twin_pairs is not None and len(wc.twin_pairs)
    wc.twin_pairs = np.asarray(wc.twin_pairs)[1:]
    with pytest.raises(ValueError, match="twin pairs differ"):
        assert_same_kind(gs[1], wcs[1], gs[2], wc, maps[2].perm)


def test_another_loss_model_is_another_kind_not_an_error(r24: _Windows) -> None:
    """
    A window differing only in its loss model (here `cond_llr`) is its own kind.
    """
    gs, wcs = r24
    wc = copy.copy(wcs[2])
    cond = np.asarray(wc.cond_llr).copy()
    cond[0] += 1.0
    wc.cond_llr = cond
    assert loss_model_differs(wcs[1], wc) == "loss-model field cond_llr differs"
    assert loss_model_differs(wcs[1], wcs[2]) is None
    reps, maps = assign_kinds(gs, [*wcs[:2], wc, *wcs[3:]])
    assert reps == [0, 1, 2, 4]
    assert [m.kind for m in maps] == [0, 1, 2, 1, 3]


@pytest.mark.slow
def test_a_one_bit_memory_s_second_period_is_committed_by_the_prologue_window() -> None:
    """
    One-bit r24 at c1/b1: QEC-Atom's two-period prologue makes one BODY kind.

    A one-bit data wire reaches the next instance's first round, so each body
    window infers and commits from wires its end cuts. The first instance's
    shorter wire ends in the second period: a one-period prologue would make the
    first BODY window a kind of its own (differing in `cond_llr`).
    """
    from window_layouts import dem_n_data, dem_of, units_layout

    from alg_decoder.dem_tools.windows.kinds import match_columns
    from alg_decoder.dem_tools.windows.plan import WindowPlan

    d = dem_dir(loss_point(24))
    p = dem_plan(d, commit=1, buffer=1)
    assert [m.kind for m in p.kind_maps] == [0, 1, 1, 2]
    gs, wcs = p.graphs, p.window_ctxs
    # every body window infers the 144 wires its end cuts, and commits the
    # first mechanisms of each (the early commit one buffer unit makes)
    for g, wc in zip(gs[1:-1], wcs[1:-1]):
        cut = _cut_ladders(p, g, wc)
        assert cut.sum() == 144
        assert _commits_from(p, g, wc, cut) == 144

    path = f"{d}/noisy_circuit.stim"
    # c1/b1 over the Pauli layer's units: the seams' periods, the last two
    # periods the epilogue
    pauli = ((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 7, 7))
    plain = WindowPlan(
        dem_of(d),
        path,
        layout=units_layout(path, pauli, commit=1, buffer=1),
        n_data=dem_n_data(d),
    )
    assert [m.kind for m in plain.kind_maps] == [0, 1, 2, 2, 3]
    gs, wcs = plain.graphs, plain.window_ctxs
    assert match_columns(gs[1], wcs[1], gs[2], wcs[2]) is not None
    assert loss_model_differs(wcs[1], wcs[2]) == "loss-model field cond_llr differs"


def _chain_mechs(p: WindowPlan, wc: DemContext) -> list[npt.NDArray[np.int64]]:
    """
    The whole DEM's ladder mechanisms (commons and members, global indices)
    of each of the window's wires of two or more rounds.
    """
    ctx = p.ctx
    n_P = int(ctx.num_mech_pauli)
    rounds = np.diff(np.asarray(ctx.round_ptr))
    round_meas = np.repeat(np.asarray(ctx.wire_meas), rounds)
    member_meas = np.repeat(round_meas, np.diff(ctx.member_ptr))
    edge_meas = np.repeat(member_meas, np.diff(ctx.member_mech_ptr))
    common_meas = round_meas[np.asarray(ctx.common_round)]
    chains = np.asarray(wc.wire_meas)[np.diff(np.asarray(wc.round_ptr)) >= 2]
    return [
        n_P
        + np.concatenate(
            [
                np.asarray(ctx.common_mech, dtype=np.int64)[common_meas == m],
                np.asarray(ctx.member_mechs, dtype=np.int64)[edge_meas == m],
            ]
        )
        for m in chains.tolist()
    ]


def _cut_ladders(
    p: WindowPlan, g: W.WindowGraph, wc: DemContext
) -> npt.NDArray[np.bool_]:
    """Which of the window's chains have a mechanism past its end."""
    return np.asarray(
        [
            bool(((p.owner[m] > g.spec.index) & ~np.isin(m, g.mechs)).any())
            for m in _chain_mechs(p, wc)
        ]
    )


def _commits_from(
    p: WindowPlan,
    g: W.WindowGraph,
    wc: DemContext,
    which: npt.NDArray[np.bool_],
) -> int:
    """How many of the window's chains `which` it commits a mechanism of."""
    mechs = [m for m, w in zip(_chain_mechs(p, wc), which) if w]
    return sum(bool(np.isin(m, g.commit_mechs).any()) for m in mechs)


def test_a_window_holds_the_whole_dems_twins_not_its_own(plan: WindowPlan) -> None:
    """
    A window's twin pairs are the whole DEM's within it, not its local lookalikes.

    Local lookalikes may differ outside the window; merging one would change
    what the window commits.
    """
    from alg_decoder.dem_tools.context import derive_twin_pairs

    whole = np.asarray(plan.ctx.twin_pairs)
    assert np.array_equal(whole, derive_twin_pairs(plan.ctx))
    local_only = 0
    for g, wc in zip(plan.graphs, plan.window_ctxs, strict=True):
        cols = np.asarray(g.mechs)
        held = np.isin(whole, cols).all(axis=1)
        want = np.searchsorted(cols, whole[held])
        assert np.array_equal(np.asarray(wc.twin_pairs), want)
        own = derive_twin_pairs(wc)
        local_only += len({*map(tuple, own.tolist())} - {*map(tuple, want.tolist())})
    assert local_only  # r24 shows the trap: pairs alike in a window only


def test_the_plan_fingerprint_covers_every_window_s_measurement_fields(
    plan: WindowPlan,
) -> None:
    """
    Changing any window's measurement-keyed field changes the plan fingerprint.

    Kinds do not compare these fields, but each window's masks read its own.
    """
    from alg_decoder.dem_tools.windows.kinds import MEAS_KEYED_FIELDS

    (w, *_) = [i for i in range(len(plan.graphs)) if i not in plan.kind_reps]
    base = plan.fingerprint
    for f in MEAS_KEYED_FIELDS:
        other = copy.copy(plan)  # the fixture's plan stays as it is
        other.__dict__.pop("fingerprint", None)
        v = getattr(plan.window_ctxs[w], f)
        moved = (
            {m + 1: ml for m, ml in v.items()}
            if isinstance(v, dict)
            else np.asarray(v) + 1
        )
        other.window_ctxs = list(plan.window_ctxs)
        other.window_ctxs[w] = dataclasses.replace(
            plan.window_ctxs[w], **cast(dict[str, Any], {f: moved})
        )
        assert other.fingerprint != base, f
    assert plan.fingerprint == base


@pytest.mark.slow
def test_shared_instances_decode_like_per_window_ones(knill_r24: str) -> None:
    """
    Sharing an instance must not change the decoded coset.

    Not bit-equality: the kind's mechanism order changes tie-breaking, so a
    correction may differ by a stabilizer; detector values and logicals agree.
    """
    import stim
    from legacy_specs import cpu, cpu_loss_policy, decoder_of
    from problems import PlanDecoder, decode_plan

    specs = cpu(cpu_loss_policy(1.0), threads=8)

    def windowed(share_kinds: bool) -> PlanDecoder:
        plan = dem_plan(knill_r24, commit=1, buffer=1, share_kinds=share_kinds)
        dec = decoder_of(plan, specs, blend_alpha=1.0)
        assert isinstance(dec, PlanDecoder)
        return dec

    a, b = windowed(True), windowed(False)
    assert len(a.plan.kind_reps) == 3 and len(b.plan.kind_reps) == 5

    c = stim.Circuit.from_file(f"{knill_r24}/noisy_circuit.stim")
    det, _ = c.compile_detector_sampler(seed=7).sample(60, separate_observables=True)
    n_meas = a.plan.ctx.num_measurements
    meas_lost = np.random.default_rng(3).random((60, n_meas)) < 2e-4
    ra = decode_plan(a, det, meas_lost, keep_corrections=True)
    rb = decode_plan(b, det, meas_lost, keep_corrections=True)
    assert np.array_equal(ra.obs, rb.obs)
    assert ra.committed is not None and rb.committed is not None
    d = (ra.committed ^ rb.committed).astype(np.uint8)
    assert not ((a.plan.ctx.H_csr @ d.T) % 2).any(), (
        "shared instance changed the detector values"
    )
    L = a.plan.ctx.L_csr.astype(np.uint8)
    assert not ((L @ d.T) % 2).any(), "shared instance changed a logical"


def test_a_buffer_shorter_than_the_next_commit_is_still_visible(
    plan: WindowPlan, knill_r24: str
) -> None:
    """
    At c2/b1 each window still sees its one-unit buffer, half the next commit.

    Visibility is per measurement, not per window: per window it would be empty.
    """
    p = dem_plan(knill_r24, commit=2, buffer=1, dem=plan.ctx)
    assert [g.spec.kind for g in p.graphs][-1] == "epilogue"
    for g in p.graphs[:-1]:
        lo, hi = g.spec.buffer
        in_buffer = (p.det_max[g.rows] >= lo) & (p.det_max[g.rows] < hi)
        assert in_buffer.sum() > 0, f"window {g.spec.index} sees none of its buffer"
        assert np.all(p.det_max[g.rows] < hi)  # and nothing past it
