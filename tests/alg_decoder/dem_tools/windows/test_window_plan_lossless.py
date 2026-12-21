"""
A lossless gross144 Z memory through `WindowPlan` (`problems.lossless_plan`):
the DEM tools' DEM laid out by QEC-Atom over one-round units. Checks the window
contents, the commit arithmetic with an oracle decode, and agreement with
QEC-Atom's own streaming protocol (`StreamDEMSampler`, `apply_imprint`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

from alg_decoder.dem_tools.windows.plan import WindowPlan

if TYPE_CHECKING:
    from problems import PlanDecoder
    from qec_atom.experiment import WindowContext
    from qec_atom.simulation.stream_sampler import StreamDEMSampler
    from qec_atom.unit_structure import UnitStructure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from problems import decode_plan, stub_decoder, stub_run  # noqa: E402

CODE = "gross_144_12_12"
DEP = 2e-3
#: (rounds, commit, buffer): no BODY window (17 body units); several; a
#: short commit
LAYOUTS = [(20, 12, 6), (16, 2, 2), (25, 3, 2)]

_PLANS: dict[tuple[int, int, int], WindowPlan] = {}


def _plan(rounds: int, c: int, b: int) -> WindowPlan:
    """
    The lossless window plan of an r`rounds` memory at c/b (built once per
    module).
    """
    if (rounds, c, b) not in _PLANS:
        from problems import lossless_plan

        _PLANS[(rounds, c, b)] = lossless_plan(
            CODE, dep=DEP, rounds=rounds, commit_units=c, buffer_units=b
        )
    return _PLANS[(rounds, c, b)]


def _errors(
    plan: WindowPlan, shots: int, seed: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """
    `shots` true errors drawn from `plan`'s DEM, with their detector values and
    observables.
    """
    dem = plan.ctx
    H, L, p = dem.H_csr, dem.L_csr, dem.pauli_p
    e = (np.random.default_rng(seed).random((shots, p.size)) < p).astype(np.uint8)
    det = (sp.csr_matrix(H) @ e.T % 2).T.astype(np.uint8)
    obs = (sp.csr_matrix(L) @ e.T % 2).T.astype(bool)
    return e, det, obs


def test_the_structure_is_one_round_per_unit_with_span_one() -> None:
    # every window count below assumes both
    from qec_atom.data.stream_shots import stream_circuit

    names = {inst.name for inst in stream_circuit(_context()).flattened()}
    assert not names & {"I_ERROR", "II_ERROR"}, "a loss channel in the circuit"
    st = _structure()
    assert (st.unit_rounds, st.imprint_span) == (1, 1)
    assert st.body.num_detectors == 144


@pytest.mark.parametrize(("rounds", "c", "b"), LAYOUTS)
def test_each_window_is_its_units_of_the_whole_dem(rounds: int, c: int, b: int) -> None:
    """
    Each window's rows, mechanisms and commits follow from the layout and H.

    A mechanism belongs to the unit of its earliest detector; each is committed
    once and every detector is seen.
    """
    plan = _plan(rounds, c, b)
    lay, H = plan.layout, plan.ctx.H_csr.tocsc()
    H.sort_indices()
    assert (np.diff(H.indptr) > 0).all()  # every column has a detector
    first = H.indices[H.indptr[:-1]]
    unit_of = np.searchsorted(np.asarray(lay.unit_detectors), first, side="right") - 1
    committed = np.zeros(H.shape[1], dtype=np.int64)
    seen = np.zeros(H.shape[0], dtype=bool)
    assert not plan.lossy and plan.schedule()[2] == 0
    for g, (u0, uc, u1) in zip(plan.graphs, lay.windows, strict=True):
        rows = np.arange(lay.unit_detectors[u0], lay.unit_detectors[u1])
        assert np.array_equal(g.rows, rows)
        assert np.array_equal(g.mechs, np.flatnonzero((unit_of >= u0) & (unit_of < u1)))
        assert np.array_equal(
            g.commit_mechs, np.flatnonzero((unit_of >= u0) & (unit_of < uc))
        )
        assert (g.H != plan.ctx.H_csr[rows][:, g.mechs]).nnz == 0
        assert (g.L != plan.ctx.L_csr[:, g.mechs]).nnz == 0
        committed[g.commit_mechs] += 1
        seen[g.rows] = True
    assert committed.min() == committed.max() == 1 and seen.all()
    kinds = [plan.window_kind(s) for s in plan.schedule()[0]]
    assert kinds[0] not in kinds[1:] and kinds[-1] not in kinds[:-1]
    assert len(set(kinds[1:-1])) <= 1  # every BODY window is one kind


def test_a_lossless_kind_votes_on_its_window_s_full_L() -> None:
    """
    A lossless kind votes on its window's full L, not the committed columns'.

    Here buffer mechanisms flip observables, so the two differ.
    """
    plan = _plan(16, 2, 2)
    buffer_flips = False
    for r, kc in zip(plan.kind_reps, plan.kind_ctxs, strict=True):
        full = plan.window_ctxs[r].L_csr
        assert kc.L_csr.shape == full.shape and (kc.L_csr != full).nnz == 0, r
        buffer = np.ones(plan.graphs[r].mechs.size, dtype=bool)
        buffer[plan.commit_local[r]] = False
        buffer_flips |= bool(full.tocsc()[:, buffer].nnz)
    assert buffer_flips


def test_a_lossless_plan_runs_without_loss_flags() -> None:
    """
    `decode_plan(dec, det, None)`: a lossless circuit reads no flags;
    zero-width flags are the same thing, and flags of any width are refused.
    """
    plan = _plan(16, 2, 2)
    det = np.zeros((2, plan.n_det_target), dtype=np.uint8)

    class Zero:
        def __init__(self, n: int) -> None:
            self.corrections = np.zeros((2, n), dtype=np.uint8)

    def decode(kind: int, batch: Any) -> Zero:
        assert batch.channel_llr.shape == (2, plan.kind_ctxs[kind].num_mech)
        return Zero(batch.channel_llr.shape[1])

    for meas_lost in (None, np.zeros((2, 0), dtype=bool)):
        res = stub_run(plan, det, meas_lost, decode)
        assert not res.obs.any()
    with pytest.raises(ValueError, match="loss flags of shape"):
        stub_run(plan, det, np.zeros((2, 5), dtype=bool), decode)


def test_a_lossless_plan_decoder_decodes_every_window() -> None:
    """
    The CPU stack on a lossless plan: no loss flags, one label column per
    window, and nearly every shot right.
    """
    from legacy_specs import cpu, decoder_of

    plan = _plan(20, 12, 6)
    _, det, obs = _errors(plan, 6, seed=4)
    dec = decoder_of(plan, cpu(), cpu_threads=4)
    run = decode_plan(cast("PlanDecoder", dec), det)
    tiers = np.stack([np.asarray(w.accept_tier) for w in run.windows], axis=1)
    assert tiers.shape == (6, len(plan.windows))
    assert (run.obs.astype(bool) == obs).all(axis=1).sum() >= 5  # 2e-3: ~all right


class _Out(NamedTuple):
    """One window's decode, as the window loops read it."""

    corrections: npt.NDArray[np.uint8]
    accept_tier: npt.NDArray[np.str_]


class _Oracle:
    """
    Return the true error on each window's mechanisms, in its kind's order.

    Records whether the residual handed in is exactly that error's detector
    values, which holds only if every earlier commit was applied right.
    """

    def __init__(self, plan: WindowPlan, e: npt.NDArray[np.uint8]) -> None:
        self.plan, self.e = plan, e
        self.checks: list[bool] = []
        self.steps = plan.schedule()[0]

    def __call__(self, kind: int, batch: Any) -> _Out:
        step = self.steps[len(self.checks)]
        g, km = self.plan.graphs[step.t], self.plan.kind_maps[step.t]
        assert km.kind == kind
        e_w = self.e[:, g.mechs]
        want = (g.H @ e_w.T % 2).T.astype(np.uint8)
        self.checks.append(bool(np.array_equal(batch.det_values, want)))
        return _Out(e_w[:, km.perm], np.full(e_w.shape[0], "T1"))


@pytest.mark.parametrize(("rounds", "c", "b"), LAYOUTS)
def test_an_oracle_commit_hands_every_window_its_own_detector_values(
    rounds: int, c: int, b: int
) -> None:
    plan = _plan(rounds, c, b)
    e, det, obs = _errors(plan, 8, seed=3)
    oracle = _Oracle(plan, e)
    res = stub_run(plan, det, None, oracle, keep_corrections=True)
    assert len(oracle.checks) == len(plan.windows) and all(oracle.checks)
    assert np.array_equal(res.obs.astype(bool), obs)
    assert np.array_equal(res.committed, e)  # committed once, in the right place


_CONTEXT: list[WindowContext] = []


def _context(rounds: int = 12) -> WindowContext:
    """QEC-Atom's window context of the memory at `rounds`, parsed once."""
    if not _CONTEXT:
        from problems import lossless_noise, window_context

        _CONTEXT.append(
            window_context(
                CODE,
                rounds=12,
                gadget="standard",
                period=None,
                noise_params=lossless_noise(DEP),
            )
        )
    return _CONTEXT[0].with_rounds(int(rounds))


def _structure() -> UnitStructure:
    """QEC-Atom's unit structure of the memory (any rounds)."""
    return _context().structure


def _sampler(
    rounds: int, c: int, b: int, shots: int = 16, seed: int = 5
) -> StreamDEMSampler:
    from qec_atom.simulation.stream_sampler import StreamDEMSampler

    return StreamDEMSampler(
        _context(rounds), c, b, num_shots=shots, seed=seed, convention="flip"
    )


def _assemble(
    sampler: StreamDEMSampler,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Assemble one pass of a lossless `StreamDEMSampler` into the whole
    stream's `(det, obs)`: a window's rows start at its first unit's, and the
    rows two consecutive windows share must agree.
    """
    structure = sampler.context.structure
    d_pro = int(structure.prologue.num_detectors)
    d_unit = int(structure.body.num_detectors)
    spans = []
    for lay in sampler.layouts:
        prologue = str(lay.kind.value) == "prologue"
        r0 = 0 if prologue else d_pro + int(lay.body_start) * d_unit
        spans.append((r0, r0 + int(lay.num_detectors)))
    det: npt.NDArray[np.bool_] | None = None
    truth, filled = None, 0
    for item, (r0, r1) in zip(sampler, spans, strict=True):
        vals = np.asarray(item.inputs.det_values, dtype=bool)
        assert vals.shape[1] == r1 - r0 and r0 <= filled
        if det is None:
            det = np.zeros((vals.shape[0], max(r for _, r in spans)), dtype=bool)
        shared = max(0, min(r1, filled) - r0)
        assert np.array_equal(det[:, r0 : r0 + shared], vals[:, :shared])
        det[:, r0:r1] = vals
        filled = max(filled, r1)
        if item.target is not None:
            truth = np.asarray(item.target.obs, dtype=bool)
    assert det is not None and truth is not None, "no EPILOGUE target"
    return det, truth


def _protocol(
    dec: PlanDecoder, sampler: StreamDEMSampler
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_] | None, npt.NDArray[np.str_]]:
    """
    Run one pass of `sampler` through QEC-Atom's protocol on `dec`'s windows.

    `apply_imprint` -> `PlanDecoder.predict_window` -> `ObsAccumulator`, each
    `next_imprint` handed on. Returns `(pred_obs, true_obs, tiers)`.
    """
    from qec_atom.simulation.stream_sampler.imprint import ObsAccumulator, apply_imprint

    n_imp = int(sampler.imprint_span * _structure().body.num_detectors)
    acc = ObsAccumulator()
    imprint: npt.NDArray[np.bool_] | None = None
    truth: npt.NDArray[np.bool_] | None = None
    tiers: list[npt.NDArray[np.str_]] = []
    for spec, item in zip(dec.windows, sampler, strict=True):
        inputs = item.inputs if imprint is None else apply_imprint(item.inputs, imprint)
        vals = np.asarray(inputs.det_values, dtype=np.uint8)
        assert vals.shape[1] == spec.det[1] - spec.det[0]  # the sampler's window
        obs, nxt, res = dec.predict_window(spec.i, vals)
        tiers.append(np.asarray(res.accept_tier).astype(str))
        acc.accumulate_window(obs.astype(bool))
        if nxt is not None:
            assert nxt.shape[1] == n_imp
            imprint = nxt.astype(bool)
        if item.target is not None:
            truth = np.asarray(item.target.obs, dtype=bool)
    return acc.reduce_obs(), truth, np.stack(tiers, axis=1)


class _Stub:
    """
    A deterministic decode that depends on its whole input, so any
    difference in what two loops hand a window shows up in the commits.
    """

    def __init__(self, plan: WindowPlan) -> None:
        self.plan = plan

    def __call__(self, kind: int, batch: Any) -> _Out:
        n = self.plan.kind_ctxs[kind].num_mech
        det_w = batch.det_values
        corr = det_w[:, np.arange(n) % det_w.shape[1]].astype(np.uint8)
        return _Out(corr, np.full(det_w.shape[0], "T1"))


@pytest.mark.parametrize(("rounds", "c", "b"), LAYOUTS)
def test_qec_atom_s_protocol_decodes_like_the_plan(rounds: int, c: int, b: int) -> None:
    """
    QEC-Atom's protocol and the plan's loop give the same commits and observables.
    """
    plan = _plan(rounds, c, b)
    stub = _Stub(plan)
    sampler = _sampler(rounds, c, b)
    det, truth = _assemble(sampler)
    res = stub_run(plan, det.astype(np.uint8), None, stub)
    tiers = np.stack([np.asarray(w.accept_tier).astype(str) for w in res.windows], 1)
    pred_s, truth_s, tiers_s = _protocol(
        stub_decoder(plan, stub), _sampler(rounds, c, b)
    )
    assert truth_s is not None
    assert np.array_equal(truth, truth_s)
    assert np.array_equal(res.obs.astype(bool), pred_s)
    assert np.array_equal(tiers, tiers_s)


@pytest.mark.slow
@pytest.mark.gpu
def test_the_protocol_decodes_like_the_plan_and_reproduces_the_detector_values() -> (
    None
):
    """
    The production cascade at r48 c12/b6: QEC-Atom's protocol and the
    plan's loop agree bit for bit, and every accepted stream's committed
    correction reproduces its detector values.
    """
    from legacy_specs import decoder_of, production

    plan = _plan(48, 12, 6)
    dec = cast("PlanDecoder", decoder_of(plan, production({"t2_batch_size": 256})))
    sampler = _sampler(48, 12, 6, shots=32, seed=7)
    det, truth = _assemble(sampler)
    res = decode_plan(dec, det.astype(np.uint8), keep_corrections=True)
    tiers = np.stack([np.asarray(w.accept_tier).astype(str) for w in res.windows], 1)
    pred_s, truth_s, tiers_s = _protocol(dec, _sampler(48, 12, 6, shots=32, seed=7))
    assert truth_s is not None
    assert np.array_equal(truth, truth_s)
    assert np.array_equal(res.obs.astype(bool), pred_s)
    assert np.array_equal(tiers, tiers_s)
    H = plan.ctx.H_csr
    assert res.committed is not None
    reproduced = np.all((H @ res.committed.T % 2).T.astype(bool) == det, axis=1)
    accepted = np.all(tiers != "none", axis=1)
    assert accepted.sum() >= 16  # at 2e-3 nearly every stream converges
    assert reproduced[accepted].all()


def test_one_kind_resident_decodes_like_all_resident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A decoder with `resident="one"` builds a kind's cascade when the stream
    reaches it and drops the previous one (the oracle's commits).
    """
    from legacy_specs import decoder_of, production

    from alg_decoder import decoder
    from alg_decoder.stages import build

    plan = _plan(16, 2, 2)
    e, det, _ = _errors(plan, 4, seed=4)
    oracle = _Oracle(plan, e)
    built: list[int] = []

    def same(c: Any, g: Any) -> bool:
        return all(
            getattr(c, m).shape == getattr(g, m).shape
            and (getattr(c, m) != getattr(g, m)).nnz == 0
            for m in ("H_csr", "L_csr")
        )

    def fake_build(graph: Any, cfg: Any, **_kw: Any) -> list[int]:
        # every kind decodes its DemContext's factor graph, GPU stages or not
        built.append(next(i for i, c in enumerate(plan.kind_ctxs) if same(c, graph)))
        return [built[-1]]

    monkeypatch.setattr(build, "build_stages", fake_build)
    monkeypatch.setattr(decoder, "escalate", lambda st, batch, n: oracle(st[0], batch))
    dec = cast("PlanDecoder", decoder_of(plan, production(), resident="one"))
    assert built == []  # nothing built before the stream reaches it
    res = decode_plan(dec, det, keep_corrections=True)
    kinds = [plan.window_kind(s) for s in plan.schedule()[0]]
    assert built == [k for i, k in enumerate(kinds) if i == 0 or kinds[i - 1] != k]
    assert all(oracle.checks) and np.array_equal(res.committed, e)


def test_a_commit_past_the_next_windows_commit_end_is_refused() -> None:
    """
    `_spans` refuses a commit whose last touched detector lies at or past the
    next window's commit end, even where the layout's `imprint_span` would
    allow it: the imprint reaches only the next window.
    """
    plan = _plan(16, 2, 2)
    lay = plan.layout
    t = 1
    assert lay.windows[t][1] < lay.n_units
    nxt_end = int(lay.unit_detectors[lay.windows[t + 1][1]])
    h, touched, lc = plan._commit_maps(t)
    assert plan._spans(t)[2] is not None  # passes as built
    span = lay.imprint_span
    # the module's other tests share this plan: put back what is changed
    try:
        object.__setattr__(lay, "imprint_span", lay.n_units)  # passes the first check
        plan._commit_cache[t] = (h, np.append(touched, nxt_end), lc)
        with pytest.raises(ValueError, match="next window's commit end"):
            plan._spans(t)
    finally:
        object.__setattr__(lay, "imprint_span", span)
        plan._commit_cache[t] = (h, touched, lc)


def test_a_commit_past_the_imprint_rows_is_refused_when_the_plan_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A commit reaching past the next window's imprint rows is refused at build.

    Window 1's commit is made to reach just past them, short of the next
    window's commit end (the other refusal).
    """
    from problems import lossless_plan

    built, t = _plan(16, 2, 2), 1
    lay = built.layout
    past = int(lay.unit_detectors[lay.windows[t][1] + lay.imprint_span])
    assert past < int(lay.unit_detectors[lay.windows[t + 1][1]])
    commit_maps = WindowPlan._commit_maps

    def reaching(
        plan: WindowPlan, w: int
    ) -> tuple[sp.csr_matrix, npt.NDArray[np.int64], sp.csr_matrix]:
        h, touched, lc = commit_maps(plan, w)
        return (h, np.append(touched, past), lc) if w == t else (h, touched, lc)

    monkeypatch.setattr(WindowPlan, "_commit_maps", reaching)
    with pytest.raises(ValueError, match="no imprint carries it"):
        lossless_plan(CODE, dep=DEP, rounds=16, commit_units=2, buffer_units=2)
