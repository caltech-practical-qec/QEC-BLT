"""
One plain ladder sweep (`ladder_sweep_all` on `loss.graph.factor_graph`'s
graph) against a float64 Python version of the same equations.

The DEMs are hand-built memory-structured `DemContext`s: chains of two to four
rounds, rounds of zero to three members, and one-round wires with and without
members. A single sweep does not amplify rounding, so the tolerance holds on any
machine.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

#: float32 logs under -ffast-math against float64
TOL = 1e-5
#: the sweep's message clip (`ladder_rules.h` LLR_MAX)
LLR_MAX = 20.0
#: Pauli mechanisms before the loss block, so the columns are global
N_P = 3

#: A round: (P(round | wire lost), its members' P(member | round), a common).
Round = tuple[float, Sequence[float], bool]


def _dem(wires: Sequence[Sequence[Round]], **override: Any) -> Any:
    """
    A memory-structured `DemContext` of the given wires: each wire heralded by
    its own measurement, each member and common its own loss mechanism, one
    all-round mechanism per wire, one location per member.
    """
    from alg_decoder.dem_tools.context import DemContext

    round_ptr, member_ptr, round_P, p_empty = [0], [0], [], []
    member_p, member_mechs, common_round, common_mech = [], [], [], []
    mech_meas, all_mech, all_meas = [], [], []
    loc_meas, loc_slot, round_lo, round_hi = [], [], [], []
    for w, rounds in enumerate(wires):
        for P, members, common in rounds:
            r = len(round_P)
            round_lo.append(len(loc_meas))
            loc_meas += [w] * len(members)
            loc_slot += list(range(len(members)))
            round_hi.append(len(loc_meas))
            round_P.append(P)
            p_empty.append(1.0 - sum(members))
            if common:
                common_round.append(r)
                common_mech.append(len(mech_meas))
                mech_meas.append(w)
            for p in members:
                member_p.append(p)
                member_mechs.append(len(mech_meas))
                mech_meas.append(w)
            member_ptr.append(len(member_p))
        round_ptr.append(len(round_P))
        all_mech.append(len(mech_meas))
        all_meas.append(w)
        mech_meas.append(w)
    n_loss, n_round, n_member = len(mech_meas), len(round_P), len(member_p)
    n_loc = len(loc_meas)  # one per member, in member order
    n_mech = N_P + n_loss
    i32, f64 = np.int32, np.float64
    empty_i, empty_f = np.zeros(0, i32), np.zeros(0, f64)
    fields: dict[str, Any] = dict(
        num_mech_pauli=N_P,
        num_mech=n_mech,
        num_measurements=len(wires),
        num_detectors=1,
        num_observables=1,
        H_csr=sp.csr_matrix(np.ones((1, n_mech), np.uint8)),
        L_csr=sp.csr_matrix(np.zeros((1, n_mech), np.uint8)),
        pauli_p=np.full(N_P, 1e-3),
        pauli_llr=np.full(N_P, np.log(999.0), np.float32),
        cond_llr=np.linspace(1.0, 5.0, n_loss).astype(np.float32),
        mech_meas=np.asarray(mech_meas, np.int64),
        mech_kind=np.zeros(n_loss, np.int8),
        num_unheralded_loss=0,
        loc_meas=np.asarray(loc_meas, np.int64),
        loc_mech_start=np.zeros(n_loc, i32),
        loc_mech_end=np.zeros(n_loc, i32),
        mech_of_edge=empty_i,
        edge_probs=empty_f,
        loc_slot=np.asarray(loc_slot, i32),
        loc_prior=np.zeros(n_loc, np.float32),
        loc_hazard=np.zeros(n_loc),
        loc_share=np.zeros(n_loc),
        wire_meas=np.arange(len(wires), dtype=np.int64),
        round_ptr=np.asarray(round_ptr, i32),
        round_lo=np.asarray(round_lo, i32),
        round_hi=np.asarray(round_hi, i32),
        wire_pre_prior=np.zeros(len(wires)),
        round_prior=np.asarray(round_P, f64),
        round_P=np.asarray(round_P, f64),
        cell_ptr=np.asarray([0, *np.cumsum(np.diff(member_ptr))], i32),
        cell_prior=np.zeros(n_loc),
        round_p_empty=np.asarray(p_empty, f64),
        common_round=np.asarray(common_round, i32),
        common_mech=np.asarray(common_mech, i32),
        common_p=np.full(len(common_mech), 0.5),
        member_ptr=np.asarray(member_ptr, i32),
        member_loc_ptr=np.arange(n_member + 1, dtype=i32),
        member_locs=np.arange(n_loc, dtype=i32),
        member_mech_ptr=np.arange(n_member + 1, dtype=i32),
        member_mechs=np.asarray(member_mechs, i32),
        member_p=np.asarray(member_p, f64),
        member_mech_p=np.ones(n_member),
        all_mech=np.asarray(all_mech, i32),
        all_meas=np.asarray(all_meas, np.int64),
        all_p=np.full(len(all_mech), 0.5),
        corr_loc=np.zeros((0, 2), i32),
        corr_wire=np.zeros((0, 2), i32),
        corr_p3=empty_f,
        corr_logF=np.zeros((0, 3, 3)),
        corr_frac=np.zeros((0, 2)),
        corr_logF_cell=np.zeros((0, 3, 3)),
    )
    fields.update(override)
    return DemContext(**fields)


#: A chain of four rounds (members 2, 0, 3, 1), one of three (1, 1, 2), one of
#: two with no common, a one-round wire of three members and one of none.
WIRES: list[list[Round]] = [
    [(0.4, [0.3, 0.2], False), (0.1, [], True), (0.3, [0.5, 0.1, 0.2], True),
     (0.2, [0.6], True)],
    [(0.5, [0.7], False), (0.3, [0.4], True), (0.2, [0.25, 0.5], True)],
    [(0.6, [0.5], False), (0.4, [0.3, 0.3], False)],
    [(1.0, [0.2, 0.5, 0.3 - 1e-3], False)],
    [(1.0, [], False)],
]  # fmt: skip


def _lae(*xs: float) -> float:
    return float(np.logaddexp.reduce(np.asarray(xs, dtype=np.float64)))


def _excl(
    have_x: bool, lam_x: float, log_p: list[float], lam_e: list[float], log_pe: float
) -> tuple[list[float], float]:
    """The exclusion factor's messages to its members and to its r node."""
    terms = [lp - le for lp, le in zip(log_p, lam_e)]
    base = _lae(lam_x, log_pe) if have_x else log_pe
    out = [
        _lae(base, *[t for k, t in enumerate(terms) if k != m]) - log_p[m]
        for m in range(len(terms))
    ]
    return out, -_lae(log_pe, *terms)


def _reference(
    g: Any, lam_chk: npt.NDArray[np.float64], clip: bool = True
) -> dict[int, float]:
    """
    One sweep in float64: column -> the ladder's message to it (clipped at
    `LLR_MAX` unless `clip` is False), for every common and member column of
    the factor graph `g`.
    """

    def cond_to_var(le: float, p: float) -> float:
        return le - _lae(np.log(p), np.log1p(-p) + le)

    def cond_to_mech(lx: float, p: float) -> float:
        return _lae(np.log1p(-p), lx) - np.log(p)

    out: dict[int, float] = {}
    for w in range(g.num_wires):
        r0, r1 = int(g.round_ptr[w]), int(g.round_ptr[w + 1])
        R = r1 - r0
        mems = [
            list(range(g.member_ptr[r], g.member_ptr[r + 1])) for r in range(r0, r1)
        ]
        cols = [[int(g.member_mechs[m]) for m in ms] for ms in mems]
        log_p = [[float(np.log(g.member_p[m])) for m in ms] for ms in mems]
        log_pe = [float(np.log(g.round_p_empty[r])) for r in range(r0, r1)]
        lam_e = [[float(lam_chk[c]) for c in cs] for cs in cols]
        if R == 1:
            if cols[0]:
                msg, _ = _excl(False, 0.0, log_p[0], lam_e[0], log_pe[0])
                out.update(zip(cols[0], msg))
            continue
        logP = [float(np.log(g.round_P[r])) for r in range(r0, r1)]
        common = [
            (int(g.common_mech[k]), float(g.common_p[k]))
            for r in range(r0, r1)
            for k in range(g.common_ptr[r], g.common_ptr[r + 1])
        ]
        has_common = [g.common_ptr[r + 1] > g.common_ptr[r] for r in range(r0, r1)]
        it = iter(common)
        com = [next(it) if h else None for h in has_common]
        evC = [cond_to_var(float(lam_chk[c[0]]), c[1]) if c else 0.0 for c in com]
        evX = [_excl(True, 0.0, log_p[i], lam_e[i], log_pe[i])[1] if cols[i] else 0.0
               for i in range(R)]  # fmt: skip
        evT = [0.0] + [evC[i] for i in range(1, R)]
        evT[1] += -logP[0] + evX[0]
        evR = [0.0] + evX[1:]
        fwd, bwd = [0.0] * R, [0.0] * R
        for i in range(1, R - 1):
            a = evT[i] + fwd[i]
            fwd[i + 1] = (a + evR[i]) - _lae(logP[i] + a, evR[i])
        bwd[R - 1] = logP[R - 1] - evR[R - 1]
        for i in range(R - 2, 0, -1):
            b = evT[i + 1] + bwd[i + 1]
            bwd[i] = _lae(b + evR[i], logP[i]) - evR[i]
        for i in range(1, R):
            if com[i]:
                lam_x = fwd[i] + bwd[i] + (evT[i] - evC[i])
                out[com[i][0]] = cond_to_mech(lam_x, com[i][1])
        for i in range(R):
            if not cols[i]:
                continue
            if i == 0:
                lam_x = fwd[1] + bwd[1] + (evT[1] - evX[0])
            elif i < R - 1:
                a, b = evT[i] + fwd[i], evT[i + 1] + bwd[i + 1]
                lam_x = _lae(a + b, 0.0) - logP[i] - a
            else:
                lam_x = -logP[R - 1] - (evT[R - 1] + fwd[R - 1])
            msg, _ = _excl(True, lam_x, log_p[i], lam_e[i], log_pe[i])
            out.update(zip(cols[i], msg))
    if not clip:
        return {c: float(v) for c, v in out.items()}
    return {c: float(np.clip(v, -LLR_MAX, LLR_MAX)) for c, v in out.items()}


def _sweep(g: Any, lam_chk: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """One kernel sweep of the whole graph `g`, every column live."""
    from alg_decoder.cpu.kernels.checkserial_bp import ladder_sweep
    from alg_decoder.cpu.kernels.ladder_graph import (
        GRAPH_ARRAYS,
        ladder_graph,
        sweep_scratch,
    )

    graph = ladder_graph(
        {name: getattr(g, name) for name in GRAPH_ARRAYS},
        g.max_rounds,
        g.max_members,
        g.max_dummy,
    )
    lam_lad = np.full(g.num_mech, 123.0, np.float32)  # a column not written keeps it
    return ladder_sweep(
        graph, lam_chk, lam_lad, sweep_scratch(g.max_rounds, g.max_members, g.max_dummy)
    )


@pytest.mark.parametrize("seed", range(6))
def test_one_sweep_is_the_equations_in_float64(seed: int) -> None:
    from alg_decoder.loss.graph import factor_graph

    g = factor_graph(_dem(WIRES))
    rng = np.random.default_rng(seed)
    lam_chk = np.zeros(g.num_mech, np.float32)
    lam_chk[N_P:] = rng.uniform(-8.0, 8.0, g.num_mech - N_P)
    got = _sweep(g, lam_chk)
    want = _reference(g, lam_chk.astype(np.float64))
    # every common and member column, and nothing else
    written = sorted(set(g.common_mech.tolist()) | set(g.member_mechs.tolist()))
    assert sorted(want) == written
    np.testing.assert_allclose(
        got[written], [want[c] for c in written], rtol=TOL, atol=TOL
    )
    untouched = np.setdiff1d(np.arange(g.num_mech), written)
    assert (got[untouched] == 123.0).all()


def test_messages_past_the_clip_are_clipped() -> None:
    """
    Check-side evidence large enough that some exact messages pass
    +-`LLR_MAX`: the kernel writes those at the clip and the rest as the
    equations give them.
    """
    from alg_decoder.loss.graph import factor_graph

    g = factor_graph(_dem(WIRES))
    rng = np.random.default_rng(0)
    lam_chk = np.zeros(g.num_mech, np.float32)
    lam_chk[N_P:] = rng.uniform(-40.0, 40.0, g.num_mech - N_P)
    got = _sweep(g, lam_chk)
    raw = _reference(g, lam_chk.astype(np.float64), clip=False)
    want = _reference(g, lam_chk.astype(np.float64))
    cols = sorted(want)
    past = [c for c in cols if abs(raw[c]) > LLR_MAX]
    assert len(past) >= 3 and len(past) < len(cols)
    assert (np.abs(got[cols]) <= LLR_MAX).all()
    np.testing.assert_allclose(got[cols], [want[c] for c in cols], rtol=TOL, atol=TOL)


def test_the_graph_is_the_dems_own_csr() -> None:
    """Global columns, commons grouped by round, the DEM's probabilities."""
    from alg_decoder.loss.graph import factor_graph

    dem = _dem(WIRES)
    g = factor_graph(dem)
    assert np.array_equal(g.round_ptr, dem.round_ptr)
    assert np.array_equal(g.member_mechs, dem.member_mechs + N_P)
    assert np.array_equal(g.common_mech, dem.common_mech + N_P)
    np.testing.assert_array_equal(g.member_p, dem.member_p.astype(np.float32))
    assert np.array_equal(np.diff(g.common_ptr), [0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    assert (g.max_rounds, g.max_members, g.max_dummy, g.max_commons) == (4, 3, 1, 1)
    assert g.chain_wires.tolist() == [0, 1, 2] and g.group_wires.tolist() == [3]
    assert (g.all_llr == 0.0).all()
    assert (g.channel_llr_base[N_P:] == 20.0).all()


def test_what_the_graph_does_not_hold_is_refused() -> None:
    """A common on a wire's first round, which opens on no t node."""
    from alg_decoder.loss.graph import factor_graph

    dem = _dem(WIRES)
    first = _dem(
        WIRES, common_round=np.where(dem.common_round == 1, 0, dem.common_round)
    )
    with pytest.raises(ValueError, match="first round"):
        factor_graph(first)
