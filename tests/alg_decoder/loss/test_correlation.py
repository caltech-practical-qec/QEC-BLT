"""
Correlation on locations (`loss.correlation`) on the r04 and full Steane r3
memory DEMs: every pair reaches the factor graph, memberless one-round wires
keep a location variable, members on several locations weigh their sum, and
the CPU shot view and stack carry the pairs.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from decode_contexts import r04_dem, steane_full_dem
from graph_sweeps import GraphSweeps

#: float32 message passing
TOL = 1e-4
#: a state the kernel stores as impossible (`patch.h`'s -1e30)
IMPOSSIBLE = -1e20


def _graph(dem: Any) -> Any:
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    return factor_graph(dem, LossModel(correlation_patches=True))


@pytest.fixture(scope="module")
def r04() -> Any:
    """r04's factor graph under correlation patches."""
    return _graph(r04_dem())


def _extrinsics(g: Any, seed: int) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    chk = np.zeros(g.num_mech, dtype=np.float32)
    chk[g.num_mech_pauli :] = rng.normal(0.0, 2.0, g.num_mech - g.num_mech_pauli)
    return chk


def _lse(x: npt.NDArray[np.float64]) -> float:
    return float(np.logaddexp.reduce(x)) if x.size else -np.inf


def _marginals(
    log_share: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], tg: int
) -> npt.NDArray[np.float64]:
    """Before / at / after atom `tg`, relative to the largest."""
    c = log_share + weight
    v = np.array([_lse(c[:tg]), c[tg], _lse(c[tg + 1 :])])
    return v - v.max()


def _memberless(g: Any) -> npt.NDArray[np.int64]:
    """The one-round wires with no member a pair ends on."""
    r = g.round_ptr[:-1]
    one = np.diff(g.round_ptr) == 1
    empty = np.zeros(g.num_wires, bool)
    empty[one] = g.member_ptr[r[one] + 1] == g.member_ptr[r[one]]
    return np.intersect1d(np.unique(g.corr.wire), np.flatnonzero(empty))


def _ends(g: Any, w: int) -> list[tuple[int, int, int]]:
    """Wire w's atom ends: (pair, side, atom)."""
    c = g.corr
    return [(int(k), s, int(c.atom[k, s])) for k, s in zip(*np.nonzero(c.wire == w))]


@pytest.mark.parametrize("which", ["steane", "r04"])
def test_every_pair_is_on_the_graph(which: str) -> None:
    """
    No pair is left out, including those ending on a memberless one-round wire.
    Every chain end has a round of its own, every atom end an atom of its wire;
    an uncut cell keeps the DEM's F~.
    """
    dem = steane_full_dem() if which == "steane" else r04_dem()
    g = _graph(dem)
    c = g.corr
    assert c.num_pairs == len(dem.corr_loc) == {"steane": 72, "r04": 3744}[which]
    chain = c.round >= 0
    assert ((c.atom >= 0) == ~chain).all()
    cells = set(zip(c.wire[chain].tolist(), c.round[chain].tolist(), strict=True))
    assert len(cells) == int(chain.sum()), "two ends on one round"
    n_atom = np.diff(c.atom_ptr)
    assert (c.atom[~chain] < n_atom[c.wire[~chain]]).all()
    # the pairs with an end on a memberless wire
    touching = np.isin(c.wire, _memberless(g)).any(axis=1)
    assert int(touching.sum()) == {"steane": 12, "r04": 432}[which]
    same = np.isclose(c.logF, np.asarray(dem.corr_logF_cell, np.float32)).all(
        axis=(1, 2)
    )
    assert int((~same).sum()) == {"steane": 0, "r04": 288}[which]  # 144 cells, 2 gates


def test_a_location_variable_sends_its_locations_marginals(r04: Any) -> None:
    """
    Every pair active, four flooding sweeps: after each, a memberless wire's
    message to each of its six pairs is its shares, weighted by its other
    pairs' messages, summed by position relative to that pair's gate.
    """
    w = int(_memberless(r04)[0])
    ends = _ends(r04, w)
    assert len(ends) == 6
    c = r04.corr
    s0, s1 = int(c.atom_ptr[w]), int(c.atom_ptr[w + 1])
    log_share = np.log(c.atom_share[s0:s1].astype(np.float64))
    sw, chk = GraphSweeps(r04), _extrinsics(r04, seed=4)
    lam = np.zeros(r04.num_mech, np.float32)
    moved = 0.0
    assert sw.patch is not None
    for _ in range(4):
        lam = sw.patched(chk, lam)
        msg = sw.patch[1]["msg"].reshape(-1, 3).astype(np.float64)
        ext = sw.patch[1]["ext"].reshape(-1, 3)
        for k, side, tg in ends:
            weight = np.zeros(s1 - s0)
            for k2, side2, tg2 in ends:
                if (k2, side2) != (k, side):
                    m = msg[2 * k2 + side2]
                    weight[:tg2] += m[0]
                    weight[tg2] += m[1]
                    weight[tg2 + 1 :] += m[2]
            want = _marginals(log_share, weight, tg)
            got = ext[2 * k + side]
            possible = want > IMPOSSIBLE
            assert ((got > IMPOSSIBLE) == possible).all()
            np.testing.assert_allclose(got[possible], want[possible], atol=TOL)
            moved = max(moved, float(np.abs(msg[2 * k + side]).max()))
    assert moved > 0.1, "no pair sent the wire a message: the check is vacuous"


def test_one_pair_on_a_location_variable_is_it_summed_out(r04: Any) -> None:
    """
    One active pair on a memberless wire: over four flooding sweeps every
    message equals the one with the wire summed out into the pair's table.
    """
    c = r04.corr
    w = int(_memberless(r04)[0])
    k, side, tg = _ends(r04, w)[0]
    s0, s1 = int(c.atom_ptr[w]), int(c.atom_ptr[w + 1])
    mu = _marginals(
        np.log(c.atom_share[s0:s1].astype(np.float64)), np.zeros(s1 - s0), tg
    )
    F = c.logF[k].astype(np.float64)
    summed = F.copy()
    if side == 1:
        summed[:, 1] = np.logaddexp.reduce(F + mu[None, :], axis=1)
    else:
        summed[1, :] = np.logaddexp.reduce(F + mu[:, None], axis=0)
    ptr = c.atom_ptr.copy()
    ptr[w + 1 :] -= s1 - s0 - 1
    atom = c.atom.copy()
    atom[c.wire == w] = 0
    logF = c.logF.copy()
    logF[k] = summed.astype(np.float32)

    def one(a: npt.NDArray[Any], v: Any) -> npt.NDArray[Any]:
        return np.concatenate([a[:s0], [v], a[s1:]]).astype(a.dtype)

    leaf = dataclasses.replace(
        c,
        logF=logF,
        atom=atom,
        atom_ptr=ptr,
        atom_share=one(c.atom_share, 1.0),
        atom_member=one(c.atom_member, -1),
        atom_q=one(c.atom_q, 0.0),
    )
    act = np.zeros(c.num_pairs, bool)
    act[k] = True
    chk = _extrinsics(r04, seed=5)
    sweeps = [GraphSweeps(dataclasses.replace(r04, corr=x), act) for x in (c, leaf)]
    lam = [np.zeros(r04.num_mech, np.float32) for _ in sweeps]
    plain = sweeps[0].patched(chk, with_patches=False)
    moved = 0.0
    for _ in range(4):
        lam = [s.patched(chk, x) for s, x in zip(sweeps, lam)]
        np.testing.assert_allclose(lam[0], lam[1], atol=TOL, rtol=0)
        moved = max(moved, float(np.abs(lam[0] - plain).max()))
    assert moved > 1e-3, "the pair never moved a message: the check is vacuous"


def _shared_member_wires(g: Any) -> list[int]:
    """The one-round wires with a member on several of their atoms."""
    c, out = g.corr, []
    for w in range(g.num_wires):
        m = c.atom_member[c.atom_ptr[w] : c.atom_ptr[w + 1]]
        m = m[m >= 0]
        if np.unique(m).size < m.size:
            out.append(w)
    return out


def test_neutral_patches_leave_the_plain_sweep(r04: Any) -> None:
    """
    On the first sweep every pair's message is neutral, so the patched sweep
    equals the plain one on every mechanism, members on several locations
    included.
    """
    shared = _shared_member_wires(r04)
    assert len(shared) == 144
    sw, chk = GraphSweeps(r04), _extrinsics(r04, seed=6)
    patched = sw.patched(chk)
    assert sw.patch is not None and not sw.patch[1]["msg"].any()
    plain = sw.plain(chk)
    np.testing.assert_allclose(patched, plain, atol=TOL, rtol=0)
    cols = _member_cols(r04, shared)
    assert np.abs(plain[cols]).max() > 0.1, "the wires sent nothing"


def _member_cols(g: Any, wires: list[int]) -> npt.NDArray[np.int64]:
    r = g.round_ptr[np.asarray(wires)]
    edges = [
        np.arange(
            g.member_mech_ptr[g.member_ptr[x]], g.member_mech_ptr[g.member_ptr[x + 1]]
        )
        for x in r
    ]
    return np.asarray(g.member_mechs[np.concatenate(edges)], np.int64)


def test_a_member_weighs_the_sum_over_its_locations(r04: Any) -> None:
    """
    Every pair active, four flooding sweeps: a one-round wire with a member on
    several locations sends the plain exclusion's message on priors reweighted
    by its pairs' messages (a member weighs q times the sum over its locations).
    """
    shared = _shared_member_wires(r04)
    c = r04.corr
    ends = {w: _ends(r04, w) for w in shared}
    sw, chk = GraphSweeps(r04), _extrinsics(r04, seed=7)
    lam = np.zeros(r04.num_mech, np.float32)
    plain = sw.plain(chk, lam)
    cols = _member_cols(r04, shared)
    moved = 0.0
    assert sw.patch is not None
    for _ in range(4):
        lam = sw.patched(chk, lam)
        msg = sw.patch[1]["msg"].reshape(-1, 3).astype(np.float64)
        member_p = r04.member_p.astype(np.float64).copy()
        p_empty = r04.round_p_empty.astype(np.float64).copy()
        for w, w_ends in ends.items():
            s0, s1 = int(c.atom_ptr[w]), int(c.atom_ptr[w + 1])
            weight = np.log(c.atom_share[s0:s1].astype(np.float64))
            for k, side, tg in w_ends:
                m = msg[2 * k + side]
                weight[:tg] += m[0]
                weight[tg] += m[1]
                weight[tg + 1 :] += m[2]
            member = c.atom_member[s0:s1]
            q = c.atom_q[s0:s1].astype(np.float64)
            r = int(r04.round_ptr[w])
            m0, n = (
                int(r04.member_ptr[r]),
                int(r04.member_ptr[r + 1] - r04.member_ptr[r]),
            )
            assert set(member[member >= 0].tolist()) == set(range(n))
            log_p = np.array(
                [_lse(weight[member == j] + np.log(q[member == j])) for j in range(n)]
            )
            log_empty = _lse(np.where(member >= 0, weight + np.log1p(-q), weight))
            top = max(float(log_p.max()), log_empty)
            member_p[m0 : m0 + n] = np.exp(log_p - top)
            p_empty[r] = np.exp(log_empty - top)
        reweighted = dataclasses.replace(
            r04,
            member_p=member_p.astype(np.float32),
            round_p_empty=p_empty.astype(np.float32),
            corr=None,
        )
        want = GraphSweeps(reweighted).plain(chk, lam)
        np.testing.assert_allclose(lam[cols], want[cols], atol=TOL, rtol=0)
        moved = max(moved, float(np.abs(lam[cols] - plain[cols]).max()))
    assert moved > 0.1, "no pair moved such a wire: the check is vacuous"


def _lost(g: Any, wires: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """One shot's loss flags: the measurements of `wires`."""
    meas_lost = np.zeros((1, g.num_measurements), dtype=bool)
    meas_lost[0, g.wire_meas[np.asarray(wires).ravel()]] = True
    return meas_lost


def test_a_shot_view_keeps_a_memberless_wire_by_its_flag(r04: Any) -> None:
    """
    The CPU shot view keeps a memberless one-round wire, with its pairs, exactly
    when its own loss flag is up.
    """
    from alg_decoder.cpu.views import ladder_view, pack_ladder
    from alg_decoder.loss.masking import loss_masks

    w = int(_memberless(r04)[0])
    ends = _ends(r04, w)
    partners = [int(r04.corr.wire[k, 1 - side]) for k, side, _ in ends]
    lc, H = pack_ladder(r04), r04.H_csr.tocsc()
    for lose in (True, False):
        wires = partners + ([w] if lose else [])
        llr = loss_masks(r04, _lost(r04, wires), blend_alpha=1.0)[0][0]
        view = ladder_view(H, lc, llr)
        assert (w in view["wire_live"].tolist()) == lose
        n_pair = 0 if view["patch"] is None else view["patch"][0].n_patch
        assert n_pair == (len(ends) if lose else 0)


def test_the_cpu_stack_decodes_with_location_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A `Decoder` on r04 with correlation patches decodes a shot that lost six
    memberless wires and their partners, with their pairs in its view.
    """
    from legacy_specs import config_of, cpu

    from alg_decoder.cpu import views
    from alg_decoder.decoder import Decoder

    seen: list[int] = []
    real = views.ladder_view

    def spy(*a: Any, **k: Any) -> dict[str, Any]:
        v = real(*a, **k)
        seen.append(0 if v["patch"] is None else v["patch"][0].n_patch)
        return v

    monkeypatch.setattr(views, "ladder_view", spy)
    dem = r04_dem()
    cfg = config_of(
        cpu({"loss_mode": "ladder"}, threads=1),
        blend_alpha=1.0,
        loss_model={"correlation_patches": True},
    )
    dec = Decoder(cfg, dem)
    g = dec.graph
    assert g is not None and g.corr is not None
    on = np.isin(g.corr.wire, _memberless(g)[:6]).any(axis=1)
    meas_lost = _lost(g, g.corr.wire[on])
    err = np.zeros((1, dem.num_mech), dtype=np.uint8)
    err[:, 0] = 1
    det = ((dem.H_csr @ err.T) % 2).T.astype(np.uint8)
    out = dec.decode(det, meas_lost, project=False)
    assert not out.result.failed.any()
    np.testing.assert_array_equal((dem.H_csr @ out.result.corrections.T % 2).T, det)
    assert seen and min(seen) >= 36, f"the views did not carry the pairs: {seen}"
