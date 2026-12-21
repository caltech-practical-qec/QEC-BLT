"""
`gpu/split.py`: the one-type graphs and the tier that adds the two sides up
(`gpu_bp_split`), on the committed r04 DEM. The unmarked tests run on the
host, with stub sides that return chosen corrections; the gpu-marked ones
need a card, and two of them build a real `gpu_bp_split` stage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from alg_decoder.gpu.split import (
    SplitTypes,
    merged_llr,
    one_type_graph,
    pair_graph,
    set_entries,
)
from alg_decoder.loss.graph import FactorGraph


@pytest.fixture(scope="module")
def sides(dem_graph: FactorGraph) -> list[Any]:
    assert dem_graph.det_check_type is not None, (
        "the r04 DEM's circuit gives check types"
    )
    t = np.asarray(dem_graph.det_check_type)
    return [one_type_graph(dem_graph, t == k) for k in (1, 0)]


def test_check_types_are_read_from_the_circuit(dem_graph: FactorGraph) -> None:
    t = np.asarray(dem_graph.det_check_type)
    assert t.shape == (dem_graph.H_csr.shape[0],)
    assert set(np.unique(t)) == {0, 1}


def test_one_type_graph_keeps_rows_and_merges_alike_pauli_columns(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    g = dem_graph
    n_P = int(g.num_mech_pauli)
    H = sp.csr_matrix(g.H_csr)
    for side in sides:
        g2 = side.graph
        k = int(g2.num_mech_pauli)
        H2 = sp.csr_matrix(g2.H_csr)
        assert H2.shape[0] == H.shape[0]
        # no edge on the other type's rows
        assert H2[~side.keep].nnz == 0
        # every live Pauli column's kept rows are its class's merged column
        hk = sp.csc_matrix(H.multiply(side.keep[:, None].astype(H.dtype)))
        hk.eliminate_zeros()
        live = np.flatnonzero(np.diff(hk.indptr)[:n_P] > 0)
        cls = np.asarray(side.member.argmax(axis=1)).ravel()
        H2c = sp.csc_matrix(H2)
        for j in live[:: max(1, live.size // 200)]:
            assert (hk[:, j] != H2c[:, cls[j]]).nnz == 0
        # the classes are the distinct kept-row patterns
        pats = {hk.indices[hk.indptr[j] : hk.indptr[j + 1]].tobytes() for j in live}
        assert k == len(pats)
        # loss columns and copies unchanged, ladder indices shifted
        assert (H2c[:, k:] != hk[:, n_P:]).nnz == 0
        delta = k - n_P
        np.testing.assert_array_equal(g2.member_mechs, g.member_mechs + delta)
        np.testing.assert_array_equal(g2.common_mech, g.common_mech + delta)
        np.testing.assert_array_equal(g2.copy_of, g.copy_of + delta)
        assert g2.num_mech - k == g.num_mech - n_P
        # a class's member is in it, and touches no other-type row where it can
        assert (cls[side.reps] == np.arange(k)).all()


def test_merged_llr_is_the_odd_parity_of_the_class() -> None:
    p = np.array([0.01, 0.02, 0.003])
    llr = np.log((1 - p) / p)[None, :]
    member = sp.csr_matrix(np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float64))
    got = merged_llr(llr, member)[0]
    odd = 0.5 * (1 - (1 - 2 * p[0]) * (1 - 2 * p[1]))
    np.testing.assert_allclose(got, [np.log((1 - odd) / odd), llr[0, 2]], rtol=1e-5)


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (5, 8), (4, 29), (64, 1001), (0, 5)])
def test_set_entries_is_nonzero_in_its_order(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(shape[0] * 1000 + shape[1])
    for density in (0.0, 0.01, 0.5, 1.0):
        c = ((rng.random(shape) < density) * rng.integers(1, 255, shape)).astype(
            np.uint8
        )
        rows, cols = set_entries(c)
        want_r, want_c = np.nonzero(c)
        assert rows.tolist() == want_r.tolist() and cols.tolist() == want_c.tolist()
    view = np.ones((6, 20), dtype=np.uint8)[::2, 3:17]  # not contiguous
    assert set_entries(view)[1].tolist() == np.nonzero(view)[1].tolist()


class _Stub:
    """A tier returning set convergence and corrections on its own graph."""

    def __init__(self, conv: np.ndarray, corr: np.ndarray, iters: int) -> None:
        self.conv, self.corr, self.iters = conv, corr, iters
        self.seen: list[np.ndarray] = []

    def run(self, det: Any, llr: Any, **kw: Any) -> dict[str, Any]:
        self.seen.append(np.asarray(det))
        n = len(det)
        return {
            "converged": self.conv[:n],
            "correction": self.corr[:n],
            "accept_iters": np.full(n, self.iters, dtype=np.int32),
        }


def _tier(dem_graph: FactorGraph, sides: list[Any], stubs: list[_Stub]) -> SplitTypes:
    return SplitTypes(list(zip(stubs, sides)), dem_graph.H_csr)


def test_split_accepts_a_consistent_sum_and_refuses_an_inconsistent_one(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    g = dem_graph
    H = sp.csc_matrix(g.H_csr)
    n_P = int(g.num_mech_pauli)
    w_all = np.diff(H.indptr)[:n_P]
    # a Pauli column on type-1 rows only, and the merged column it falls in
    s1 = sides[0]
    hk1 = sp.csc_matrix(H.multiply(s1.keep[:, None].astype(H.dtype)))
    hk1.eliminate_zeros()
    w_kept = np.diff(hk1.indptr)[:n_P]
    j = int(np.flatnonzero((w_all > 0) & (w_all == w_kept))[0])
    cls = int(np.asarray(s1.member[j].toarray()).argmax())
    det = np.zeros((2, H.shape[0]), dtype=np.uint8)
    det[0] = np.asarray(H[:, j].toarray()).ravel() % 2
    det[1] = det[0]
    n1, n0 = int(s1.graph.num_mech), int(sides[1].graph.num_mech)
    c1 = np.zeros((2, n1), dtype=np.uint8)
    c1[0, cls] = 1  # shot 0: side 1 corrects it; shot 1: nobody does
    c0 = np.zeros((2, n0), dtype=np.uint8)
    yes = np.ones(2, dtype=bool)
    stubs = [_Stub(yes, c1, 7), _Stub(yes, c0, 3)]
    llr = np.tile(g.channel_llr_base, (2, 1)).astype(np.float32)
    out = _tier(g, sides, stubs).run(det, llr)
    assert out["converged"].tolist() == [True, False]
    assert out["accept_iters"].tolist() == [7, -1]
    rep = int(s1.reps[cls])
    assert out["correction"][0, rep] == 1 and out["correction"][0].sum() == 1
    # each side saw only its own rows' detector values
    for stub, side in zip(stubs, sides):
        assert not stub.seen[0][:, ~side.keep].any()


def test_a_split_stage_refuses_a_graph_without_both_check_types(
    dem_graph: FactorGraph,
) -> None:
    """Named refusals at the build, before a tier is built: no card needed."""
    from dataclasses import replace

    from alg_decoder import config
    from alg_decoder.stages.gpu import _build_split

    cfg = config.cut(config.named("loss_budget_stack_2026_11"), ["S6_c62"])
    one = cfg.decoder.stages[0]
    ex = cfg.execution.stages[one.name]
    n = dem_graph.H_csr.shape[0]
    with pytest.raises(ValueError, match="needs each detector's check type"):
        _build_split(replace(dem_graph, det_check_type=None), one, ex, 1.0, None)
    for t in (0, 1):
        only = replace(dem_graph, det_check_type=np.full(n, t, dtype=np.int8))
        with pytest.raises(ValueError, match=f"no detector of check type {1 - t}"):
            _build_split(only, one, ex, 1.0, None)
    with pytest.raises(ValueError, match="one of the 0 kept rows"):
        one_type_graph(dem_graph, np.zeros(n, dtype=bool))


def test_a_side_merges_a_caller_s_own_pauli_priors_and_refuses_a_frozen_one(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    """
    The decoder's batches carry the static Pauli LLRs, merged at build. A
    caller's own are merged per shot; a frozen one is refused, since a merged
    column's member is fixed at build and could be the frozen mechanism.
    """
    from alg_decoder.loss.masking import BIG_LLR

    side = sides[0]
    n_P = int(dem_graph.num_mech_pauli)
    static = np.tile(dem_graph.channel_llr_base, (2, 1)).astype(np.float32)
    j = int(np.flatnonzero(np.asarray(side.member.sum(axis=1)).ravel())[0])
    cls = int(np.asarray(side.member[j].toarray()).argmax())
    own = static.copy()
    own[1, j] += 1.0
    got = side.llr(own)
    want = side.llr(static)
    assert got[0].tobytes() == want[0].tobytes()
    assert got[1, cls] > want[1, cls]
    assert np.array_equal(np.delete(got[1], cls), np.delete(want[1], cls))
    assert j < n_P
    own[1, j] = BIG_LLR
    with pytest.raises(ValueError, match="no frozen Pauli prior"):
        side.llr(own)


def test_a_split_tier_s_merge_count_is_both_sides(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    yes = np.ones(1, dtype=bool)
    stubs = [
        _Stub(yes, np.zeros((1, int(s.graph.num_mech)), dtype=np.uint8), 1)
        for s in sides
    ]
    tier = _tier(dem_graph, sides, stubs)
    # absent where no side soft-merges, as on a plain tier
    assert getattr(tier, "merges", None) is None
    stubs[0].merges, stubs[1].merges = 3, 4  # type: ignore[attr-defined]
    assert tier.merges == 7


def test_split_sums_the_two_sides_as_their_expanded_corrections(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    """
    The tier's sparse bookkeeping against the rule on dense arrays.

    Each side's correction is expanded to the whole graph, the first side's value
    taken on a column of both types, and a shot accepted where the sum's syndrome
    matches every detector.
    """
    g = dem_graph
    H = sp.csr_matrix(g.H_csr, dtype=np.int64)
    n_mech = int(H.shape[1])
    rng = np.random.default_rng(3)
    n = 6
    cs = [
        (rng.random((n, int(s.graph.num_mech))) < 0.002).astype(np.uint8) for s in sides
    ]
    cs[0][0], cs[1][0] = 0, 0  # shot 0: nothing set on either side
    yes = np.ones(n, dtype=bool)
    tier = _tier(g, sides, [_Stub(yes, cs[0], 5), _Stub(yes, cs[1], 9)])
    want = np.zeros((n, n_mech), dtype=np.uint8)
    done = np.zeros(n_mech, dtype=bool)
    both = np.ones(n_mech, dtype=bool)
    for c, side, take in zip(cs, sides, tier.take):
        mine = take & ~done
        want[:, mine] = side.expand(c, n_mech)[:, mine]
        done |= take
        both &= take
    assert both.any() and want.any(), "the case sets columns of both types"
    det = (np.asarray(H @ want.T.astype(np.int64)) % 2).T.astype(np.uint8)
    det[1, 0] ^= 1  # shot 1: one detector the sum misses
    llr = np.tile(g.channel_llr_base, (n, 1)).astype(np.float32)
    out = tier.run(det, llr)
    assert out["correction"].dtype == np.uint8
    assert (out["correction"] == want).all()
    assert out["converged"].tolist() == [True, False, True, True, True, True]
    assert out["accept_iters"].tolist() == [9, -1, 9, 9, 9, 9]
    # the set entries it names are the correction's nonzero entries, each once
    r, c, v = out["set_entries"]
    order = np.lexsort((c, r))
    at = np.nonzero(want)
    assert r[order].tolist() == at[0].tolist() and c[order].tolist() == at[1].tolist()
    assert v.dtype == np.uint8 and (v == 1).all()


def _no_scan(*_args: Any) -> Any:
    """Stand in for `set_entries` where the card path must not scan."""
    raise AssertionError("the card path scanned a dense correction")


class _CardStub(_Stub):
    """A `_Stub` that hands its correction back on the card when asked."""

    def run(self, det: Any, llr: Any, **kw: Any) -> dict[str, Any]:
        import cupy as cp

        on_card = kw.pop("device_correction", False)
        out = super().run(det, llr, **kw)
        if on_card:
            out["correction"] = cp.ascontiguousarray(cp.asarray(out["correction"]))
        return out


@pytest.mark.gpu
def test_the_card_s_result_path_returns_the_host_path_s_result(
    cupy: Any, dem_graph: FactorGraph, sides: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    `SplitTypes.run` with the sides' corrections on the card returns the host
    path's outputs, same arrays in the same order, without a host-side scan.
    """
    import alg_decoder.gpu.split as S

    g = dem_graph
    H = sp.csr_matrix(g.H_csr, dtype=np.int64)
    rng = np.random.default_rng(5)
    n = 9
    cs = [
        (rng.random((n, int(s.graph.num_mech))) < 0.003).astype(np.uint8) for s in sides
    ]
    cs[0][0], cs[1][0] = 0, 0
    conv = [np.ones(n, dtype=bool), np.ones(n, dtype=bool)]
    conv[1][4] = False
    stubs = [_CardStub(conv[0], cs[0], 5), _CardStub(conv[1], cs[1], 9)]
    tier = _tier(g, sides, stubs)  # type: ignore[arg-type]
    assert tier.device_syndrome
    llr = np.tile(g.channel_llr_base, (n, 1)).astype(np.float32)
    summed = tier.run(np.zeros((n, H.shape[0]), np.uint8), llr)["correction"]
    det = (np.asarray(H @ summed.T.astype(np.int64)) % 2).T.astype(np.uint8)
    det[2, 3] ^= 1
    want = tier.run(det, llr)
    tier._card = True
    monkeypatch.setattr(S, "set_entries", _no_scan)
    for priors in (llr, cupy.asarray(llr)):
        got = tier.run(det, priors)
        assert set(got) == set(want)
        for key in ("converged", "correction", "accept_iters"):
            assert got[key].dtype == want[key].dtype, key
            assert np.array_equal(got[key], want[key]), key
        for a, b in zip(got["set_entries"], want["set_entries"], strict=True):
            assert isinstance(a, np.ndarray) and a.dtype == b.dtype
            assert a.tolist() == b.tolist()
    yes, no = True, False
    assert want["converged"].tolist() == [yes, yes, no, yes, no, yes, yes, yes, yes]
    assert want["correction"].any()


def test_a_check_matrix_of_other_values_keeps_the_host_syndrome(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    H = sp.csr_matrix(dem_graph.H_csr, dtype=np.int64)
    stubs = [_Stub(np.ones(1, bool), np.zeros((1, 1), np.uint8), 1) for _ in sides]
    assert SplitTypes(list(zip(stubs, sides)), H).device_syndrome
    assert not SplitTypes(list(zip(stubs, sides)), H * 3).device_syndrome


def test_split_needs_both_sides_to_converge(
    dem_graph: FactorGraph, sides: list[Any]
) -> None:
    g = dem_graph
    det = np.zeros((1, g.H_csr.shape[0]), dtype=np.uint8)
    n1, n0 = int(sides[0].graph.num_mech), int(sides[1].graph.num_mech)
    stubs = [
        _Stub(np.ones(1, bool), np.zeros((1, n1), np.uint8), 2),
        _Stub(np.zeros(1, bool), np.zeros((1, n0), np.uint8), 2),
    ]
    llr = g.channel_llr_base[None, :].astype(np.float32)
    assert not _tier(g, sides, stubs).run(det, llr)["converged"][0]


def test_a_split_stage_is_costed_on_its_two_check_types_graphs(
    dem_graph: FactorGraph,
) -> None:
    """
    `schedule_cost.cascade_costs` prices a `gpu_bp_split` stage on the two
    one-type graphs side by side (`pair_graph`), and refuses one without them.
    """
    from alg_decoder import config
    from alg_decoder import schedule_cost as SC

    H, rounds = pair_graph(dem_graph)
    t = np.asarray(dem_graph.det_check_type)
    a, b = (one_type_graph(dem_graph, t == k).graph for k in (1, 0))
    rows, cols = (a.H_csr.shape[i] + b.H_csr.shape[i] for i in (0, 1))
    assert H.shape == (rows, cols)
    assert H.nnz == a.H_csr.nnz + b.H_csr.nnz
    assert rounds == max(int(a.max_rounds), int(b.max_rounds))
    cfg = config.cut(
        config.named("loss_budget_stack_2026_11"), ["S6_c62", "X_T28_c224"]
    )
    with pytest.raises(ValueError, match="each check type alone"):
        SC.cascade_costs(dem_graph.H_csr, cfg, max_rounds=8)
    s, w = SC.cascade_costs(dem_graph.H_csr, cfg, max_rounds=8, split=(H, rounds))
    assert (s.kind, s.edges, s.cap_iters) == ("gpu_bp_split", H.nnz, 62)
    assert s.max_rounds == rounds
    whole = sp.csr_matrix(dem_graph.H_csr).nnz
    assert (w.kind, w.edges, w.max_rounds) == ("gpu_bp", whole, 8)


@pytest.mark.gpu
def test_a_side_s_priors_laid_out_on_the_card_are_the_host_s(
    cupy: Any, dem_graph: FactorGraph, sides: list[Any]
) -> None:
    """
    `SplitTypes._llr_on_device` is `OneType.llr` bit for bit, on static Pauli
    priors and on priors a shot changed.
    """
    g = dem_graph
    yes = np.ones(4, dtype=bool)
    stubs = [_Stub(yes, np.zeros((4, 1), np.uint8), 1) for _ in sides]
    tier = _tier(g, sides, stubs)
    rng = np.random.default_rng(8)
    static = np.tile(g.channel_llr_base, (4, 1)).astype(np.float32)
    static[:, int(g.num_mech_pauli) :] = rng.random(
        (4, static.shape[1] - int(g.num_mech_pauli))
    ).astype(np.float32)
    moved = static.copy()
    moved[1, :50] = np.float32(3.25)
    for priors, is_static in ((static, True), (moved, False)):
        whole = cupy.asarray(priors)
        assert tier._static_on_device(whole) is is_static
        for i, side in enumerate(sides):
            got = tier._llr_on_device(i, whole, is_static)
            want = side.llr(priors)
            assert got.flags.c_contiguous and got.dtype == cupy.float32
            assert cupy.asnumpy(got).tobytes() == want.tobytes()


def _split_stage_and_batch(g: FactorGraph) -> tuple[Any, Any, Any, Any]:
    """
    Build the budget stack's `S6_c62` (`gpu_bp_split`, full soft merge) on
    `g`, and a batch of 12 shots of two Pauli faults and four lost
    measurements each (the fourth shot's detectors cleared).

    Returns:
        `(stage, det, llr, wire_active)`, the batch on the host.

    """
    from alg_decoder import config
    from alg_decoder.loss.masking import loss_masks
    from alg_decoder.stages.gpu import _build_split

    cfg = config.cut(config.named("loss_budget_stack_2026_11"), ["S6_c62"])
    one = cfg.decoder.stages[0]
    stage = _build_split(g, one, cfg.execution.stages[one.name], 1.0, None)
    rng = np.random.default_rng(21)
    n, n_P = 12, int(g.num_mech_pauli)
    meas_lost = np.zeros((n, g.num_measurements), dtype=bool)
    for b in range(n):
        meas_lost[b, rng.choice(g.wire_meas, size=4, replace=False)] = True
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    err = np.zeros((n, g.H_csr.shape[1]), dtype=np.int64)
    for b in range(n):
        err[b, rng.choice(n_P, size=2, replace=False)] = 1
    det = (np.asarray(g.H_csr @ err.T).T % 2).astype(np.uint8)
    det[3, :] = 0  # a shot whose sides set nothing
    return stage, det, llr, wa


@pytest.mark.gpu
def test_a_split_stage_decodes_alike_with_its_priors_on_the_card(
    cupy: Any, dem_graph: FactorGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A built `gpu_bp_split` stage decodes alike with its priors and corrections
    on the card and with the host layout.
    """
    import alg_decoder.gpu.split as S
    from alg_decoder.gpu.stage import device_priors

    stage, det, llr, wa = _split_stage_and_batch(dem_graph)
    split = stage.decoder
    assert isinstance(split, SplitTypes) and split._on_card()
    assert device_priors(split) and stage.takes_device_priors
    with monkeypatch.context() as m:  # the corrections stay on the card
        m.setattr(S, "set_entries", _no_scan)
        cards = [split.run(det, x, wire_active=wa) for x in (llr, cupy.asarray(llr))]
    split._card = False
    host = split.run(det, llr, wire_active=wa)
    for card in cards:
        assert set(host) == set(card)
        for key in ("converged", "correction", "accept_iters"):
            if key in host:
                assert host[key].dtype == card[key].dtype, key
                assert np.array_equal(host[key], card[key]), key
        for a, b in zip(card["set_entries"], host["set_entries"], strict=True):
            assert a.dtype == b.dtype and a.tolist() == b.tolist()
    assert np.asarray(host["converged"]).any()


@pytest.mark.gpu
def test_a_split_stage_counts_both_sides_merges_alike_on_the_card(
    cupy: Any, dem_graph: FactorGraph
) -> None:
    """
    The split tier's `merges` is both sides' count, the same on the card and
    host paths, and the stage reports it as its work.
    """
    from alg_decoder.protocol import ShotBatch

    stage, det, llr, wa = _split_stage_and_batch(dem_graph)
    split = stage.decoder

    def counts() -> list[int]:
        return [int(t.merges) for t, _ in split.sides]

    deltas = []
    for on_card in (True, False):
        split._card = on_card
        before, total = counts(), split.merges
        split.run(det, cupy.asarray(llr) if on_card else llr, wire_active=wa)
        side = [b - a for a, b in zip(before, counts(), strict=True)]
        assert split.merges - total == sum(side)
        deltas.append(side)
    assert deltas[0] == deltas[1]
    assert all(d > 0 for d in deltas[0]), "both sides merge on this batch"
    split._card = True
    batch = ShotBatch(
        det_values=det,
        channel_llr=cupy.asarray(llr),
        shot_ids=np.arange(det.shape[0], dtype=np.int64),
        wire_active=wa,
    )
    work = stage.run(batch).work["gpu"][stage.name]
    assert work["merges"] == sum(deltas[0])


@pytest.mark.gpu
def test_the_card_path_refuses_a_frozen_pauli_prior_from_a_caller(
    cupy: Any, dem_graph: FactorGraph, sides: list[Any]
) -> None:
    """
    As `OneType.llr` on the host, the card's layout refuses a caller's frozen
    Pauli prior: a merged column's member is fixed at build.
    """
    from alg_decoder.loss.masking import BIG_LLR

    g = dem_graph
    n = 2
    yes = np.ones(n, dtype=bool)
    stubs = [
        _CardStub(yes, np.zeros((n, int(s.graph.num_mech)), np.uint8), 1) for s in sides
    ]
    tier = _tier(g, sides, stubs)  # type: ignore[arg-type]
    tier._card = True
    own = np.tile(g.channel_llr_base, (n, 1)).astype(np.float32)
    j = int(np.flatnonzero(np.asarray(sides[0].member.sum(axis=1)).ravel())[0])
    own[1, j] = BIG_LLR
    det = np.zeros((n, g.H_csr.shape[0]), np.uint8)
    for priors in (own, cupy.asarray(own)):
        with pytest.raises(ValueError, match="no frozen Pauli prior"):
            tier.run(det, priors)
