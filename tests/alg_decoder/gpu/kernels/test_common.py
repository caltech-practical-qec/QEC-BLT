"""
`gpu/kernels/common.py`: graph tables, colored check orders, the bundle cache,
and graph capture.

Every table (edges, degrees, the layers' touched variables, the degree padding)
is built from `canonical_csr(H)`, so an H with a stored zero or duplicate entries
decodes as its canonical form; a degree inconsistent with the edge list would
read out of bounds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import scipy.sparse as sp

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import GraphBundleCache
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph


def _canonical(m: int = 30, n: int = 64, seed: int = 1) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    dense = (rng.random((m, n)) < 0.12).astype(np.uint8)
    for c in range(m):  # every check has an edge, every column a check
        dense[c, rng.integers(n)] = 1
    for v in range(n):
        dense[rng.integers(m), v] = 1
    return sp.csr_matrix(dense)


def _messy(H: sp.csr_matrix) -> sp.csr_matrix:
    """
    `H` with a stored zero, an edge stored three times (1+1+1 = 1 mod 2)
    and a non-edge stored twice (1+1 = 0 mod 2): its canonical form is `H`.
    """
    dense = H.toarray()
    rows = [list(np.flatnonzero(r)) for r in dense]
    vals = [[1] * len(r) for r in rows]
    zero_col = int(np.flatnonzero(dense[0] == 0)[0])
    rows[0].insert(0, zero_col)
    vals[0].insert(0, 0)
    edge = int(np.flatnonzero(dense[1])[0])
    rows[1] += [edge, edge]
    vals[1] += [1, 1]
    hole = int(np.flatnonzero(dense[2] == 0)[0])
    rows[2] += [hole, hole]
    vals[2] += [1, 1]
    indptr = np.cumsum([0] + [len(r) for r in rows])
    M = sp.csr_matrix(
        (np.concatenate(vals), np.concatenate(rows), indptr), shape=H.shape
    )
    assert M.nnz == H.nnz + 5 and not M.has_canonical_format
    return M


def test_the_canonical_csr_sums_duplicates_mod_2_and_drops_zeros() -> None:
    from alg_decoder.gpu.kernels.common import canonical_csr

    H = _canonical()
    C = canonical_csr(_messy(H))
    assert C.dtype == np.uint8 and C.has_canonical_format
    assert (C != H).nnz == 0 and C.nnz == H.nnz and set(C.data.tolist()) == {1}


def test_every_table_of_a_messy_h_is_its_canonical_forms() -> None:
    from alg_decoder.gpu.kernels.common import (
        build_arrays,
        compute_degree_padding,
        layer_touched_vars,
    )

    H = _canonical()
    M = _messy(H)
    pad = compute_degree_padding(H)
    assert compute_degree_padding(M) == pad
    # Mappings, as the loop below indexes them by a variable key
    a: Mapping[str, Any] = build_arrays(H, *pad)
    b: Mapping[str, Any] = build_arrays(M, *pad)
    for k, v in a.items():
        if k == "csr":
            assert (b[k] != v).nnz == 0
        else:
            assert np.array_equal(np.asarray(b[k]), np.asarray(v)), k
    # the degrees are the edge lists' own: a check reads its edges, no others
    assert np.array_equal((b["c2e"] < b["nnz"]).sum(axis=1), b["c_degrees"])
    order = np.random.default_rng(2).permutation(H.shape[0]).astype(np.int32)
    for o in (None, order):
        fa, oa = layer_touched_vars(a["csr"], 4, o)
        fb, ob = layer_touched_vars(b["csr"], 4, o)
        assert np.array_equal(fa, fb) and np.array_equal(oa, ob)


def _tier(kind: str, H: sp.csr_matrix, ctx: FactorGraph) -> GpuBP | GpuRelayBP:
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.kernels.common import compute_degree_padding
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase

    dc, dv = compute_degree_padding(H)
    common: dict[str, Any] = dict(
        dc_pad=dc, dv_pad=dv, K=4, verbose=False, ladder_ctx=ctx, blend_alpha=0.0
    )
    if kind == "t1":
        return GpuBP(H, ctx.channel_llr_base, n_iters=20, **common)
    phase = RelayPhase("t", [(1.0, 0.0)], num_sets=4, leg_max_iter=8, quorum=1)
    return GpuRelayBP(
        H,
        ctx.channel_llr_base,
        obs_matrix=ctx.L_csr,
        phase=phase,
        batch_size=16,
        **common,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["t1", "t2"])
def test_a_messy_h_decodes_as_its_canonical_form(kind: str, cupy: Any) -> None:
    from alg_decoder.dem_tools.map_to_context import lossless_context
    from alg_decoder.loss.graph import factor_graph

    H = _canonical()
    rng = np.random.default_rng(3)
    L = sp.csr_matrix((rng.random((2, H.shape[1])) < 0.2).astype(np.uint8))
    ctx = factor_graph(lossless_context(H, L, rng.uniform(5e-3, 3e-2, size=H.shape[1])))
    p = 1.0 / (1.0 + np.exp(ctx.channel_llr_base.astype(np.float64)))
    err = (rng.random((24, H.shape[1])) < p).astype(np.uint8)
    det_values = ((H @ err.T).T % 2).astype(np.uint8)
    want = _tier(kind, H, ctx).run(det_values)
    got = _tier(kind, _messy(H), ctx).run(det_values)
    assert np.asarray(want["converged"]).any()
    for k, v in want.items():
        if isinstance(v, np.ndarray) and v.dtype != object:
            assert np.array_equal(got[k], v), k


# The bundle cache (no GPU: integers stand in for bundles).


def _cache(
    keep: Callable[[int], bool], others: int
) -> tuple[GraphBundleCache[str], list[int], list[int]]:
    from alg_decoder.gpu.kernels.common import GraphBundleCache

    built: list[int] = []
    dropped: list[int] = []

    def build(n_shots: int) -> str:
        built.append(n_shots)
        return f"bundle{n_shots}"

    cache = GraphBundleCache(
        build, keep=keep, others=lambda: others, drop=dropped.append
    )
    return cache, built, dropped


def _conflicts_inside(H: sp.csr_matrix, order: Any, K: int) -> int:
    """Pairs of checks that share a mechanism and sit in one layer."""
    from alg_decoder.gpu.kernels.common import layer_ranges

    m = H.shape[0]
    layer = np.empty(m, dtype=np.int64)
    for k, (ls, le) in enumerate(layer_ranges(m, K)):
        layer[np.arange(m)[ls:le] if order is None else order[ls:le]] = k
    adj = sp.coo_matrix((H.astype(np.int32) @ H.astype(np.int32).T))
    off = adj.row != adj.col
    return int((layer[adj.row[off]] == layer[adj.col[off]]).sum()) // 2


def test_colored_layers_keep_conflicting_checks_apart() -> None:
    from alg_decoder.gpu.kernels.common import (
        COLORED,
        check_order_permutation,
        colored_check_order,
        layer_ranges,
        schedule_order,
    )

    # checks in time order: each shares mechanisms with its neighbors only
    m, n = 60, 240
    rows = np.repeat(np.arange(m), 12)
    cols = (4 * rows + np.tile(np.arange(12), m)) % n
    H = sp.csr_matrix((np.ones(rows.size, np.uint8), (rows, cols)), shape=(m, n))
    for K in (4, 6, 10):
        order = colored_check_order(H, K)
        assert sorted(order.tolist()) == list(range(m)) and order.dtype == np.int32
        # the identity order's layers are runs of neighbors; colored ones are not
        assert _conflicts_inside(H, order, K) < _conflicts_inside(H, None, K)
        # a layer's checks in increasing index, and the same order every time
        assert all((np.diff(order[ls:le]) > 0).all() for ls, le in layer_ranges(m, K))
        assert np.array_equal(order, colored_check_order(H, K))
    # enough layers: no two checks of a layer share a mechanism
    assert _conflicts_inside(H, colored_check_order(H, 10), 10) == 0
    # another seed is another coloring, as good
    other = colored_check_order(H, 10, seed=3)
    assert not np.array_equal(other, colored_check_order(H, 10))
    assert _conflicts_inside(H, other, 10) == 0
    with pytest.raises(ValueError, match="seed"):
        colored_check_order(H, 10, seed=-1)
    # the stage's order: the coloring from -2 down, the other orders above it
    assert COLORED == -2
    assert np.array_equal(schedule_order(H, 10, -2), colored_check_order(H, 10))
    assert np.array_equal(schedule_order(H, 10, -5), other)
    assert schedule_order(H, 10, 0) is None
    for code in (-1, 7):
        assert np.array_equal(
            schedule_order(H, 10, code), check_order_permutation(m, code)
        )


def test_the_colored_cut_is_this_exact_order() -> None:
    """
    The exact colored orders of one fixed H are pinned.

    Which checks share a layer decides every decode of the relay stages that run
    on a colored cut, and another coloring as good would pass the test above.
    """
    from alg_decoder.gpu.kernels.common import colored_check_order

    m, n = 36, 90
    rows, cols = [], []
    for r in range(m):
        for j in range(3 + r % 4):
            rows.append(r)
            cols.append((5 * r + 7 * j * j + (r * j) % 11) % n)
    H = sp.csr_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(m, n))
    expected = {
        0: [0, 1, 2, 3, 9, 17, 6, 15, 18, 22, 23, 32, 11, 20, 21, 26, 30, 34,
            7, 10, 12, 16, 19, 33, 4, 5, 8, 24, 25, 31, 13, 14, 27, 28, 29, 35],
        1: [3, 8, 27, 28, 30, 34, 5, 9, 15, 18, 22, 32, 6, 7, 11, 26, 33, 35,
            1, 10, 13, 16, 23, 31, 2, 12, 17, 19, 21, 25, 0, 4, 14, 20, 24, 29],
    }  # fmt: skip
    for seed, order in expected.items():
        assert colored_check_order(H, 6, seed).tolist() == order


def test_t1s_cache_holds_its_batch1_bundle_and_two_widths_lru() -> None:
    cache, built, dropped = _cache(lambda n_shots: n_shots == 1, 2)
    for n_shots in (1, 8, 32, 8, 64):
        cache.bundle(n_shots)
    assert built == [1, 8, 32, 64]  # the second 8 was a hit
    assert dropped == [32]  # least recently used of the evictable widths
    assert list(cache) == [1, 8, 64] and next(reversed(cache)) == 64
    assert cache[8] == "bundle8" and len(cache) == 3


def test_t2s_cache_holds_its_standing_widths_and_one_other() -> None:
    standing = {8, 16, 2048}
    cache, built, dropped = _cache(lambda n_shots: n_shots in standing, 1)
    for n_shots in (2048, 16, 5, 7, 8, 7):
        cache.bundle(n_shots)
    assert dropped == [5]  # a second other width evicts the first, before its build
    assert set(cache) == {2048, 16, 7, 8}
    assert built == [2048, 16, 5, 7, 8]


def test_a_failed_capture_leaves_capture_mode(cupy: Any) -> None:
    """
    A step that raises ends the capture, so the device is usable again (an
    open capture makes `synchronize` raise).
    """
    from alg_decoder.gpu.kernels.common import capture

    def boom() -> None:
        raise RuntimeError("step failed")

    with pytest.raises(RuntimeError, match="step failed"):
        capture(boom)
    cupy.cuda.Device().synchronize()


class _FailingInstantiation:
    """A stream whose final `end_capture` raises `error`: no device needed."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __enter__(self) -> _FailingInstantiation:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def begin_capture(self) -> None:
        return None

    def end_capture(self) -> None:
        raise self.error


def _capture_failing_with(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[BaseException, BaseException]:
    cupy = pytest.importorskip("cupy")
    from cupy_backends.cuda.api.runtime import CUDARuntimeError

    from alg_decoder.gpu.kernels.common import capture

    error = CUDARuntimeError(status)
    stream = _FailingInstantiation(error)
    monkeypatch.setattr(cupy.cuda, "Stream", lambda non_blocking: stream)
    with pytest.raises(BaseException) as raised:
        capture(lambda: None)
    return raised.value, error


def test_a_graph_instantiation_out_of_memory_raises_cupys_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A `cudaErrorMemoryAllocation` (2) at `graphInstantiate` becomes cupy's
    `OutOfMemoryError`, the type the device budget's retry unloads a decoder on.
    """
    raised, error = _capture_failing_with(2, monkeypatch)
    import cupy  # after the helper's skip on a host without cupy

    assert isinstance(raised, cupy.cuda.memory.OutOfMemoryError)
    assert raised.__cause__ is error
    assert "instantiat" in str(raised)


def test_another_graph_instantiation_error_propagates_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_value = 1
    raised, error = _capture_failing_with(invalid_value, monkeypatch)
    from cupy_backends.cuda.api.runtime import CUDARuntimeError

    assert raised is error and type(raised) is CUDARuntimeError
    assert raised.status == invalid_value


def test_a_layer_s_variables_are_those_its_checks_touch_sorted_and_once() -> None:
    import scipy.sparse as sp

    from alg_decoder.gpu.kernels.common import layer_ranges, layer_touched_vars

    rng = np.random.default_rng(3)
    H = sp.csr_matrix((rng.random((30, 200)) < 0.06).astype(np.uint8))
    H = sp.vstack(
        [H, sp.csr_matrix((1, 200), dtype=np.uint8)]
    ).tocsr()  # an empty check
    # 31 layers: the empty check is a layer with no edge (a one-check-type
    # graph has whole layers of emptied rows)
    for K, order in ((4, None), (7, rng.permutation(31).astype(np.int32)), (31, None)):
        flat, offsets = layer_touched_vars(H, K, order)
        assert flat.dtype == offsets.dtype == np.int32 and offsets.shape == (K + 1,)
        checks = np.arange(31) if order is None else order
        for k, (ls, le) in enumerate(layer_ranges(31, K)):
            want = sorted({int(v) for c in checks[ls:le] for v in H[int(c)].indices})
            assert flat[offsets[k] : offsets[k + 1]].tolist() == want
