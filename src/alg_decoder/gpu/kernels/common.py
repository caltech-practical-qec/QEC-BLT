"""
Shared parts of the GPU BP and Relay-BP decoders.

Launch geometry of the check kernels, the values a frozen mechanism is pinned
at, the host tables and layer schedules built from the DEM check matrix, and
CUDA graph capture and caching (`capture`, `GraphBundleCache`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, Generic, TypedDict, TypeVar

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

#: CUDA runtime status `cudaErrorMemoryAllocation` (cupy names no constant).
CUDA_ERROR_MEMORY_ALLOCATION = 2
#: Threads per warp: the x-width of every block of BP's and Relay-BP's kernels.
BWARP = 32
#: Warps per check-kernel block (BWARP * N_WARPS is CUDA's 1024-thread cap). A
#: check's edges are split into N_WARPS contiguous slices, one per warp, and
#: each thread keeps its slice's signs in a 128-bit cache, so a check may have
#: up to N_WARPS * 128 = 4096 edges (`check_sign_cache`).
N_WARPS = 32
#: Mechanisms per block of the latch's per-lane copies: a block is LATCH_ROWS
#: mechanisms of one warp's lanes, so a lane with nothing to copy exits its
#: block at once. Any value writes the same bytes.
LATCH_ROWS = 64
#: Warps per block of the per-variable kernels (the re-syncs, the relay's memory
#: init), chosen by the card; the arithmetic is bit-identical either way. Cards
#: below compute capability 7.0 ran slower with 4 and keep one-variable blocks
#: with a shared-memory edge list.
_VAR_WARPS_FAST = 4
_VAR_WARPS_MIN_CC = 70
#: The per-thread sign cache of the check kernels, in bits.
SIGN_CACHE_BITS = 128

#: The posterior a frozen mechanism is pinned at: one this shot's measurements
#: rule out, whatever the check evidence says. The freeze threshold is passed
#: in by the engine (`sources.header`'s `frozen_thr`).
LLR_MAX = 20.0
#: The pin under `remove_frozen`: a message from a mechanism at PIN_INF is never
#: a check minimum and always has sign +, which in min-sum deletes it from H
#: (the sum-product check drops its term).
PIN_INF = 1e20

#: The type of a bundle a `GraphBundleCache` holds.
BundleT = TypeVar("BundleT")


def var_warps() -> int:
    """
    Return the per-variable kernels' warps per block on the current card.
    """
    import cupy as cp

    cc = int(cp.cuda.Device().compute_capability)
    return _VAR_WARPS_FAST if cc >= _VAR_WARPS_MIN_CC else 1


class GraphArrays(TypedDict):
    """
    The host tables `build_arrays` returns, from one canonical CSR.

    Attributes:
        m: number of checks (rows of `H`).
        n: number of mechanisms (columns of `H`).
        nnz: number of edges; the padding of `c2e` and `v2e`, `c2v`'s zero row.
        dc_pad, dv_pad: padded check and variable degrees the tables are sized to.
        dc_real, dv_real: largest check and variable degrees.
        c2e: int32 `[m, dc_pad]`, each check's edges, padded with `nnz`.
        v2e: int32 `[n, dv_pad]`, each variable's edges, padded with `nnz`.
        c_neigh_padded: int32 `[m, dc_pad]`, each check's variables, padded with `n`.
        c_neighbors: int32 `[m, dc_real]`, each check's variables at the real
            degree, padded with `n`, for the residual.
        c_valid: int32 `[m, dc_real]`, 1 where `c_neighbors` holds a variable.
        c_degrees: int32 `[m]`, each check's degree.
        csr: the canonical CSR every table is built from.

    """

    m: int
    n: int
    nnz: int
    dc_pad: int
    dv_pad: int
    dc_real: int
    dv_real: int
    c2e: npt.NDArray[np.int32]
    v2e: npt.NDArray[np.int32]
    c_neigh_padded: npt.NDArray[np.int32]
    c_neighbors: npt.NDArray[np.int32]
    c_valid: npt.NDArray[np.int32]
    c_degrees: npt.NDArray[np.int32]
    csr: sp.csr_matrix


def check_sign_cache(dc_pad: int) -> None:
    """
    Refuse a check width the check kernels' sign cache cannot hold.

    A wider check's sign bits would wrap silently, not fail.

    Args:
        dc_pad: padded check degree the kernels compile at.

    Raises:
        ValueError: If a warp's slice of a `dc_pad`-edge check exceeds
            `SIGN_CACHE_BITS` edges.

    """
    per_warp = (int(dc_pad) + N_WARPS - 1) // N_WARPS
    if per_warp > SIGN_CACHE_BITS:
        raise ValueError(
            f"dc_pad={dc_pad} too large: max_elems_per_warp={per_warp} exceeds "
            f"the {SIGN_CACHE_BITS}-bit sign cache (max supported dc_pad = "
            f"{N_WARPS * SIGN_CACHE_BITS})."
        )


def check_order_permutation(m: int, check_order: int) -> npt.NDArray[np.int32] | None:
    """
    Return the order a layered schedule visits `m` checks in.

    Layer k holds checks `order[ls:le]` of its range.

    Args:
        m: number of checks.
        check_order: 0 for the identity, -1 for the reversal, a seed > 0 for a
            uniformly random permutation drawn from it.

    Returns:
        None for the identity, else int32 `[m]`, the permutation.

    Raises:
        ValueError: If `check_order` is below -1.

    """
    if check_order == 0:
        return None
    if check_order == -1:
        return np.arange(m - 1, -1, -1, dtype=np.int32)
    if check_order < -1:
        raise ValueError(f"check_order must be -1, 0 or a seed > 0; got {check_order}")
    return np.random.default_rng(check_order).permutation(m).astype(np.int32)


#: The largest `check_order` that asks for colored layers
#: (`colored_check_order`); `COLORED - s` is the coloring of seed s.
COLORED = -2


def colored_check_order(
    H: sp.spmatrix | npt.NDArray[np.generic], K: int, seed: int = 0
) -> npt.NDArray[np.int32]:
    """
    Return a check order whose K layers are classes of a balanced coloring.

    Two checks that share a mechanism conflict: updated in one layer, neither
    sees the other's message. The checks are taken most conflicted first, each
    into the layer with room that holds the fewest checks it conflicts with
    (ties: the most room); the layers are the equal slices `layer_ranges` cuts.

    Args:
        H: DEM check matrix.
        K: number of layers.
        seed: equally conflicted checks in index order at 0, else permuted by the seed.

    Returns:
        int32 `[m]`: layer k holds checks `order[ls:le]`, in increasing index.

    Raises:
        ValueError: If `seed` is negative.

    """
    if seed < 0:
        raise ValueError(f"a coloring's seed is 0 or more, got {seed}")
    csr = sp.csr_matrix(H).astype(np.int32)
    m = csr.shape[0]
    adj = (csr @ csr.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    conflicts = np.diff(adj.indptr)
    first = np.random.default_rng(seed).permutation(m) if seed else np.arange(m)
    visit = first[np.argsort(-conflicts[first], kind="stable")]
    room = np.array([le - ls for ls, le in layer_ranges(m, K)], dtype=np.int64)
    layer = np.full(m, -1, dtype=np.int64)
    for v in visit:
        nb = layer[adj.indices[adj.indptr[v] : adj.indptr[v + 1]]]
        held = np.bincount(nb[nb >= 0], minlength=K).astype(np.float64)
        held[room == 0] = np.inf
        k = int(np.lexsort((-room, held))[0])
        layer[v] = k
        room[k] -= 1
    return np.argsort(layer, kind="stable").astype(np.int32)


def schedule_order(
    H: sp.spmatrix | npt.NDArray[np.generic], K: int, check_order: int
) -> npt.NDArray[np.int32] | None:
    """
    Return the order a stage's layered schedule visits its checks in.

    Args:
        H: the DEM check matrix the stage decodes on.
        K: its layers.
        check_order: 0 the identity, -1 the reversal, a seed > 0 a random
            permutation (`check_order_permutation`); `COLORED - s` the
            balanced coloring of seed s (`colored_check_order`).

    Returns:
        None for the identity, else int32 `[m]`, the permutation.

    """
    if check_order <= COLORED:
        return colored_check_order(H, K, COLORED - check_order)
    return check_order_permutation(sp.csr_matrix(H).shape[0], check_order)


def canonical_csr(H: sp.spmatrix | npt.NDArray[np.generic]) -> sp.csr_matrix:
    """
    Return `H` as the GF(2) CSR the kernels read.

    Every edge list, degree and layer table is built from this one matrix: a
    stored zero or a duplicate counted in a degree but not in the edge list
    would walk a check kernel into the padding (an out-of-bounds read).

    Args:
        H: DEM check matrix, in any sparse format or dense.

    Returns:
        uint8 CSR with duplicate entries summed mod 2, no stored zeros and
        sorted indices.

    """
    csr = sp.csr_matrix(H, dtype=np.int64, copy=True)
    csr.sum_duplicates()
    csr.data %= 2
    csr.eliminate_zeros()
    return csr.astype(np.uint8)


def compute_degree_padding(H: sp.spmatrix | npt.NDArray[np.generic]) -> tuple[int, int]:
    """
    Return the degree pads of `H`'s canonical form, with no margin.

    BP and Relay-BP size their padded edge tables and compile their kernels at
    these; a degree above its pad raises (`build_arrays`).

    Args:
        H: DEM check matrix, in any sparse format or dense.

    Returns:
        `(dc_pad, dv_pad)`: the largest check degree and the largest variable
        degree.

    """
    csr = canonical_csr(H)
    dc_pad = int(np.diff(csr.indptr).max())
    dv_pad = int(np.diff(csr.tocsc().indptr).max())
    return dc_pad, dv_pad


def build_arrays(
    H: sp.spmatrix | npt.NDArray[np.generic], dc_pad: int, dv_pad: int
) -> GraphArrays:
    """
    Build the host tables BP and Relay-BP upload, from `H`'s canonical form.

    Args:
        H: DEM check matrix, in any sparse format or dense.
        dc_pad: padded check degree to size the check tables to.
        dv_pad: padded variable degree to size the variable table to.

    Returns:
        The tables, `GraphArrays`.

    Raises:
        ValueError: If a check degree exceeds `dc_pad` or a variable degree
            exceeds `dv_pad`.

    """
    csr = canonical_csr(H)
    m, n = csr.shape
    indptr = csr.indptr.astype(np.int32)
    indices = csr.indices.astype(np.int32)
    nnz = csr.nnz
    dc_real = int(np.diff(indptr).max())
    if dc_real > dc_pad:
        raise ValueError(f"dc_max={dc_real} > dc_pad={dc_pad}")
    dv_real = int(np.diff(csr.tocsc().indptr).max())
    if dv_real > dv_pad:
        raise ValueError(f"dv_max={dv_real} > dv_pad={dv_pad}")

    edge_v = indices
    c2e = np.full((m, dc_pad), nnz, dtype=np.int32)
    c_neigh_padded = np.full((m, dc_pad), n, dtype=np.int32)
    c_neighbors = np.full((m, dc_real), n, dtype=np.int32)
    c_valid = np.zeros((m, dc_real), dtype=np.int32)
    for c in range(m):
        s, e = indptr[c], indptr[c + 1]
        d = e - s
        c2e[c, :d] = np.arange(s, e)
        c_neigh_padded[c, :d] = indices[s:e]
        c_neighbors[c, :d] = indices[s:e]
        c_valid[c, :d] = 1

    v2e = np.full((n, dv_pad), nnz, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)
    for ei in range(nnz):
        v = edge_v[ei]
        v2e[v, counts[v]] = ei
        counts[v] += 1

    return GraphArrays(
        m=m,
        n=n,
        nnz=nnz,
        dc_pad=dc_pad,
        dv_pad=dv_pad,
        dc_real=dc_real,
        dv_real=dv_real,
        c2e=c2e,
        v2e=v2e,
        c_neigh_padded=c_neigh_padded,
        c_neighbors=c_neighbors,
        c_valid=c_valid,
        # the same canonical CSR as the edge lists, so degrees match them
        c_degrees=np.diff(indptr).astype(np.int32),
        csr=csr,
    )


def layer_ranges(m: int, K: int) -> list[tuple[int, int]]:
    """
    Split `m` checks into the layered schedule's K layers.

    Args:
        m: number of checks.
        K: number of layers.

    Returns:
        Each layer's positions `[ls, le)` in the check order, consecutive; the
        first `m % K` layers hold one check more.

    Raises:
        ValueError: If `K` is not in `[1, m]`.

    """
    if K < 1 or K > m:
        raise ValueError(f"K must satisfy 1<=K<=m; got K={K}, m={m}")
    base = m // K
    rem = m - base * K
    ranges = []
    s = 0
    for k in range(K):
        sz = base + (1 if k < rem else 0)
        ranges.append((s, s + sz))
        s += sz
    return ranges


def layer_touched_vars(
    H: sp.spmatrix | npt.NDArray[np.generic],
    K: int,
    order: npt.NDArray[np.int32] | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """
    List the variables each layer re-syncs after its checks.

    Layer k's variables are those of the checks it processes,
    `order[ls:le]`.

    Args:
        H: canonical CSR (`build_arrays`' `csr`).
        K: number of layers.
        order: check order (`check_order_permutation`); None for the
            identity.

    Returns:
        `(flat, offsets)`: layer k's variables are
        `flat[offsets[k]:offsets[k + 1]]`, sorted; int32 both, `offsets` of
        length `K + 1`.

    """
    H = sp.csr_matrix(H)
    m = H.shape[0]
    pieces = []
    offsets = np.zeros(K + 1, dtype=np.int32)
    for k, (ls, le) in enumerate(layer_ranges(m, K)):
        rows = H[ls:le] if order is None else H[order[ls:le]]
        # a sort and a mask: numpy 2.3's hashing `np.unique` is much slower here
        v = np.sort(rows.indices)
        first = np.ones(v.size, dtype=bool)  # a layer may have no edge
        first[1:] = v[1:] != v[:-1]
        v_uniq = v[first].astype(np.int32)
        pieces.append(v_uniq)
        offsets[k + 1] = offsets[k] + v_uniq.size
    flat = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)
    return flat.astype(np.int32), offsets


def capture(*steps: Callable[[], None]) -> Any:
    """
    Capture `steps`' launches, in order, as one CUDA graph.

    The capture runs on a fresh non-blocking stream. A step may launch kernels
    and copy into existing buffers, but never allocate or synchronize. An
    instantiation out of memory (a plain `CUDARuntimeError` from cupy) is
    raised as `OutOfMemoryError`, so the device budget's unload and retry
    covers it.

    Args:
        *steps: functions that record launches onto the current stream.

    Returns:
        The captured `cupy.cuda.Graph`.

    Raises:
        cupy.cuda.memory.OutOfMemoryError: If instantiating the graph runs out
            of device memory.

    """
    import cupy as cp

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        try:
            for step in steps:
                step()
        except BaseException:
            stream.end_capture()  # leave capture mode; the partial graph is dropped
            raise
        try:
            return stream.end_capture()
        except cp.cuda.runtime.CUDARuntimeError as e:
            if e.status != CUDA_ERROR_MEMORY_ALLOCATION:
                raise
            raise _graph_out_of_memory() from e


def _graph_out_of_memory() -> MemoryError:
    import cupy as cp

    # the driver does not report the size, so "allocating N bytes" would be false
    error: MemoryError = cp.cuda.memory.OutOfMemoryError(0, 0)
    error.args = ("Out of memory instantiating a captured CUDA graph.",)
    return error


class GraphBundleCache(Mapping[int, BundleT], Generic[BundleT]):
    """
    A stage's captured bundles, one per batch width, bounded.

    A bundle (its graphs and the device buffers they read by address) is built
    on a width's first call and reused after. Widths `keep` accepts are always
    held; of the others at most `others()`, least recently used evicted first
    and before the build, so peak memory holds only the survivors.

    Read as a mapping (width -> bundle), most recently used last.

    Args:
        build: builds the bundle of a width.
        keep: True for a width that is always held.
        others: how many widths `keep` does not name may be held.
        drop: called with each evicted width.

    """

    def __init__(
        self,
        build: Callable[[int], BundleT],
        *,
        keep: Callable[[int], bool],
        others: Callable[[], int],
        drop: Callable[[int], None] = lambda n_lanes: None,
    ) -> None:
        self._build, self._keep, self._others, self._drop = build, keep, others, drop
        self._held: dict[int, BundleT] = {}

    def bundle(self, n_lanes: int) -> BundleT:
        """
        Return width `n_lanes`'s bundle: the held one, or a new one built
        after evicting.

        Args:
            n_lanes: batch width.

        Returns:
            The bundle, now the most recently used.

        """
        held = self._held.pop(n_lanes, None)
        if held is None and not self._keep(n_lanes):
            evictable = [b for b in self._held if not self._keep(b)]
            while evictable and len(evictable) >= self._others():
                old = evictable.pop(0)  # least recently used first
                del self._held[old]
                self._drop(old)
        if held is None:
            held = self._build(n_lanes)
        self._held[n_lanes] = held  # most recently used last
        return held

    def __getitem__(self, n_lanes: int) -> BundleT:
        return self._held[n_lanes]

    def __iter__(self) -> Iterator[int]:
        return iter(self._held)

    def __reversed__(self) -> Iterator[int]:
        return reversed(self._held)

    def __len__(self) -> int:
        return len(self._held)
