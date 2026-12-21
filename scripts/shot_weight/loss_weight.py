"""
The weight of a shot with atom loss, w(d | losses).

The gauge mechanisms of a shot's active loss locations span its gauge, so

    w(d | losses) = min{|e| : H e = d + g, g in the shot's gauge},

counting Pauli mechanisms only (a loss is heralded). It is bounded from above
by `weight`'s greedy search run modulo the gauge: two mechanisms are one class
when their detectors differ by a gauge element, a mechanism inside the gauge
costs nothing, and two fired classes are replaced by a third when the three
cancel up to the gauge. With no loss it is `weight.greedy_weight`'s search move
for move. No order-2 moves: one would need three of four classes fired, so an
order-1 sweep applies one of its generators first.

A move may change the observables where the losses open a short logical
operator, so each shot carries `in_class`. Equality modulo the gauge is read
from GF(2)-linear 64-bit hashes made to vanish on the gauge (its reduced
echelon form, a pivot detector's word replaced by the XOR of its row's other
words). Needs numba.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numba
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from scripts.shot_weight.weight import HASH_SEED, MAX_SWEEPS, _detector_words, _jit

Ints = npt.NDArray[np.int64]
Words = npt.NDArray[np.uint64]

#: The seed offsets of the third hash (detectors and observables together).
_FULL_DET, _FULL_OBS = 2, 3


@dataclasses.dataclass(frozen=True)
class QuotientMoveSet:
    """
    What the search modulo a gauge reads of one circuit's DEM.

    Attributes:
        col_ptr, col_det: CSC of H over the Pauli mechanisms (detectors).
        obs_ptr, obs_idx: CSC of L over the Pauli mechanisms (observables).
        gauge_ptr, gauge_det: CSC of H over the loss mechanisms.
        gauge_obs_ptr, gauge_obs: CSC of L over the loss mechanisms.
        words: uint64 `[n_det, 2]` the detectors' words of the two class
            hashes (`weight`'s own).
        full_words: uint64 `[n_det]` the detectors' words of the third hash.
        obs_words: uint64 `[n_obs]` the observables' words of the third hash.
        num_detectors, num_observables: the DEM's.

    """

    col_ptr: Ints
    col_det: Ints
    obs_ptr: Ints
    obs_idx: Ints
    gauge_ptr: Ints
    gauge_det: Ints
    gauge_obs_ptr: Ints
    gauge_obs: Ints
    words: Words
    full_words: Words
    obs_words: Words
    num_detectors: int
    num_observables: int

    @property
    def num_pauli(self) -> int:
        """The Pauli mechanisms."""
        return int(self.col_ptr.shape[0] - 1)


def _csc(m: Any) -> tuple[Ints, Ints]:
    m = sp.csc_matrix(m)
    m.sort_indices()
    return m.indptr.astype(np.int64), m.indices.astype(np.int64)


def build_quotient_move_set(
    pauli_check: Any, pauli_obs: Any, loss_check: Any, loss_obs: Any
) -> QuotientMoveSet:
    """
    Read the search's tables off a DEM.

    Args:
        pauli_check: H over the Pauli mechanisms, `[n_det, n_pauli]`.
        pauli_obs: L over them, `[n_obs, n_pauli]`.
        loss_check: H over the loss mechanisms, `[n_det, n_loss]` (zero
            columns for a lossless DEM).
        loss_obs: L over them, `[n_obs, n_loss]`.

    Returns:
        The move set.

    Raises:
        ValueError: If a Pauli mechanism flips no detector (the search would
            drop it as free without a loss).

    """
    col_ptr, col_det = _csc(pauli_check)
    if (np.diff(col_ptr) == 0).any():
        raise ValueError("a Pauli mechanism flips no detector")
    n_det, n_obs = int(pauli_check.shape[0]), int(pauli_obs.shape[0])
    words = np.stack([_detector_words(n_det, HASH_SEED + i) for i in range(2)], axis=1)
    return QuotientMoveSet(
        col_ptr,
        col_det,
        *_csc(pauli_obs),
        *_csc(loss_check),
        *_csc(loss_obs),
        np.ascontiguousarray(words),
        _detector_words(n_det, HASH_SEED + _FULL_DET),
        _detector_words(n_obs, HASH_SEED + _FULL_OBS),
        n_det,
        n_obs,
    )


@_jit()
def _echelon(
    mechs: Any,
    gauge_ptr: Any,
    gauge_det: Any,
    gauge_obs_ptr: Any,
    gauge_obs: Any,
    n_det: int,
    n_obs: int,
) -> tuple[Any, Any, int]:
    """
    Bring a shot's gauge mechanisms to reduced echelon form on the detectors.

    Rows are bit sets: the detectors, then the observables from a fresh word.
    A row's pivot is its lowest detector; no row holds another's pivot.
    Returns (rows `[rank, words]`, pivots `[rank]`, free): `free` counts the
    gauge elements that flip an observable and no detector.
    """
    dw = (n_det + 63) // 64
    nw = dw + (n_obs + 63) // 64
    rows = np.zeros((len(mechs), nw), np.uint64)
    pivots = np.zeros(len(mechs), np.int64)
    rank = 0
    free = 0
    one = np.uint64(1)
    v = np.zeros(nw, np.uint64)
    for m in mechs:
        v[:] = 0
        for k in range(gauge_ptr[m], gauge_ptr[m + 1]):
            d = gauge_det[k]
            v[d >> 6] ^= one << np.uint64(d & 63)
        for k in range(gauge_obs_ptr[m], gauge_obs_ptr[m + 1]):
            o = gauge_obs[k]
            v[dw + (o >> 6)] ^= one << np.uint64(o & 63)
        for r in range(rank):
            p = pivots[r]
            if (v[p >> 6] >> np.uint64(p & 63)) & one:
                for w in range(nw):
                    v[w] ^= rows[r, w]
        pivot = -1
        for w in range(dw):
            if v[w]:
                low = v[w] & (~v[w] + one)
                bit = 0
                while (low >> np.uint64(bit)) != one:
                    bit += 1
                pivot = 64 * w + bit
                break
        if pivot < 0:
            for w in range(dw, nw):
                if v[w]:
                    free += 1
                    break
            continue
        for r in range(rank):
            if (rows[r, pivot >> 6] >> np.uint64(pivot & 63)) & one:
                for w in range(nw):
                    rows[r, w] ^= v[w]
        rows[rank, :] = v
        pivots[rank] = pivot
        rank += 1
    return rows[:rank], pivots[:rank], free


@_jit()
def _gauged_words(
    rows: Any, pivots: Any, words: Any, full_words: Any, obs_words: Any
) -> tuple[Any, Any]:
    """
    Give the detector words that make the three hashes vanish on the gauge:
    a pivot's word is the XOR of the words of its row's other bits.
    """
    n_det = words.shape[0]
    dw = (n_det + 63) // 64
    one = np.uint64(1)
    w2 = words.copy()
    wf = full_words.copy()
    for r in range(len(pivots)):
        a0 = np.uint64(0)
        a1 = np.uint64(0)
        af = np.uint64(0)
        p = pivots[r]
        for w in range(rows.shape[1]):
            x = rows[r, w]
            while x:
                low = x & (~x + one)
                bit = 0
                while (low >> np.uint64(bit)) != one:
                    bit += 1
                x ^= low
                if w < dw:
                    d = 64 * w + bit
                    if d != p:
                        a0 ^= words[d, 0]
                        a1 ^= words[d, 1]
                        af ^= full_words[d]
                else:
                    af ^= obs_words[64 * (w - dw) + bit]
        w2[p, 0] = a0
        w2[p, 1] = a1
        wf[p] = af
    return w2, wf


@_jit()
def _find(key0: Any, key1: Any, sorted0: Any, order: Any, q1: Any) -> int:
    """The lowest mechanism of the class with hashes (key0, key1), or -1."""
    lo, hi = 0, len(sorted0)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted0[mid] < key0:
            lo = mid + 1
        else:
            hi = mid
    while lo < len(sorted0) and sorted0[lo] == key0:
        if q1[order[lo]] == key1:
            return int(order[lo])
        lo += 1
    return -1


@_jit()
def _less(a0: Any, a1: Any, b0: Any, b1: Any) -> bool:
    """Whether class a comes before class b (`weight`'s class order)."""
    return bool(a0 < b0 or (a0 == b0 and a1 < b1))


@_jit()
def _full_hash(
    j: int,
    col_ptr: Any,
    col_det: Any,
    obs_ptr: Any,
    obs_idx: Any,
    full_words: Any,
    obs_words: Any,
) -> Any:
    """The third hash of mechanism j: its detectors and its observables."""
    a = np.uint64(0)
    for k in range(col_ptr[j], col_ptr[j + 1]):
        a ^= full_words[col_det[k]]
    for k in range(obs_ptr[j], obs_ptr[j + 1]):
        a ^= obs_words[obs_idx[k]]
    return a


@_jit()
def _search_shot(
    fired: Any,
    mechs: Any,
    col_ptr: Any,
    col_det: Any,
    obs_ptr: Any,
    obs_idx: Any,
    gauge_ptr: Any,
    gauge_det: Any,
    gauge_obs_ptr: Any,
    gauge_obs: Any,
    words: Any,
    full_words: Any,
    obs_words: Any,
    max_sweeps: int,
) -> tuple[int, int, int, int, int, int, bool]:
    """
    Minimize one shot's count greedily modulo its gauge. Returns (weight,
    moves, sweeps, absorbed, rank, free, in_class).
    """
    n_det = words.shape[0]
    n_pauli = len(col_ptr) - 1
    rows, pivots, free = _echelon(
        mechs, gauge_ptr, gauge_det, gauge_obs_ptr, gauge_obs, n_det, len(obs_words)
    )
    w2, wf = _gauged_words(rows, pivots, words, full_words, obs_words)
    q0 = np.zeros(n_pauli, np.uint64)
    q1 = np.zeros(n_pauli, np.uint64)
    zero = np.uint64(0)
    for j in range(n_pauli):
        a0 = zero
        a1 = zero
        for k in range(col_ptr[j], col_ptr[j + 1]):
            d = col_det[k]
            a0 ^= w2[d, 0]
            a1 ^= w2[d, 1]
        q0[j] = a0
        q1[j] = a1
    order = np.argsort(q0, kind="mergesort")
    sorted0 = q0[order]

    # the fired classes: their two hashes and the full hash of the mechanism
    # each stands for
    cap = len(fired) + 1
    k0 = np.zeros(cap, np.uint64)
    k1 = np.zeros(cap, np.uint64)
    kf = np.zeros(cap, np.uint64)
    n = 0
    truth = zero
    absorbed = 0
    for j in fired:
        f = _full_hash(j, col_ptr, col_det, obs_ptr, obs_idx, wf, obs_words)
        truth ^= f
        if q0[j] == zero and q1[j] == zero:
            absorbed += 1
            continue
        at = -1
        for i in range(n):
            if k0[i] == q0[j] and k1[i] == q1[j]:
                at = i
                break
        if at < 0:
            k0[n], k1[n], kf[n] = q0[j], q1[j], f
            n += 1
        else:
            n -= 1
            k0[at], k1[at], kf[at] = k0[n], k1[n], kf[n]
    moves = 0
    sweeps = 0
    while sweeps < max_sweeps:
        sweeps += 1
        applied = 0
        # the roots of this sweep, in class order
        r0 = k0[:n].copy()
        r1 = k1[:n].copy()
        idx = np.argsort(r1, kind="mergesort")
        idx = idx[np.argsort(r0[idx], kind="mergesort")]
        for t in idx:
            c0, c1 = r0[t], r1[t]
            ci = -1
            for i in range(n):
                if k0[i] == c0 and k1[i] == c1:
                    ci = i
                    break
            if ci < 0:
                continue
            # the first generator holding c with another fired class: the
            # smallest sorted triple (c, b, c + b)
            found = False
            best_b = -1
            best_x = -1
            lo0 = lo1 = mi0 = mi1 = hi0 = hi1 = zero
            for bi in range(n):
                if bi == ci:
                    continue
                x0 = c0 ^ k0[bi]
                x1 = c1 ^ k1[bi]
                xm = _find(x0, x1, sorted0, order, q1)
                if xm < 0:
                    continue
                # sort the three classes
                a0, a1, b0, b1, d0, d1 = c0, c1, k0[bi], k1[bi], x0, x1
                if _less(b0, b1, a0, a1):
                    a0, a1, b0, b1 = b0, b1, a0, a1
                if _less(d0, d1, b0, b1):
                    b0, b1, d0, d1 = d0, d1, b0, b1
                if _less(b0, b1, a0, a1):
                    a0, a1, b0, b1 = b0, b1, a0, a1
                better = not found
                if found:
                    if a0 != lo0 or a1 != lo1:
                        better = _less(a0, a1, lo0, lo1)
                    elif b0 != mi0 or b1 != mi1:
                        better = _less(b0, b1, mi0, mi1)
                    else:
                        better = _less(d0, d1, hi0, hi1)
                if better:
                    found = True
                    best_b, best_x = bi, xm
                    lo0, lo1, mi0, mi1, hi0, hi1 = a0, a1, b0, b1, d0, d1
            if not found:
                continue
            x0 = c0 ^ k0[best_b]
            x1 = c1 ^ k1[best_b]
            # c and b leave (the higher slot first, so the lower stays valid)
            first, second = max(ci, best_b), min(ci, best_b)
            n -= 1
            k0[first], k1[first], kf[first] = k0[n], k1[n], kf[n]
            n -= 1
            k0[second], k1[second], kf[second] = k0[n], k1[n], kf[n]
            at = -1
            for i in range(n):
                if k0[i] == x0 and k1[i] == x1:
                    at = i
                    break
            if at < 0:
                k0[n], k1[n] = x0, x1
                kf[n] = _full_hash(
                    best_x, col_ptr, col_det, obs_ptr, obs_idx, wf, obs_words
                )
                n += 1
            else:
                n -= 1
                k0[at], k1[at], kf[at] = k0[n], k1[n], kf[n]
            applied += 1
        moves += applied
        if applied == 0:
            break
    final = zero
    for i in range(n):
        final ^= kf[i]
    return n, moves, sweeps, absorbed, len(pivots), free, final == truth


@_jit(parallel=True)
def _search_batch(
    fired_ptr: Any,
    fired_idx: Any,
    mech_ptr: Any,
    mech_idx: Any,
    col_ptr: Any,
    col_det: Any,
    obs_ptr: Any,
    obs_idx: Any,
    gauge_ptr: Any,
    gauge_det: Any,
    gauge_obs_ptr: Any,
    gauge_obs: Any,
    words: Any,
    full_words: Any,
    obs_words: Any,
    max_sweeps: int,
) -> Any:
    """Search every shot: int64 `[n, 7]`, `_search_shot`'s values per shot."""
    n = len(fired_ptr) - 1
    out = np.zeros((n, 7), np.int64)
    for i in numba.prange(n):
        w, m, s, a, r, f, ok = _search_shot(
            fired_idx[fired_ptr[i] : fired_ptr[i + 1]],
            mech_idx[mech_ptr[i] : mech_ptr[i + 1]],
            col_ptr,
            col_det,
            obs_ptr,
            obs_idx,
            gauge_ptr,
            gauge_det,
            gauge_obs_ptr,
            gauge_obs,
            words,
            full_words,
            obs_words,
            max_sweeps,
        )
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = w, m, s, a
        out[i, 4], out[i, 5], out[i, 6] = r, f, ok
    return out


@dataclasses.dataclass
class LossWeights:
    """
    The search's result per shot.

    Attributes:
        weight: int64 `[n]` the greedy w(d | losses).
        moves: int64 `[n]` the moves applied.
        absorbed: int64 `[n]` the drawn Pauli mechanisms that lie in the
            shot's gauge (they cost nothing).
        rank: int64 `[n]` the dimension of the shot's gauge on the detectors.
        free: int64 `[n]` gauge elements that flip an observable and no
            detector (an observable no decoder can know).
        in_class: bool `[n]` the final pattern has the true error's
            observables up to the gauge.

    """

    weight: Ints
    moves: Ints
    absorbed: Ints
    rank: Ints
    free: Ints
    in_class: npt.NDArray[np.bool_]


def greedy_weight(move_set: QuotientMoveSet, errors: Any, gauge: Any) -> LossWeights:
    """
    Minimize each shot's Pauli mechanism count greedily modulo its gauge.

    Args:
        move_set: the DEM's tables (`build_quotient_move_set`).
        errors: bool `[n, n_pauli]` the drawn Pauli mechanisms, dense or
            sparse.
        gauge: bool `[n, n_loss]` the loss mechanisms each shot's losses
            open (all of them, fired or not), dense or sparse.

    Returns:
        The weights.

    """
    err = sp.csr_matrix(errors)
    err.sort_indices()
    g = sp.csr_matrix(gauge)
    g.sort_indices()
    ms = move_set
    out = _search_batch(
        err.indptr.astype(np.int64),
        err.indices.astype(np.int64),
        g.indptr.astype(np.int64),
        g.indices.astype(np.int64),
        ms.col_ptr,
        ms.col_det,
        ms.obs_ptr,
        ms.obs_idx,
        ms.gauge_ptr,
        ms.gauge_det,
        ms.gauge_obs_ptr,
        ms.gauge_obs,
        ms.words,
        ms.full_words,
        ms.obs_words,
        MAX_SWEEPS,
    )
    return LossWeights(
        out[:, 0], out[:, 1], out[:, 3], out[:, 4], out[:, 5], out[:, 6].astype(bool)
    )
