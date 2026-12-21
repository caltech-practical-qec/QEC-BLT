"""
The weight w(d) of a shot, and the study's design on it (Pauli errors only).

w(d) = min{|e| : H e = d} is bounded from above by a greedy search from the
drawn mechanisms over classes of identical columns of H. Order 1 toggles a
weight-3 generator (three classes whose detectors cancel); order 2 toggles two
generators sharing a class, and runs only when an order-1 sweep applies nothing.
A move must lower the count. The search reads detectors only;
`check_moves_keep_observables` checks that it cannot change the logical class.

The design: bins of `BIN` weights, each drawn at the rate whose mean w(d) is its
center (`rate`) and decoded in rounds of one shot per weight (`draw_rounds`),
with a stopping rule on a decoder's failures (`stop_rounds`). Needs numba.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import numba
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import stim

CODE = "gross_144_12_12"
ROUNDS = 12
BASES = ("Z", "X")
#: Weights `W_LOW..W_HIGH - 1` in bins of `BIN`.
W_LOW, W_HIGH, BIN = 20, 100, 5
#: A bin stops at the first round with at least `MIN_SHOTS` shots and at least
#: `MIN_FAILURES` failed shots (`stop_rounds`).
MIN_FAILURES, MIN_SHOTS = 5, 10_000
CONFIDENCE = 0.95
#: Shots per sampler call (it sets which shots a seed gives), and the sampler
#: calls allowed per bin.
CHUNK_SHOTS = 20_000
MAX_DRAWS = 200
#: A bin's sampler is seeded `SEED + lo`.
SEED = 20261120
#: Mean greedy w(d) of 1e5 shots of the Z memory at each p: `rate`'s fit.
MEAN_WEIGHT = {1e-3: 16.48, 2e-3: 32.68, 3e-3: 48.59, 4e-3: 64.27, 5e-3: 79.71}
#: The search's sweep limit and the seed of its column hashes.
MAX_SWEEPS = 64
HASH_SEED = 12345
#: The study's run data, relative to the repository root.
ROOT = Path("runs/shot_weight")

Bits = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]
F = TypeVar("F", bound=Callable[..., Any])


def _jit(**options: Any) -> Callable[[F], F]:
    """`numba.njit(cache=True, **options)` as a typed decorator."""
    return cast(Callable[[F], F], numba.njit(cache=True, **options))


# ----------------------------------------------------------- the circuit -


def noise(p: float) -> dict[str, float]:
    """Give the noise at rate `p`: every Pauli rate p, idle p/10, no loss."""
    return {
        "p_reset": p, "p_meas": p, "p_data_meas": p,
        "p_dep_single": p, "p_dep_two": p, "p_dep_idle": p / 10,
    }  # fmt: skip


def experiment(basis: str, p: float) -> Any:
    """
    Build QEC-Atom's full-shot context of the memory at rate `p`.

    Args:
        basis: the memory, "Z" or "X".
        p: the physical error rate.

    Returns:
        The `qec_atom.experiment.FullShotContext`; its `circuit` is the noisy
        standard memory.

    """
    import qec_atom
    from qec_atom.codes import CSSCode
    from qec_atom.experiment import (
        AtomicNoiseParams,
        MemoryCircuitParams,
        build_full_shot_context,
    )

    codes = Path(qec_atom.__file__).resolve().parents[2] / "data" / "codes"
    return build_full_shot_context(
        CSSCode.load(codes / f"{CODE}.npz"),
        MemoryCircuitParams(
            memory_basis=cast(Literal["X", "Z"], basis), num_rounds=ROUNDS
        ),
        AtomicNoiseParams(**noise(p)),
    )


def noisy_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Give the undecomposed detector error model of a noisy circuit."""
    return circuit.detector_error_model(decompose_errors=False, flatten_loops=True)


def dem_check_matrix(dem: stim.DetectorErrorModel) -> sp.csc_matrix:
    """
    Give H of a detector error model.

    Args:
        dem: the model.

    Returns:
        uint8 CSC `[n_det, n_mech]`, one column per error instruction in the
        model's order.

    """
    rows: list[int] = []
    cols: list[int] = []
    num_mech = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                rows.append(target.val)
                cols.append(num_mech)
        num_mech += 1
    data = np.ones(len(rows), dtype=np.uint8)
    return sp.csc_matrix((data, (rows, cols)), shape=(dem.num_detectors, num_mech))


def dem_probabilities(dem: stim.DetectorErrorModel) -> npt.NDArray[np.float64]:
    """Give each error instruction's probability, in the model's order."""
    return np.array(
        [i.args_copy()[0] for i in dem.flattened() if i.type == "error"],
        dtype=np.float64,
    )


# ------------------------------------------------------------ the search -


@dataclasses.dataclass(frozen=True)
class WeightMoveSet:
    """
    Classes of identical columns of H and the weight-3 generators over them.

    Attributes:
        class_of: int64 `[n_mech]` each mechanism's class.
        num_classes: the number of classes.
        generators: int64 `[n_gen, 3]` the generators' classes, sorted.
        class_gen_indptr, class_gen_indices: CSR, the generators holding a
            class.
        class_hash: uint64 `[n_class, 2]` each class's two column hashes.
        detector_words: uint64 `[n_det, 2]` each detector's two random words.

    """

    class_of: Ints
    num_classes: int
    generators: Ints
    class_gen_indptr: Ints
    class_gen_indices: Ints
    class_hash: npt.NDArray[np.uint64]
    detector_words: npt.NDArray[np.uint64]


def _detector_words(num_detectors: int, seed: int) -> npt.NDArray[np.uint64]:
    """The random 64-bit word of every detector."""
    return np.random.default_rng(seed).integers(
        0, 2**63, num_detectors, dtype=np.uint64
    )


def _column_hashes(check: sp.csc_matrix, seed: int) -> npt.NDArray[np.uint64]:
    """A GF(2)-linear 64-bit hash of every column: the XOR of its detectors' words."""
    words = _detector_words(check.shape[0], seed)
    out = np.zeros(check.shape[1], dtype=np.uint64)
    lengths = np.diff(check.indptr)
    nonempty = lengths > 0
    reduced = np.bitwise_xor.reduceat(words[check.indices], check.indptr[:-1][nonempty])
    out[nonempty] = reduced
    return out


def build_move_set(check: sp.csc_matrix) -> WeightMoveSet:
    """
    Group identical columns into classes and enumerate the weight-3 generators.

    Two independent 64-bit linear hashes identify columns and sums of columns;
    a triple is a generator when `h(a) ^ h(b) ^ h(c) = 0` for both. Every
    generator has a pair of classes that share a detector, so all such pairs
    are hashed and the third class is looked up.

    Args:
        check: H, `[n_det, n_mech]` (`dem_check_matrix`).

    Returns:
        The move set.

    """
    check = sp.csc_matrix(check)
    check.sort_indices()
    hashes = np.stack([_column_hashes(check, HASH_SEED + i) for i in range(2)], axis=1)
    keys, first, class_of = np.unique(
        hashes, axis=0, return_index=True, return_inverse=True
    )
    class_of = class_of.ravel().astype(np.int64)
    num_classes = len(keys)
    class_check = sp.csr_matrix(check[:, first], dtype=np.uint8)
    rows = [
        class_check.indices[class_check.indptr[r] : class_check.indptr[r + 1]]
        for r in range(check.shape[0])
    ]
    pairs = [np.triu_indices(len(r), 1) for r in rows]
    left = np.concatenate([r[i] for r, (i, _) in zip(rows, pairs, strict=True)])
    right = np.concatenate([r[j] for r, (_, j) in zip(rows, pairs, strict=True)])
    left, right = left.astype(np.int64), right.astype(np.int64)
    target = keys[left] ^ keys[right]
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    pos = np.searchsorted(sorted_keys[:, 0], target[:, 0])
    pos = np.minimum(pos, num_classes - 1)
    found = np.zeros(len(target), dtype=bool)
    third = np.full(len(target), -1, dtype=np.int64)
    # Scan forward over equal first words so that a first-word collision
    # cannot hide a match.
    while True:
        at = np.minimum(pos, num_classes - 1)
        valid = (~found) & (pos < num_classes) & (sorted_keys[at, 0] == target[:, 0])
        if not valid.any():
            break
        match = valid & (sorted_keys[pos, 1] == target[:, 1])
        third[match] = order[pos[match]]
        found |= match
        pos = np.where(valid & ~match, pos + 1, num_classes)
    keep = found & (third != left) & (third != right)
    triples = np.sort(np.stack([left[keep], right[keep], third[keep]], axis=1), axis=1)
    generators = np.unique(triples, axis=0)
    flat = generators.ravel()
    gen_ids = np.repeat(np.arange(len(generators)), 3)
    by_class = np.argsort(flat, kind="stable")
    counts = np.zeros(num_classes + 1, dtype=np.int64)
    np.add.at(counts, flat + 1, 1)
    indptr = np.cumsum(counts)
    words = np.stack(
        [_detector_words(check.shape[0], HASH_SEED + i) for i in range(2)], axis=1
    )
    return WeightMoveSet(
        class_of,
        num_classes,
        generators,
        indptr,
        gen_ids[by_class],
        np.ascontiguousarray(keys),
        words,
    )


@_jit()
def _try_order1(occ: Any, c: int, gens: Any, gptr: Any, gidx: Any) -> bool:
    """Apply the first generator holding class c with at least two occupied classes."""
    for k in range(gptr[c], gptr[c + 1]):
        g = gidx[k]
        if occ[gens[g, 0]] + occ[gens[g, 1]] + occ[gens[g, 2]] >= 2:
            for t in range(3):
                occ[gens[g, t]] ^= 1
            return True
    return False


@_jit()
def _try_order2(occ: Any, c: int, gens: Any, gptr: Any, gidx: Any) -> bool:
    """Apply the first pair (g, h) that gains: g holds c, h shares a class with g."""
    for k in range(gptr[c], gptr[c + 1]):
        g = gidx[k]
        for i in range(3):
            s = gens[g, i]
            for k2 in range(gptr[s], gptr[s + 1]):
                h = gidx[k2]
                if h == g:
                    continue
                occ_sd = 0
                n_sd = 0
                for t in range(3):
                    u = gens[g, t]
                    if u != gens[h, 0] and u != gens[h, 1] and u != gens[h, 2]:
                        occ_sd += occ[u]
                        n_sd += 1
                    v = gens[h, t]
                    if v != gens[g, 0] and v != gens[g, 1] and v != gens[g, 2]:
                        occ_sd += occ[v]
                        n_sd += 1
                if 2 * occ_sd > n_sd:
                    for t in range(3):
                        occ[gens[g, t]] ^= 1
                        occ[gens[h, t]] ^= 1
                    return True
    return False


@_jit()
def _search_shot(
    fired: Any,
    class_of: Any,
    gens: Any,
    gptr: Any,
    gidx: Any,
    occ: Any,
    max_sweeps: int,
) -> tuple[int, int, int]:
    """
    Minimize one shot's count greedily. `occ` is a zeroed scratch of one byte
    per class and holds the final occupancy on return. Returns (weight, moves,
    sweeps).
    """
    for m in fired:
        occ[class_of[m]] ^= 1
    moves = 0
    sweeps = 0
    order = 1
    while sweeps < max_sweeps:
        sweeps += 1
        applied = 0
        for c in np.nonzero(occ)[0]:
            if occ[c] == 0:
                continue
            if order == 1:
                hit = _try_order1(occ, c, gens, gptr, gidx)
            else:
                hit = _try_order2(occ, c, gens, gptr, gidx)
            if hit:
                applied += 1
        moves += applied
        if applied > 0:
            order = 1
        elif order == 1:
            order = 2
        else:
            break
    return int(occ.sum()), moves, sweeps


@_jit(parallel=True)
def _search_batch(
    fired_indptr: Any,
    fired_idx: Any,
    class_of: Any,
    num_classes: int,
    gens: Any,
    gptr: Any,
    gidx: Any,
    class_hash: Any,
    max_sweeps: int,
) -> tuple[Any, Any, Any, Any]:
    """Search every shot; also return the hash of each final pattern's detectors."""
    n = len(fired_indptr) - 1
    weight = np.zeros(n, np.int64)
    moves = np.zeros(n, np.int64)
    sweeps = np.zeros(n, np.int64)
    final_hash = np.zeros((n, 2), np.uint64)
    for i in numba.prange(n):
        occ = np.zeros(num_classes, np.uint8)
        w, m, s = _search_shot(
            fired_idx[fired_indptr[i] : fired_indptr[i + 1]],
            class_of,
            gens,
            gptr,
            gidx,
            occ,
            max_sweeps,
        )
        for c in np.nonzero(occ)[0]:
            final_hash[i, 0] ^= class_hash[c, 0]
            final_hash[i, 1] ^= class_hash[c, 1]
        weight[i] = w
        moves[i] = m
        sweeps[i] = s
    return weight, moves, sweeps, final_hash


def greedy_weight(
    move_set: WeightMoveSet, errors: Any, det: Any
) -> tuple[Ints, Ints, Ints]:
    """
    Minimize the mechanism count of each shot's drawn errors greedily.

    Args:
        move_set: the DEM's move set (`build_move_set`).
        errors: bool `[n, n_mech]` the drawn mechanisms, dense or sparse.
        det: bool `[n, n_det]` the shots' detector values.

    Returns:
        `(weight, moves, sweeps)` per shot.

    Raises:
        RuntimeError: If a final pattern's detector values differ from `det`
            (by a 128-bit linear hash).

    """
    csr = sp.csr_matrix(errors)
    weight, moves, sweeps, final_hash = _search_batch(
        csr.indptr.astype(np.int64),
        csr.indices.astype(np.int64),
        move_set.class_of,
        move_set.num_classes,
        move_set.generators,
        move_set.class_gen_indptr,
        move_set.class_gen_indices,
        move_set.class_hash,
        MAX_SWEEPS,
    )
    det_csr = sp.csr_matrix(det)
    for j in range(2):
        words = move_set.detector_words[det_csr.indices, j]
        expect = np.zeros(det_csr.shape[0], np.uint64)
        nonempty = np.diff(det_csr.indptr) > 0
        expect[nonempty] = np.bitwise_xor.reduceat(words, det_csr.indptr[:-1][nonempty])
        if (expect != final_hash[:, j]).any():
            raise RuntimeError("a searched pattern changed the detector values")
    return weight, moves, sweeps


def check_moves_keep_observables(
    dem: stim.DetectorErrorModel, move_set: WeightMoveSet
) -> None:
    """
    Raise unless every move of the greedy search keeps the observables.

    The search never reads the observables, so its pattern stays in the true
    error's logical class only if (1) the mechanisms of a class flip the same
    observables and (2) each generator's three classes flip none between them.

    Args:
        dem: the model the move set was built from.
        move_set: its move set.

    Raises:
        ValueError: With the number of classes and generators that break it.

    """
    rows: list[int] = []
    cols: list[int] = []
    n = 0
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        for t in ins.targets_copy():
            if t.is_logical_observable_id():
                rows.append(n)
                cols.append(t.val)
        n += 1
    obs = np.zeros((n, dem.num_observables), dtype=bool)
    obs[rows, cols] = True
    class_of = np.asarray(move_set.class_of, dtype=np.int64)
    if class_of.shape[0] != n:
        raise ValueError(
            f"the move set has {class_of.shape[0]} mechanisms, the DEM {n}"
        )
    first = np.zeros(int(move_set.num_classes), dtype=np.int64)
    first[class_of[::-1]] = np.arange(n)[::-1]  # a class's first mechanism
    mixed = np.unique(class_of[(obs != obs[first[class_of]]).any(1)]).size
    g = np.asarray(move_set.generators, dtype=np.int64)
    flips = int(
        (obs[first[g[:, 0]]] ^ obs[first[g[:, 1]]] ^ obs[first[g[:, 2]]]).any(1).sum()
    )
    if mixed or flips:
        raise ValueError(
            f"the greedy search can change the logical class: {mixed} of "
            f"{move_set.num_classes} classes mix observable flips, {flips} of "
            f"{len(g)} generators flip an observable"
        )


# ------------------------------------------------------------ the design -


def bins() -> list[int]:
    """Give the bins' lowest weights."""
    return list(range(W_LOW, W_HIGH, BIN))


#: The linear fit of p against the mean weight (`np.polyfit` of MEAN_WEIGHT,
#: degree 1), written out: the fit's last bit depends on the BLAS, and the rate
#: sets the circuit, so every machine must use the same values.
SLOPE, INTERCEPT = 6.326556841749523e-05, -5.863717071222448e-05


def bin_rate(center: float) -> float:
    """Give the p whose mean w(d) is `center`, from the linear fit."""
    return float(SLOPE * center + INTERCEPT)


def rate(lo: int) -> float:
    """Give the physical error rate of the bin starting at weight `lo`."""
    return bin_rate(lo + (BIN - 1) / 2)


def tag(basis: str, lo: int) -> str:
    """Name the bin starting at weight `lo` of memory `basis`: its rate's point."""
    return f"gross144_{basis.lower()}_r{ROUNDS}_standard_dep{rate(lo):g}"


def negative_binomial_interval(failures: int, shots: int) -> tuple[float, float]:
    """
    Give the exact interval of a rate sampled until `failures` failures.

    Args:
        failures: the failures the sampling ran to.
        shots: the shot at which the last of them came.

    Returns:
        `(low, high)` at `CONFIDENCE`.

    """
    from scipy.stats import beta

    alpha = 1 - CONFIDENCE
    low = beta.ppf(alpha / 2, failures, shots - failures + 1)
    high = beta.ppf(1 - alpha / 2, failures, shots - failures)
    return float(low), float(high)


def binomial_interval(failures: int, shots: int) -> tuple[float, float]:
    """
    Give the Clopper-Pearson interval of `failures` out of `shots`.

    Args:
        failures: the failed shots.
        shots: the shots, a number fixed in advance.

    Returns:
        `(low, high)` at `CONFIDENCE`.

    """
    from scipy.stats import beta

    alpha = 1 - CONFIDENCE
    low = 0.0 if failures == 0 else beta.ppf(alpha / 2, failures, shots - failures + 1)
    high = (
        1.0
        if failures == shots
        else beta.ppf(1 - alpha / 2, failures + 1, shots - failures)
    )
    return float(low), float(high)


def interval(failures: int, shots: int, stop: str | None) -> tuple[float, float]:
    """
    Give the 95% interval of a bin's rate.

    Args:
        failures: its failed shots.
        shots: its shots.
        stop: how the bin stopped (`stop_rounds`): "failures" takes the
            negative-binomial interval, anything else the binomial one.

    Returns:
        `(low, high)`.

    """
    if stop == "failures" and failures > 0:
        return negative_binomial_interval(failures, shots)
    return binomial_interval(failures, shots)


@dataclasses.dataclass
class Rounds:
    """
    A bin's first rounds, round-major and weight-minor.

    Attributes:
        det, obs: bool `[rounds * BIN, ...]` the shots (FLIP).
        pauli: bool CSR `[rounds * BIN, n_mech]` the drawn mechanisms.
        weight: int `[rounds * BIN]` each shot's greedy w(d).
        drawn: int `[rounds * BIN]` its number of drawn mechanisms.
        draws: sampler calls made.

    """

    det: Bits
    obs: Bits
    pauli: sp.csr_matrix
    weight: Ints
    drawn: Ints
    draws: int


def round_order(rounds: int, width: int) -> Ints:
    """
    Give the rows of a weight-major stack (`rounds` shots of each weight in
    turn) in round-major, weight-minor order.
    """
    order: Ints = (
        np.arange(width)[None, :] * rounds + np.arange(rounds)[:, None]
    ).ravel()
    return order


def round_ranges(start: int, stop: int, step: int | None) -> list[tuple[int, int]]:
    """
    Cut the rounds `[start, stop)` every `step` rounds.

    Args:
        start: the first round.
        stop: one past the last.
        step: rounds a range (the last range takes the rest); None: one range.

    Returns:
        The ranges.

    Raises:
        ValueError: If the rounds are not a range or `step` is below 1.

    """
    if not 0 <= start < stop:
        raise ValueError(f"rounds {start} to {stop} are not a range")
    if step is None:
        return [(start, stop)]
    if step < 1:
        raise ValueError(f"a shard of {step} rounds")
    return [(s, min(s + step, stop)) for s in range(start, stop, step)]


def draw_rounds(
    dem: stim.DetectorErrorModel,
    move_set: WeightMoveSet,
    lo: int,
    seed: int,
    rounds: int,
) -> Rounds:
    """
    Draw the first `rounds` rounds of the bin starting at weight `lo`: the
    r-th round holds the r-th drawn shot of each of the bin's weights.

    Args:
        dem: the bin's detector error model (`noisy_dem` at its rate).
        move_set: `build_move_set` of the DEM's check matrix.
        lo: the bin's lowest weight.
        seed: the sampler's seed (`SEED + lo` for the study's shots).
        rounds: rounds to return.

    Returns:
        The rounds.

    Raises:
        RuntimeError: If `MAX_DRAWS` sampler calls do not fill them.

    """
    sampler = dem.compile_sampler(seed=seed)
    weights = list(range(lo, lo + BIN))
    q: dict[int, dict[str, list[Any]]] = {
        w: {"det": [], "obs": [], "err": [], "drawn": []} for w in weights
    }
    have = dict.fromkeys(weights, 0)
    draws = 0
    while min(have.values()) < rounds:
        if draws == MAX_DRAWS:
            raise RuntimeError(
                f"bin {lo}: {min(have.values())} of {rounds} rounds after {draws} draws"
            )
        det, obs, err = sampler.sample(CHUNK_SHOTS, return_errors=True)
        det, obs, err = (np.asarray(a, dtype=bool) for a in (det, obs, err))
        draws += 1
        w, _, _ = greedy_weight(move_set, err, det)
        drawn = err.sum(1)
        for weight in weights:
            keep = w == weight
            q[weight]["det"].append(det[keep])
            q[weight]["obs"].append(obs[keep])
            q[weight]["err"].append(sp.csr_matrix(err[keep]))
            q[weight]["drawn"].append(drawn[keep])
            have[weight] += int(keep.sum())
    order = round_order(rounds, BIN)

    def stack(key: str) -> npt.NDArray[Any]:
        parts = [np.concatenate(q[w][key])[:rounds] for w in weights]
        rows: npt.NDArray[Any] = np.concatenate(parts)[order]
        return rows

    pauli = sp.vstack([sp.vstack(q[w]["err"]).tocsr()[:rounds] for w in weights])
    return Rounds(
        det=stack("det"),
        obs=stack("obs"),
        pauli=pauli.tocsr()[order],
        weight=np.tile(np.asarray(weights, dtype=np.int64), rounds),
        drawn=stack("drawn").astype(np.int64),
        draws=draws,
    )


def stop_rounds(fail: npt.ArrayLike) -> tuple[int, str | None]:
    """
    Apply the stopping rule to a decoder's failures in row order: a bin stops
    at the first round with at least `MIN_SHOTS` shots and at least
    `MIN_FAILURES` failed shots.

    Args:
        fail: bool `[rounds * BIN]` the decoder's failures (`Rounds` order).

    Returns:
        The rounds counted and the condition met last: "shots" (binomial
        interval), "failures" (the bin ran to its `MIN_FAILURES`-th failure:
        negative-binomial interval), or None when the rows end before both hold.

    """
    per_round = np.asarray(fail, dtype=bool).reshape(-1, BIN).sum(1)
    total = np.cumsum(per_round)
    min_rounds = MIN_SHOTS // BIN
    if len(per_round) < min_rounds:
        return len(per_round), None
    if total[min_rounds - 1] >= MIN_FAILURES:
        return min_rounds, "shots"
    hit = np.flatnonzero(total >= MIN_FAILURES)
    if hit.size:
        return int(hit[0]) + 1, "failures"
    return len(per_round), None
