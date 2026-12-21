"""
Compute the priors of the Pauli mechanisms and loss locations, and loss LLRs.

Pauli: the disjoint component probabilities p become the independent ones q
that stim XORs: equal for a one-outcome channel; by Fourier inversion for
DEPOLARIZE1/2 and PAULI_CHANNEL_1 (coefficients lambda_s = 1 - 2 sum over P
anticommuting with s of p_P); for PAULI_CHANNEL_2, stim's approximation (a
channel's components on one mechanism summed). Then 1 - 2 p_mech =
exp(A @ log(1 - 2 q)), which reproduces stim's DEM and needs q <= 1/2.

Loss: a location's hazard is h = 1 - prod(1 - p_I) over its slots; its
first-loss prior is pi = S h, S the survival up to it along its wire; its
share is P(r_k | wire lost) = pi over its wire's sum.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.circuit_to_map.pauli import (
    KIND_CODES,
    PAULI_1Q,
    PAULI_2Q,
)
from alg_decoder.dem_tools.context import (
    BASELINE_P,
    GAUGE_P,
    KIND_BASELINE,
    KIND_GAUGE,
    KIND_STANDARD,
)

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import LossMechanisms
    from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap


def _anticommute(a: str, b: str) -> bool:
    """
    Whether the Pauli strings `a` and `b` (e.g. "XZ", "IY") anticommute.
    """
    n_differ = sum(1 for x, y in zip(a, b) if x != "I" and y != "I" and x != y)
    return n_differ % 2 == 1


def _symplectic(labels: Sequence[str]) -> npt.NDArray[np.float64]:
    """
    Return C with C[s, p] = 1 iff `labels[s]` and `labels[p]` anticommute.
    """
    return np.array(
        [[float(_anticommute(s, p)) for p in labels] for s in labels], dtype=float
    )


_C = {False: _symplectic(PAULI_1Q), True: _symplectic(PAULI_2Q)}
_C_INV = {k: np.linalg.inv(v) for k, v in _C.items()}


def _independent_rows(p: npt.NDArray[np.float64], two: bool) -> npt.NDArray[np.float64]:
    """
    Invert each row of `p` (one channel's disjoint probabilities) to
    independent component probabilities, for 1- or 2-qubit (`two`) channels.
    """
    lam = 1.0 - 2.0 * (p @ _C[two].T)
    if np.any(lam <= 0):
        raise ValueError("a Pauli channel has a non-positive Fourier coefficient")
    q = 0.5 * (1.0 - np.exp(np.log(lam) @ _C_INV[two].T))
    if np.any(q < -1e-15):
        raise ValueError("a Pauli channel is not a product of independent components")
    return cast(npt.NDArray[np.float64], np.clip(q, 0.0, None))


def pauli_priors(
    pauli: PauliMap, p: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Compute every Pauli mechanism's probability from its components'.

    Args:
        pauli: The map's `PauliMap`.
        p: float64 `[n_comp]`: the components' disjoint probabilities.

    Returns:
        float64 `[n_mech_pauli]`: every Pauli mechanism's probability, in the
        order of `pauli`.

    Raises:
        ValueError: If a channel cannot be inverted to independent components
            or one has independent probability above 1/2.

    """
    q = p.copy()
    kinds = np.repeat(pauli.ch_kind, np.diff(pauli.ch_comp_ptr))
    for code, two in (("dep1", False), ("pc1", False), ("dep2", True), ("pc2", True)):
        sel = kinds == KIND_CODES.index(code)
        if not sel.any():
            continue
        if code == "pc2":  # stim's approximation
            idx = np.flatnonzero(sel)
            chan = np.repeat(np.arange(len(pauli.ch_kind)), np.diff(pauli.ch_comp_ptr))[
                idx
            ]
            key = chan * (pauli.A.shape[0] + 1) + (pauli.comp_mech[idx] + 1)
            _, first, inv = np.unique(key, return_index=True, return_inverse=True)
            q[idx] = 0.0
            q[idx[first]] = np.bincount(inv, weights=p[idx])
            continue
        q[sel] = _independent_rows(p[sel].reshape(-1, 15 if two else 3), two).ravel()
    if np.any(q > 0.5):
        k = int(np.flatnonzero(q > 0.5)[0])
        raise ValueError(
            f"Pauli component {k} has independent probability {q[k]} > 1/2: the "
            "priors XOR components in the log domain, log(1 - 2q), which needs "
            "q <= 1/2 (noise above 1/2 is not meaningful to decode)"
        )
    # q = 1/2 gives log(0) = -inf, which is exact: the mechanism is a coin
    with np.errstate(divide="ignore"):
        log_factor = np.log1p(-2.0 * q)
    return cast(npt.NDArray[np.float64], 0.5 * (1.0 - np.exp(pauli.A @ log_factor)))


class LocationPriors(NamedTuple):
    """
    Per location: its hazard, first-loss prior and wire share.

    Attributes:
        hazard: float64 `[n_loc]`: h = 1 - prod(1 - p_I) over its slots.
        prior: float32 `[n_loc]`: pi = S h, S the survival up to it.
        share: float64 `[n_loc]`: P(r_k | wire lost) = pi / its wire's sum.

    """

    hazard: npt.NDArray[np.float64]
    prior: npt.NDArray[np.float32]
    share: npt.NDArray[np.float64]


def location_priors(
    locations: Locations, p_I: npt.NDArray[np.float64]
) -> LocationPriors:
    """
    Compute the `LocationPriors` at the `I_ERROR` probabilities `p_I`.

    The hazard accumulates the slots in circuit order, h <- h + (1 - h) p.

    Args:
        locations: The map's `Locations`.
        p_I: float64 `[n_slot]`: per `I_ERROR` target, its loss probability.

    Returns:
        Per location, its hazard, first-loss prior and wire share.

    """
    n = len(locations.loc_meas)
    hazard = np.zeros(n)
    for target, loc in enumerate(locations.target_loc):
        if loc >= 0:  # heralded slots, in circuit order
            hazard[loc] = hazard[loc] + (1.0 - hazard[loc]) * p_I[target]

    # summed in float64, then kept as float32
    prior: npt.NDArray[Any] = np.zeros(n)
    survive, wire = 1.0, None
    for loc in range(n):  # a wire's locations are contiguous, in time order
        if locations.loc_meas[loc] != wire:
            survive, wire = 1.0, locations.loc_meas[loc]
        prior[loc] = survive * hazard[loc]
        survive = survive * (1.0 - hazard[loc])
    prior = prior.astype(np.float32)
    return LocationPriors(hazard, prior, shares(locations, prior))


def shares(
    locations: Locations, prior: npt.NDArray[np.floating[Any]]
) -> npt.NDArray[np.float64]:
    """
    Compute each location's share of its wire's loss.

    Args:
        locations: The map's `Locations`; a wire's locations are contiguous.
        prior: `[n_loc]`: per location, its first-loss prior.

    Returns:
        float64 `[n_loc]`: per location, P(r_k | wire lost): its prior over the
        sum of its wire's (0 on a wire of zero prior).

    """
    pri = prior.astype(np.float64)
    n = len(pri)
    share = np.zeros(n)
    lo = 0
    while lo < n:  # one wire: locations `[lo, hi)`
        hi = lo
        while hi < n and locations.loc_meas[hi] == locations.loc_meas[lo]:
            hi += 1
        total = 0.0
        for loc in range(lo, hi):
            total += pri[loc]
        if total > 0:
            for loc in range(lo, hi):
                share[loc] = pri[loc] / total
        lo = hi
    return share


def cond_llr(
    loss_mechs: LossMechanisms, share: npt.NDArray[np.float64]
) -> npt.NDArray[np.float32]:
    """
    Compute the loss mechanisms' static LLRs.

    Each mechanism's probability is `sum_k P(r_k | wire lost) p_{e,k}`; the
    terms are exclusive branches of one wire, so they add.

    Args:
        loss_mechs: The map's `LossMechanisms`.
        share: float64 `[n_loc]`: P(r_k | wire lost) per location.

    Returns:
        float32 `[n_mech_loss]`: their LLRs (`llr`).

    """
    p = np.zeros(loss_mechs.H_loss.shape[1])
    for loc in range(len(loss_mechs.loc_mech_start)):
        for e in range(loss_mechs.loc_mech_start[loc], loss_mechs.loc_mech_end[loc]):
            p[loss_mechs.mech_of_edge[e]] += share[loc] * loss_mechs.edge_probs[e]
    return llr(p)


def llr(p: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """
    Convert probabilities to the kernels' float32 LLRs, `log((1 - p) / p)`.

    p is rounded to float32 and clipped to `[1e-7, 1 - 1e-7]`, so p = 1/2 has
    LLR exactly 0 and no real prior reads as frozen. The log is taken in
    float64 and rounded once, because float32 `log` can differ in its last bit
    between CPUs.

    Args:
        p: `[n]`: the probabilities.

    Returns:
        float32 `[n]`: the LLRs.

    """
    p32 = np.clip(np.asarray(p, np.float32), 1e-7, 1 - 1e-7)
    p64 = p32.astype(np.float64)
    return cast(npt.NDArray[np.float32], np.log((1.0 - p64) / p64).astype(np.float32))


def loss_mech_kinds(loss_mechs: LossMechanisms) -> npt.NDArray[np.int8]:
    """
    Classify the loss mechanisms by kind.

    Args:
        loss_mechs: The map's `LossMechanisms`.

    Returns:
        int8 `[n_mech_loss]`: per loss mechanism, `KIND_GAUGE` if every edge
        has p = 1/2, `KIND_BASELINE` if every edge has p = 1, `KIND_STANDARD`
        otherwise. A mechanism with no edge is standard.

    """
    n = loss_mechs.H_loss.shape[1]
    probs: list[list[float]] = [
        [] for _ in range(n)
    ]  # per mechanism, its edges' probabilities
    for e in range(len(loss_mechs.mech_of_edge)):
        probs[loss_mechs.mech_of_edge[e]].append(float(loss_mechs.edge_probs[e]))
    kind = np.full(n, KIND_STANDARD, np.int8)
    for col in range(n):
        if probs[col] and all(p == GAUGE_P for p in probs[col]):
            kind[col] = KIND_GAUGE
        elif probs[col] and all(p == BASELINE_P for p in probs[col]):
            kind[col] = KIND_BASELINE
    return kind
