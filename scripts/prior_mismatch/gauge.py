"""
Mechanism lists compared modulo a gauge span.

A mechanism is `(signature, probability)`: the signature a Python int with one
bit per detector, the observables as further detectors after them. A lost
atom leaves fair coins on sets of detectors (gauge mechanisms, p = 1/2); every
shot carries a uniformly random element of their span, so two signatures one
gauge element apart are the same event. Signatures are therefore reduced
modulo the span, and Pauli mechanisms sharing a reduced signature merge as
independent events (XOR).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import stim

#: A gauge mechanism's probability.
GAUGE_P = 0.5

Mechanism = tuple[int, float]


def mechanisms(circuit: stim.Circuit) -> list[Mechanism]:
    """
    Read a circuit's DEM as `(signature, probability)` per mechanism.

    Observables must already be detectors. stim does not merge equal
    signatures across different tags (`merge` combines them).

    Args:
        circuit: the circuit, gauge detectors allowed.

    Returns:
        One entry per DEM error, in the DEM's order.

    Raises:
        ValueError: If an error has a target that is not a detector.

    """
    dem = circuit.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    ).flattened()
    out = []
    for ins in dem:
        if ins.type != "error":
            continue
        sig = 0
        for t in ins.targets_copy():
            if not t.is_relative_detector_id():
                raise ValueError(f"unexpected DEM target {t!r}")
            sig |= 1 << t.val
        out.append((sig, ins.args_copy()[0]))
    return out


def gauge_of(mechs: Iterable[Mechanism]) -> list[int]:
    """The signatures of the gauge mechanisms (p = 1/2) of `mechs`."""
    return [s for s, p in mechs if p == GAUGE_P]


class GaugeSpan:
    """
    A GF(2) span in reduced row-echelon form (leading bit -> vector).

    Fully reduced: no basis vector has a bit at another's lead, so the form is
    unique per span (equal spans compare equal) and `reduce` gives every member
    of a coset the same representative.
    """

    def __init__(self, vectors: Iterable[int] = ()) -> None:
        self.basis: dict[int, int] = {}
        self.lead_mask = 0
        for v in vectors:
            self.add(v)

    @property
    def rank(self) -> int:
        """The span's dimension."""
        return len(self.basis)

    def reduce(self, v: int) -> int:
        """The canonical representative of `v + span`."""
        hits = v & self.lead_mask
        while hits:
            lead = hits.bit_length() - 1
            v ^= self.basis[lead]
            hits ^= 1 << lead
        return v

    def add(self, v: int) -> bool:
        """Extend the span by `v`; False if it was already in it."""
        v = self.reduce(v)
        if not v:
            return False
        lead = v.bit_length() - 1
        for k, b in self.basis.items():
            if b >> lead & 1:
                self.basis[k] = b ^ v
        self.basis[lead] = v
        self.lead_mask |= 1 << lead
        return True

    def __contains__(self, v: int) -> bool:
        return self.reduce(v) == 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GaugeSpan) and self.basis == other.basis

    __hash__ = None  # type: ignore[assignment]  # mutable


def xor_p(p: float, q: float) -> float:
    """P(exactly one of two independent events): they cancel when both fire."""
    return p + q - 2 * p * q


def merge(
    mechs: Iterable[Mechanism], span: GaugeSpan
) -> tuple[dict[int, float], float]:
    """
    Merge Pauli mechanisms by reduced signature.

    Args:
        mechs: the mechanisms; gauge ones (p = 1/2) are skipped.
        span: the gauge span to reduce modulo.

    Returns:
        Reduced signature -> XOR-combined probability, and the combined
        probability of the mechanisms that reduce to nothing (they lie in the
        gauge's span).

    Raises:
        ValueError: If a mechanism has p > 1/2.

    """
    out: dict[int, float] = {}
    in_span = 0.0
    for sig, p in mechs:
        if p == GAUGE_P:
            continue
        if p > GAUGE_P:
            raise ValueError(f"mechanism with p = {p} > 0.5")
        r = span.reduce(sig)
        if r:
            out[r] = xor_p(out.get(r, 0.0), p)
        else:
            in_span = xor_p(in_span, p)
    return out, in_span


def logit(p: float) -> float:
    """The log-odds `log(p / (1 - p))`, minus infinity at 0."""
    return math.log(p / (1 - p)) if p > 0 else -math.inf


@dataclass
class Shift:
    """
    The exact model against ours, class by class, after reduction and merging.

    Attributes:
        gauge_rank: the rank of the span both were reduced by.
        n_truth: the exact model's classes.
        n_ours: our model's classes.
        new: classes only the exact model has -> its probability.
        vanished: classes only ours has (phantoms) -> our probability.
        changed: classes both have at different log-odds -> (ours, exact).
        in_span: the probability of each side's mechanisms in the gauge's span,
            (ours, exact).

    """

    gauge_rank: int
    n_truth: int
    n_ours: int
    new: dict[int, float]
    vanished: dict[int, float]
    changed: dict[int, tuple[float, float]]
    in_span: tuple[float, float]


def diff(
    truth: tuple[dict[int, float], float],
    ours: tuple[dict[int, float], float],
    rank: int,
    tol: float = 1e-9,
) -> Shift:
    """
    Diff two merged mechanism lists (`merge`), reduced by the same span.

    Args:
        truth: the exact model's classes and the probability in the span.
        ours: our model's.
        rank: the rank of the span both were reduced by.
        tol: a shared class counts as changed when its log-odds differ by
            more than this.

    Returns:
        The `Shift`.

    """
    (t, t_in), (s, s_in) = truth, ours
    changed = {}
    for sig in t.keys() & s.keys():
        if abs(logit(t[sig]) - logit(s[sig])) > tol:
            changed[sig] = (s[sig], t[sig])
    return Shift(
        gauge_rank=rank,
        n_truth=len(t),
        n_ours=len(s),
        new={sig: t[sig] for sig in t.keys() - s.keys()},
        vanished={sig: s[sig] for sig in s.keys() - t.keys()},
        changed=changed,
        in_span=(s_in, t_in),
    )


def compare(
    truth: Iterable[Mechanism],
    ours: Iterable[Mechanism],
    span: GaugeSpan,
    tol: float = 1e-9,
) -> Shift:
    """
    Reduce both mechanism lists modulo `span`, merge, and diff.

    Args:
        truth: the exact model's mechanisms.
        ours: our model's Pauli mechanisms.
        span: the gauge span to reduce modulo.
        tol: as `diff`.

    Returns:
        The `Shift`.

    """
    return diff(merge(truth, span), merge(ours, span), span.rank, tol)
