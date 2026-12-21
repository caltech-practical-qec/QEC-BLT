"""
`DemContext`: one loss DEM at one noise point, the decoder's input.

A decoder needs the context and the shot data, no map or circuit; it builds
its factor graph from it (`alg_decoder.loss.graph.factor_graph`). Stim-free:
the only `dem_tools` module the decoder imports.

Index spaces: a global mechanism index runs over `[0, n_mech)`, Pauli
mechanisms first, loss mechanism c at `n_mech_pauli + c` (the H column). Loss
arrays such as `cond_llr` and `mech_meas` are indexed by c alone. The context
holds the full graph; per-shot masking (`alg_decoder.loss.masking`) freezes
the loss mechanisms whose measurement reported no loss.

Wires, rounds, members: a wire is a qubit from its reset (or previous
measurement) to the measurement that heralds its loss, one per measurement
that owns loss mechanisms. Its rounds are the runs of locations between t
nodes that hold a common error. A round's members exclude each other; each is
one mechanism or a set hanging off a dummy node.

Probabilities come from the circuit alone: Pauli priors from its noise, loss
edge probabilities p_{e,k} from each location's loss DEM, by kind (gauge 1/2,
baseline 1, standard). The "linear" model keeps the graph but drops the ladder
and the correlated factors; every loss mechanism is a plain variable at its
static prior `cond_llr`, with correlated pairs merged in.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

if TYPE_CHECKING:
    import stim

#: The three kinds of loss error in a per-location loss DEM: GAUGE, p = 1/2,
#: an error stim leaves undetermined; BASELINE, p = 1, the shift of the
#: baseline the loss causes; STANDARD, any other probability.
GAUGE_P = 0.5
BASELINE_P = 1.0
KIND_GAUGE, KIND_STANDARD, KIND_BASELINE = 0, 1, 2
KIND_NAMES = {KIND_GAUGE: "gauge", KIND_STANDARD: "standard", KIND_BASELINE: "baseline"}

#: The loss models a context can describe.
MODELS = ("ladder", "linear")


#: The `DemContext` fields only a map built with `anti_commons` fills; `store`
#: writes them only when they are not empty.
OPTIONAL_FIELDS = ("anti_round", "anti_mech", "anti_p", "anti_commons")


@dataclass
class DemContext:
    """
    One loss DEM at one noise point.

    Arrays use the `DemMap`'s names and CSR layout. A loss mechanism is its
    loss-block index c (H column `n_mech_pauli + c`); probabilities are float64
    unless noted. `round`, `member` and `location` index the global lists
    below; wires are CSR: wire -> rounds -> members -> (locations, mechanisms).

    Attributes:
        num_mech_pauli: Number of Pauli mechanisms, stored before the loss ones.
        num_mech: Number of mechanisms, Pauli and loss.
        num_measurements: Number of measurements of the circuit.
        num_detectors: Number of detectors.
        num_observables: Number of observables.
        H_csr: uint8 `[n_det, n_mech]` CSR DEM check matrix.
        L_csr: uint8 `[n_obs, n_mech]` CSR DEM observable matrix.
        pauli_p: `[n_mech_pauli]` Pauli mechanism probabilities, from the circuit.
        pauli_llr: float32 `[n_mech_pauli]` `log((1 - p) / p)`, p clipped to 1e-7.
        cond_llr: float32 `[n_mech_loss]` static loss LLRs (the masking's target).
        mech_meas: int64 `[n_mech_loss]` the measurement heralding each mechanism.
        mech_kind: int8 `[n_mech_loss]` KIND_GAUGE (every edge p = 1/2),
            KIND_BASELINE (every edge p = 1) or KIND_STANDARD.
        num_unheralded_loss: Number of loss slots whose atom a later two-qubit
            gate uses but no later measurement heralds; the model cannot hold them.
        loc_meas: int64 `[n_loc]` its wire's measurement; locations are in time
            order within each wire.
        loc_mech_start: int32 `[n_loc]` first edge in `mech_of_edge` / `edge_probs`.
        loc_mech_end: int32 `[n_loc]` one past its last edge.
        mech_of_edge: int32 `[n_edge]` the mechanism a loss there enables.
        edge_probs: `[n_edge]` p_{e,k}.
        loc_slot: int32 `[n_loc]` its cell in its round (-1: the pre cell).
        loc_prior: float32 `[n_loc]` pi: the first-loss prior.
        loc_hazard: `[n_loc]` h = 1 - prod(1 - p_I) over its slots.
        loc_share: `[n_loc]` P(r_k | wire lost) = pi / sum of its wire's.
        wire_meas: int64 `[n_wire]` each wire's measurement.
        round_ptr: int32 `[n_wire + 1]` each wire's rounds.
        round_lo: int32 `[n_round]` each round's first location.
        round_hi: int32 `[n_round]` one past its last.
        wire_pre_prior: `[n_wire]` pi of its pre cell (0: none).
        round_prior: `[n_round]` sum of pi over its cells (the pre cell apart).
        round_P: `[n_round]` P(round | wire lost); 1 for a one-round wire.
        cell_ptr: int32 `[n_round + 1]` its cells (`loc_slot` 0, 1, ...).
        cell_prior: `[n_cell]` sum of pi over a cell's locations.
        round_p_empty: `[n_round]` 1 - sum of its members' `member_p`.
        common_round: int32 `[n_common]` the round after its t node.
        common_mech: int32 `[n_common]` its mechanism.
        common_p: `[n_common]` P(r)-weighted p over its prefix.
        member_ptr: int32 `[n_round + 1]` each round's members.
        member_loc_ptr: int32 `[n_member + 1]` each member's locations.
        member_locs: int32 `[n_member_loc]` those locations.
        member_mech_ptr: int32 `[n_member + 1]` each member's mechanisms.
        member_mechs: int32 `[n_member_mech]` those mechanisms: one, or a dummy's set.
        member_p: `[n_member]` P(its node | round): the mechanism's or the dummy's.
        member_mech_p: `[n_member_mech]` P(mechanism | dummy); 1 for a single one.
        all_mech: int32 `[n_all]` the all-round mechanisms (outside the ladder).
        all_meas: int64 `[n_all]` their wire's measurement.
        all_p: `[n_all]` P(mechanism | wire lost).
        anti_round: int32 `[n_anti]` the round after an anti-common's t node; it
            fires iff the wire was not lost before that t node.
        anti_mech: int32 `[n_anti]` its mechanism.
        anti_p: `[n_anti]` P(r)-weighted p over its suffix.
        anti_commons: Whether the map was built with anti-commons (else `anti_*`
            are empty); the correlation split then also puts a suffix member it
            would cut on an anti-common.
        corr_loc: int32 `[n_pair, 2]` each atom's location; one row per
            `II_ERROR` pair, in circuit order.
        corr_wire: int32 `[n_pair, 2]` its wire (-1: none).
        corr_p3: `[n_pair]` the pair-loss probability.
        corr_logF: `[n_pair, 3, 3]` log F, rows side 0 before / at / after.
        corr_frac: `[n_pair, 2]` g's share of its end's cell; 1 where the end
            is addressed by its location (a one-round wire's atom, or no cell).
        corr_logF_cell: `[n_pair, 3, 3]` log F~: state 1 "in g's cell".
        model: The loss model, one of `MODELS`.
        circuit_sha256: Source circuit's sha256, checked by `check_circuit`;
            None when not built from a circuit.
        lost_readout: The `circuit_to_map.loss_dems.LOST_READOUT` model; None
            for a lossless context or when unknown.
        twin_pairs: int64 `[n, 2]` sorted global indices of (Pauli, loss) pairs
            identical in H and L; None if not derived.
        det_check_type: int8 `[num_detectors]` each detector's check type; None
            where the circuit gives none.

    """

    # the graph: Pauli mechanisms first, then the loss mechanisms
    num_mech_pauli: int
    num_mech: int
    num_measurements: int
    num_detectors: int
    num_observables: int
    H_csr: sp.csr_matrix
    L_csr: sp.csr_matrix
    pauli_p: npt.NDArray[np.float64]
    pauli_llr: npt.NDArray[np.float32]
    cond_llr: npt.NDArray[np.float32]
    mech_meas: npt.NDArray[np.int64]
    mech_kind: npt.NDArray[np.int8]
    num_unheralded_loss: int

    # the location model: per location (time order within each wire)
    loc_meas: npt.NDArray[np.int64]
    loc_mech_start: npt.NDArray[np.int32]
    loc_mech_end: npt.NDArray[np.int32]
    mech_of_edge: npt.NDArray[np.int32]
    edge_probs: npt.NDArray[np.float64]
    loc_slot: npt.NDArray[np.int32]
    loc_prior: npt.NDArray[np.float32]
    loc_hazard: npt.NDArray[np.float64]
    loc_share: npt.NDArray[np.float64]

    # wires, CSR: wire -> rounds -> members -> (locations, mechanisms)
    wire_meas: npt.NDArray[np.int64]
    round_ptr: npt.NDArray[np.int32]
    round_lo: npt.NDArray[np.int32]
    round_hi: npt.NDArray[np.int32]
    wire_pre_prior: npt.NDArray[np.float64]
    round_prior: npt.NDArray[np.float64]
    round_P: npt.NDArray[np.float64]
    cell_ptr: npt.NDArray[np.int32]
    cell_prior: npt.NDArray[np.float64]
    round_p_empty: npt.NDArray[np.float64]
    common_round: npt.NDArray[np.int32]
    common_mech: npt.NDArray[np.int32]
    common_p: npt.NDArray[np.float64]
    member_ptr: npt.NDArray[np.int32]
    member_loc_ptr: npt.NDArray[np.int32]
    member_locs: npt.NDArray[np.int32]
    member_mech_ptr: npt.NDArray[np.int32]
    member_mechs: npt.NDArray[np.int32]
    member_p: npt.NDArray[np.float64]
    member_mech_p: npt.NDArray[np.float64]
    all_mech: npt.NDArray[np.int32]
    all_meas: npt.NDArray[np.int64]
    all_p: npt.NDArray[np.float64]

    # correlated loss: one row per II_ERROR pair, in circuit order
    corr_loc: npt.NDArray[np.int32]
    corr_wire: npt.NDArray[np.int32]
    corr_p3: npt.NDArray[np.float64]
    corr_logF: npt.NDArray[np.float64]
    corr_frac: npt.NDArray[np.float64]
    corr_logF_cell: npt.NDArray[np.float64]

    model: str = "ladder"

    # stamps (`store`), and the whole DEM's twins
    circuit_sha256: str | None = None
    lost_readout: str | None = None
    twin_pairs: npt.NDArray[np.int64] | None = None
    det_check_type: npt.NDArray[np.int8] | None = None

    # anti-commons: empty unless the map was built with them
    anti_round: npt.NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(0, np.int32)
    )
    anti_mech: npt.NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(0, np.int32)
    )
    anti_p: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, np.float64)
    )
    anti_commons: bool = False

    def __post_init__(self) -> None:
        """
        Refuse a context whose structure does not match its model.

        A linear context has no wires and no correlated pairs; a ladder context
        with loss mechanisms has wires.

        Raises:
            ValueError: If `model` is not in `MODELS` or the structure does
                not match it.

        """
        if self.model not in MODELS:
            raise ValueError(f"model {self.model!r}: one of {MODELS}")
        n_wire, n_pair = len(self.wire_meas), len(self.corr_loc)
        if self.model == "linear" and (n_wire or n_pair):
            raise ValueError(
                f"a linear context has no ladder and no correlated factors, but "
                f"this one has {n_wire} wires and {n_pair} pairs"
            )
        if self.model == "ladder" and self.num_mech_loss and not n_wire:
            raise ValueError(
                f"a ladder context with {self.num_mech_loss} loss mechanisms and "
                "no wire: its ladder is missing (a linear context must say "
                "model='linear')"
            )

    @property
    def num_mech_loss(self) -> int:
        """
        Number of loss mechanisms, `num_mech - num_mech_pauli`.
        """
        return int(self.num_mech - self.num_mech_pauli)

    @property
    def memory_structured(self) -> bool:
        """
        Whether the ladder is memory-structured.

        That is: at most one common error per t node, every member a single
        mechanism, no mechanism on two members, and no anti-common.
        """
        mechs = np.asarray(self.member_mechs)
        return bool(
            not len(self.anti_mech)
            and np.bincount(self.common_round, minlength=1).max() <= 1
            and (np.diff(self.member_mech_ptr) == 1).all()
            and len(np.unique(mechs)) == len(mechs)
        )


class LadderIndex(NamedTuple):
    """
    Per-round, per-member and per-location index of a ladder; -1 for none.

    Attributes:
        round_wire: int64 `[n_round]` its wire.
        round_order: int64 `[n_round]` its place on its wire: 0, 1, ...
        member_round: int64 `[n_member]` its round.
        member_slot: int64 `[n_member]` its cell in its round (its positions'
            slot).
        member_mech: `[n_member]` its first mechanism, in the dtype of the
            ladder's `member_mechs`.
        loc_round: int64 `[n_loc]` its round (-1: on no wire).
        loc_member: int64 `[n_loc]` its member (-1: none).

    """

    round_wire: npt.NDArray[np.int64]
    round_order: npt.NDArray[np.int64]
    member_round: npt.NDArray[np.int64]
    member_slot: npt.NDArray[np.int64]
    member_mech: npt.NDArray[Any]
    loc_round: npt.NDArray[np.int64]
    loc_member: npt.NDArray[np.int64]


class _LadderArrays(Protocol):
    """
    The ladder arrays `ladder_index` reads: a map's `Ladder` or a `DemContext`.
    """

    @property
    def wire_meas(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def round_ptr(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def round_lo(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def round_hi(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def loc_slot(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def member_ptr(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def member_loc_ptr(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def member_locs(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def member_mech_ptr(self) -> npt.NDArray[np.integer[Any]]: ...
    @property
    def member_mechs(self) -> npt.NDArray[np.integer[Any]]: ...


def ladder_index(s: _LadderArrays, n_loc: int) -> LadderIndex:
    """
    Index a ladder by round, member and location.

    Args:
        s: The ladder: a map's `Ladder` or a `DemContext`.
        n_loc: Number of locations.

    Returns:
        The `LadderIndex` of `s` over `n_loc` locations.

    """
    n_round, n_member = len(s.round_lo), len(s.member_loc_ptr) - 1
    round_wire = np.zeros(n_round, np.int64)
    round_order = np.zeros(n_round, np.int64)
    loc_round = np.full(n_loc, -1, np.int64)
    for w in range(len(s.wire_meas)):
        for r in range(s.round_ptr[w], s.round_ptr[w + 1]):
            round_wire[r] = w
            round_order[r] = r - s.round_ptr[w]
            for loc in range(s.round_lo[r], s.round_hi[r]):
                loc_round[loc] = r

    member_round = np.zeros(n_member, np.int64)
    member_slot = np.zeros(n_member, np.int64)
    member_mech = np.zeros(n_member, np.asarray(s.member_mechs).dtype)
    loc_member = np.full(n_loc, -1, np.int64)
    for r in range(n_round):
        for mbr in range(s.member_ptr[r], s.member_ptr[r + 1]):
            member_round[mbr] = r
            first_loc = s.member_locs[s.member_loc_ptr[mbr]]
            member_slot[mbr] = s.loc_slot[first_loc]
            member_mech[mbr] = s.member_mechs[s.member_mech_ptr[mbr]]
            for k in range(s.member_loc_ptr[mbr], s.member_loc_ptr[mbr + 1]):
                loc_member[s.member_locs[k]] = mbr
    return LadderIndex(
        round_wire=round_wire,
        round_order=round_order,
        member_round=member_round,
        member_slot=member_slot,
        member_mech=member_mech,
        loc_round=loc_round,
        loc_member=loc_member,
    )


def circuit_sha256(circuit: stim.Circuit) -> str:
    """
    Return the hex sha256 of `str(circuit)`, a context's circuit stamp.
    """
    return hashlib.sha256(str(circuit).encode()).hexdigest()


def check_circuit(dem: DemContext, circuit: stim.Circuit) -> None:
    """
    Refuse a circuit the DEM was not built from.

    Args:
        dem: The DEM's context, stamped with its circuit's sha256.
        circuit: The circuit about to be decoded with it.

    Raises:
        ValueError: If `dem` has no circuit stamp or a different one.

    """
    if dem.circuit_sha256 is None:
        raise ValueError(
            "the DEM carries no circuit sha256: it cannot be checked against a circuit"
        )
    sha256 = circuit_sha256(circuit)
    if sha256 != dem.circuit_sha256:
        raise ValueError(
            f"the DEM was built from circuit sha {dem.circuit_sha256[:16]}, "
            f"this circuit is {sha256[:16]}: a DEM describes one circuit"
        )


def detector_check_types(circuit: Any) -> npt.NDArray[np.int8] | None:
    """
    Read each detector's check type from its fourth coordinate.

    QEC-Atom's memory circuits write the check type's index (0 or 1) there.

    Args:
        circuit: A `stim.Circuit`.

    Returns:
        int8 `[num_detectors]` the check types; None when a detector has
        fewer than four coordinates or a fourth that is not 0 or 1.

    """
    n = int(circuit.num_detectors)
    coords = circuit.get_detector_coordinates()
    if n == 0 or any(len(coords.get(i, ())) < 4 for i in range(n)):
        return None
    t = np.array([coords[i][3] for i in range(n)], dtype=np.float64)
    if not np.isin(t, (0.0, 1.0)).all():
        return None
    return t.astype(np.int8)


def derive_twin_pairs(dem: DemContext) -> npt.NDArray[np.int64]:
    """
    Find the twin pairs: (Pauli, loss) mechanisms identical in H and L.

    Twins are a property of the whole DEM, so they are derived once, when the
    whole DEM's context is built or loaded. A window keeps the whole DEM's
    pairs; pairs derived from a window's rows would be wrong, as two
    mechanisms alike on its detectors can differ outside it.

    Args:
        dem: The whole DEM's context.

    Returns:
        int64 `[n, 2]` the pairs as global mechanism indices (a loss
        mechanism c is `num_mech_pauli + c`), sorted.

    """
    n_P = int(dem.num_mech_pauli)
    H = dem.H_csr.tocsc()
    L = dem.L_csr.tocsc()
    H.sort_indices()
    L.sort_indices()

    def key(j: int) -> tuple[bytes, bytes]:
        return (
            H.indices[H.indptr[j] : H.indptr[j + 1]].tobytes(),
            L.indices[L.indptr[j] : L.indptr[j + 1]].tobytes(),
        )

    pauli_of: dict[tuple[bytes, bytes], list[int]] = {}
    for j in range(n_P):
        pauli_of.setdefault(key(j), []).append(j)
    pairs = [
        (j, c) for c in range(n_P, int(dem.num_mech)) for j in pauli_of.get(key(c), ())
    ]
    out = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    sorted_pairs: npt.NDArray[np.int64] = out[np.lexsort((out[:, 1], out[:, 0]))]
    return sorted_pairs


def cell_logF(
    logF: npt.NDArray[np.float64], frac0: float, frac1: float
) -> npt.NDArray[np.float64]:
    """
    Compute log F~ (`corr_logF_cell`): a pair's factor at cell resolution.

    An end's state "in g's cell" covers "at g" with weight `frac` and "after g"
    with the rest. This holds while g is its cell's first location; a decoder
    that cuts a cell at g recomputes F~ here from g's share of the new cell.

    Args:
        logF: `[3, 3]` log F, rows side 0 before / at / after.
        frac0: Side 0's share of its cell (1: addressed by its location).
        frac1: Side 1's, likewise.

    Returns:
        `[3, 3]` log F~ over before / in g's cell / after.

    """
    before, at, after = 0, 1, 2
    side0, side1 = (
        [[(before, 1.0)], [(at, f), (after, 1.0 - f)], [(after, 1.0)]]
        for f in (frac0, frac1)
    )
    out = np.zeros((3, 3))
    for a in range(3):
        for c in range(3):
            total = 0.0
            for i, wi in side0[a]:
                for j, wj in side1[c]:
                    total += wi * wj * math.exp(logF[i, j])
            out[a, c] = math.log(total)
    return out


__all__ = [
    "BASELINE_P",
    "GAUGE_P",
    "KIND_BASELINE",
    "KIND_GAUGE",
    "KIND_NAMES",
    "KIND_STANDARD",
    "DemContext",
    "LadderIndex",
    "MODELS",
    "cell_logF",
    "check_circuit",
    "circuit_sha256",
    "derive_twin_pairs",
    "ladder_index",
]
