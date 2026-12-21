"""
Shots with atom loss drawn from the linear approximation DEM, with their labels.

The tableau sampler gives no mechanisms, so its shots have no weight; the
decoder's DEM, linear given a shot's losses, is drawn instead:

- the losses, by the circuit's loss instructions: each `I_ERROR(p)` target an
  independent Bernoulli(p), each `II_ERROR(p)` pair one Bernoulli(p) that loses
  both atoms. A lost atom's location is its first loss on the wire of its
  heralding measurement;
- the Pauli mechanisms, from stim's sampler of the loss-free DEM;
- a fair coin for every gauge mechanism of the shot's active loss locations.

The model leaves out how a loss changes the Pauli priors around it
(`scripts/prior_mismatch` measures that). The circuit: the gross code's
12-round memory with one-bit teleportation every `TELE_PERIOD` rounds.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import stim

from scripts.shot_weight import loss_weight, weight

TELE_PERIOD = 4

Bits = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]


def noise(p: float, p_loss: float | None = None) -> dict[str, float]:
    """
    Give the target noise at rate `p` (`AtomicNoiseParams`' fields): every
    Pauli rate at `p`, and every loss rate at `p_loss` (default `p`), idles at
    a tenth.
    """
    q = p if p_loss is None else p_loss
    return {
        "p_reset": p, "p_meas": p, "p_data_meas": p,
        "p_dep_single": p, "p_dep_two": p, "p_dep_idle": p / 10,
        "p_loss_idle": q / 10, "p_loss_single": q, "p_loss_two": q,
        "loss_two_corr": 0.5,
    }  # fmt: skip


def experiment(basis: str, p: float, p_loss: float | None = None) -> Any:
    """
    Build QEC-Atom's full-shot context of the memory with atom loss at `p`.

    Args:
        basis: the memory, "Z" or "X".
        p: the physical error rate (every Pauli rate).
        p_loss: every loss rate, default `p` (the target noise).

    Returns:
        The `qec_atom.experiment.FullShotContext`; its `circuit` is the noisy
        memory with one-bit teleportation every `TELE_PERIOD` rounds.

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
        CSSCode.load(codes / f"{weight.CODE}.npz"),
        MemoryCircuitParams(
            memory_basis=cast(Literal["X", "Z"], basis),
            num_rounds=weight.ROUNDS,
            circuit_type="onebit",
            tele_period=TELE_PERIOD,
        ),
        AtomicNoiseParams(**noise(p, p_loss)),
    )


def tag(basis: str, p: float, p_loss: float | None = None) -> str:
    """Name the memory with atom loss at rate `p` (loss rates at `p_loss`, if given)."""
    name = f"gross144_{basis.lower()}_r{weight.ROUNDS}_onebit{TELE_PERIOD}_loss{p:g}"
    return name if p_loss is None else f"{name}_lossrate{p_loss:g}"


@dataclasses.dataclass(frozen=True)
class LossDem:
    """
    The decoder's model of one circuit with atom loss.

    Attributes:
        context: the decoder's `DemContext` of the circuit.
        pauli_dem: the loss-free circuit's detector error model (the Pauli
            columns, in the decoder's order).
        pauli_check, pauli_obs: uint8 CSC, H and L over the Pauli mechanisms.
        loss_check, loss_obs: uint8 CSC, H and L over the loss mechanisms.
        loc_ptr, loc_mech: CSR, each location's loss mechanisms (columns of
            `loss_check`).
        loc_meas: int64 `[n_loc]` the measurement that heralds a location.
        slot_loc: int64 `[n_slot]` each loss slot's location (-1: its atom is
            not measured afterwards).
        slot_p: float64 `[n_slot]` each slot's loss probability.
        pair_p: float64 `[n_pair]` each pair event's probability.
        pair_slots: int64 `[n_pair, 2]` the two slots a pair event loses.
        num_measurements: the circuit's measurements.

    """

    context: Any
    pauli_dem: stim.DetectorErrorModel
    pauli_check: sp.csc_matrix
    pauli_obs: sp.csc_matrix
    loss_check: sp.csc_matrix
    loss_obs: sp.csc_matrix
    loc_ptr: Ints
    loc_mech: Ints
    loc_meas: Ints
    slot_loc: Ints
    slot_p: npt.NDArray[np.float64]
    pair_p: npt.NDArray[np.float64]
    pair_slots: Ints
    num_measurements: int

    @classmethod
    def of(cls, circuit: stim.Circuit) -> LossDem:
        """
        Read the decoder's model of `circuit`.

        Args:
            circuit: the noisy circuit with its loss instructions.

        Returns:
            The model.

        Raises:
            NotImplementedError: If a loss mechanism is not a fair coin.
            ValueError: If the decoder's Pauli columns are not the loss-free
                circuit's DEM, or its locations are not the circuit's.

        """
        from qec_atom.circuit_maps import strip_loss_instructions

        from alg_decoder import problem
        from alg_decoder.dem_tools import context as dem_context
        from alg_decoder.dem_tools.circuit_to_map import circuit as dem_circuit
        from alg_decoder.dem_tools.circuit_to_map import locations as dem_locations

        ctx = problem.circuit_dem(circuit)
        if (np.asarray(ctx.mech_kind) != dem_context.KIND_GAUGE).any() or (
            np.asarray(ctx.edge_probs) != dem_context.GAUGE_P
        ).any():
            raise NotImplementedError("a loss mechanism that is not a fair coin")
        locs = dem_locations.locations(dem_circuit.read(circuit))
        if not np.array_equal(locs.loc_meas, np.asarray(ctx.loc_meas)):
            raise ValueError("the context's loss locations are not the circuit's")
        dem = strip_loss_instructions(circuit).detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True
        )
        n_p = int(ctx.num_mech_pauli)
        check = sp.csc_matrix(ctx.H_csr, dtype=np.uint8)
        obs = sp.csc_matrix(ctx.L_csr, dtype=np.uint8)
        sampled = weight.dem_check_matrix(dem)
        if (
            sampled.shape != (check.shape[0], n_p)
            or (check[:, :n_p] != sampled).nnz
            or np.abs(
                np.asarray(ctx.pauli_p, np.float64) - weight.dem_probabilities(dem)
            ).max()
            > 1e-12
        ):
            raise ValueError("the decoder's Pauli columns are not the sampled DEM's")
        start = np.asarray(ctx.loc_mech_start, np.int64)
        end = np.asarray(ctx.loc_mech_end, np.int64)
        edge = np.asarray(ctx.mech_of_edge, np.int64)
        if not np.array_equal(start[1:], end[:-1]) or start[0] != 0:
            raise ValueError("the locations' mechanism ranges are not contiguous")
        slot_p, pair_p, pair_slots = _loss_sites(circuit)
        if len(slot_p) != len(locs.target_loc):
            raise ValueError("the circuit's loss slots are not the decoder's")
        return cls(
            context=ctx,
            pauli_dem=dem,
            pauli_check=check[:, :n_p].tocsc(),
            pauli_obs=obs[:, :n_p].tocsc(),
            loss_check=check[:, n_p:].tocsc(),
            loss_obs=obs[:, n_p:].tocsc(),
            loc_ptr=np.concatenate([start, end[-1:]]),
            loc_mech=edge[: end[-1]],
            loc_meas=np.asarray(locs.loc_meas, np.int64),
            slot_loc=np.asarray(locs.target_loc, np.int64),
            slot_p=slot_p,
            pair_p=pair_p,
            pair_slots=pair_slots,
            num_measurements=int(ctx.num_measurements),
        )

    def opened(self, locations: Any) -> sp.csr_matrix:
        """
        Give the loss mechanisms that shots' locations open.

        Args:
            locations: bool `[n, n_loc]` each shot's locations, dense or sparse.

        Returns:
            bool CSR `[n, n_loss]`.

        """
        opens = sp.csr_matrix(
            (np.ones(len(self.loc_mech), np.int32), self.loc_mech, self.loc_ptr),
            shape=(len(self.loc_meas), self.loss_check.shape[1]),
        )
        gauge = sp.csr_matrix(sp.csr_matrix(locations, dtype=np.int32) @ opens)
        gauge = gauge.astype(bool)
        gauge.sort_indices()
        return gauge

    def flags(self, locations: Any) -> Bits:
        """Give shots' loss flags: the measurements that herald their locations."""
        coo = sp.coo_matrix(locations)
        lost = np.zeros((coo.shape[0], self.num_measurements), bool)
        lost[coo.row, self.loc_meas[coo.col]] = True
        return lost

    def move_set(self) -> loss_weight.QuotientMoveSet:
        """Give the weight search's tables of this model."""
        return loss_weight.build_quotient_move_set(
            self.pauli_check, self.pauli_obs, self.loss_check, self.loss_obs
        )


def _loss_sites(
    circuit: stim.Circuit,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], Ints]:
    """
    Read a circuit's loss sites: a SLOT is one `I_ERROR` target, in circuit
    order; a PAIR is one `II_ERROR` target pair and sits at the two slots of
    the `I_ERROR` right before it, which the circuits put on the same targets.
    """
    slot_p: list[float] = []
    pair_p: list[float] = []
    pair_slots: list[tuple[int, int]] = []
    last: tuple[int, tuple[int, ...]] | None = None
    for ins in circuit.flattened():
        if ins.name not in ("I_ERROR", "II_ERROR"):
            continue
        targets = tuple(t.value for t in ins.targets_copy())
        p = float(ins.gate_args_copy()[0])
        if ins.name == "I_ERROR":
            last = (len(slot_p), targets)
            slot_p += [p] * len(targets)
            continue
        if last is None or last[1] != targets:
            raise ValueError("an II_ERROR does not follow an I_ERROR on its targets")
        for j in range(0, len(targets), 2):
            pair_p.append(p)
            pair_slots.append((last[0] + j, last[0] + j + 1))
    return (
        np.asarray(slot_p, np.float64),
        np.asarray(pair_p, np.float64),
        np.asarray(pair_slots, np.int64).reshape(-1, 2),
    )


def _bernoulli_rows(
    rng: np.random.Generator, n: int, p: npt.NDArray[np.float64]
) -> tuple[Ints, Ints]:
    """
    Draw `n` rows of independent Bernoulli(p[j]) columns, sparsely: the gaps
    between successes of equal-probability columns are geometric.

    Returns:
        `(rows, cols)` of the successes, unsorted.

    """
    rows: list[Ints] = []
    cols: list[Ints] = []
    for value in np.unique(p):
        members = np.flatnonzero(p == value)
        total = n * len(members)
        if value <= 0 or total == 0:
            continue
        pos: Ints = np.arange(total, dtype=np.int64)
        if value < 1:
            parts: list[Ints] = []
            at = -1
            while at < total:
                size = int(max(16, 1.2 * (total - at) * value + 64))
                step = np.cumsum(rng.geometric(value, size=size).astype(np.int64)) + at
                parts.append(step)
                at = int(step[-1])
            hits = np.concatenate(parts)
            pos = hits[hits < total]
        rows.append(pos // len(members))
        cols.append(members[pos % len(members)])
    if not rows:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(rows), np.concatenate(cols)


@dataclasses.dataclass
class LossBatch:
    """
    A batch of labeled shots with atom loss.

    Attributes:
        det, obs: bool, the shots as a decoder sees them (FLIP) and the truth.
        lost: bool `[n, n_meas]` the loss flags.
        pauli: bool CSR `[n, n_pauli]` the drawn Pauli mechanisms.
        locations: bool CSR `[n, n_loc]` the shot's loss locations.
        gauge: bool CSR `[n, n_loss]` the loss mechanisms they open.
        coins: bool CSR `[n, n_loss]` those of them that fired.
        atoms: int64 `[n]` the atoms the shot lost: its locations, one a
            wire, so each lost atom counts once.

    """

    det: Bits
    obs: Bits
    lost: Bits
    pauli: sp.csr_matrix
    locations: sp.csr_matrix
    gauge: sp.csr_matrix
    coins: sp.csr_matrix
    atoms: Ints

    @property
    def n(self) -> int:
        """Number of shots."""
        return int(self.det.shape[0])

    def take(self, rows: Any) -> LossBatch:
        """Give the shots `rows` (a mask or indices), in their order."""
        return LossBatch(
            self.det[rows],
            self.obs[rows],
            self.lost[rows],
            self.pauli[rows],
            self.locations[rows],
            self.gauge[rows],
            self.coins[rows],
            self.atoms[rows],
        )

    @classmethod
    def stack(cls, parts: list[LossBatch]) -> LossBatch:
        """Give the shots of `parts`, one batch after the other."""
        return cls(
            np.concatenate([b.det for b in parts]),
            np.concatenate([b.obs for b in parts]),
            np.concatenate([b.lost for b in parts]),
            sp.vstack([b.pauli for b in parts]).tocsr(),
            sp.vstack([b.locations for b in parts]).tocsr(),
            sp.vstack([b.gauge for b in parts]).tocsr(),
            sp.vstack([b.coins for b in parts]).tocsr(),
            np.concatenate([b.atoms for b in parts]),
        )


def _flips(fired: sp.csr_matrix, columns: sp.csc_matrix) -> Bits:
    """What fired mechanisms flip: bool `[n, rows]`."""
    m = sp.csr_matrix(fired, dtype=np.int32) @ sp.csc_matrix(columns, dtype=np.int32).T
    return cast(Bits, (m.toarray() % 2).astype(bool))


class LossSampler:
    """
    The decoder's model of a circuit, drawn.

    Args:
        model: the circuit's `LossDem`.
        seed: seeds stim's sampler of the Pauli mechanisms, and (as
            `[seed, 1]`) the generator of the losses and the coins.

    """

    def __init__(self, model: LossDem, seed: int) -> None:
        self.model = model
        self._pauli = model.pauli_dem.compile_sampler(seed=seed)
        self._rng = np.random.default_rng([seed, 1])

    def locations(self, n: int) -> tuple[sp.csr_matrix, Ints]:
        """
        Draw `n` shots' losses.

        Returns:
            bool CSR `[n, n_loc]` each shot's locations (its first loss on
            each wire), and int64 `[n]` the atoms each shot lost (its
            locations, so each lost atom counts once). A slot with no
            location (`slot_loc < 0`) opens nothing and is not counted.

        """
        m = self.model
        rows, slots = _bernoulli_rows(self._rng, n, m.slot_p)
        prow, pairs = _bernoulli_rows(self._rng, n, m.pair_p)
        rows = np.concatenate([rows, prow, prow])
        slots = np.concatenate([slots, m.pair_slots[pairs, 0], m.pair_slots[pairs, 1]])
        # a slot hit twice in a shot (alone and in a pair) is one loss
        hit = np.unique(rows * len(m.slot_p) + slots)
        rows, slots = hit // len(m.slot_p), hit % len(m.slot_p)
        loc = m.slot_loc[slots]
        rows, loc = rows[loc >= 0], loc[loc >= 0]
        # a wire's locations are in time order: its first loss is the lowest
        order = np.lexsort((loc, m.loc_meas[loc], rows))
        rows, loc = rows[order], loc[order]
        wire = m.loc_meas[loc]
        first = np.ones(len(loc), bool)
        first[1:] = (rows[1:] != rows[:-1]) | (wire[1:] != wire[:-1])
        rows, loc = rows[first], loc[first]
        out = sp.csr_matrix(
            (np.ones(len(loc), bool), (rows, loc)), shape=(n, len(m.loc_meas))
        )
        return out, np.diff(out.indptr).astype(np.int64)

    def sample(self, n: int) -> LossBatch:
        """Draw `n` shots with their labels."""
        m = self.model
        n_p = m.pauli_check.shape[1]
        det, obs, err = self._pauli.sample(n, return_errors=True, bit_packed=True)
        det = np.unpackbits(
            det, axis=1, count=m.pauli_check.shape[0], bitorder="little"
        )
        obs = np.unpackbits(obs, axis=1, count=m.pauli_obs.shape[0], bitorder="little")
        pauli = sp.csr_matrix(
            np.unpackbits(err, axis=1, count=n_p, bitorder="little").astype(bool)
        )
        locs, atoms = self.locations(n)
        gauge = m.opened(locs)
        fired = self._rng.random(gauge.nnz) < 0.5
        shot = np.repeat(np.arange(n), np.diff(gauge.indptr))
        coins = sp.csr_matrix(
            (np.ones(int(fired.sum()), bool), (shot[fired], gauge.indices[fired])),
            shape=gauge.shape,
        )
        lost = m.flags(locs)
        return LossBatch(
            det=det.astype(bool) ^ _flips(coins, m.loss_check),
            obs=obs.astype(bool) ^ _flips(coins, m.loss_obs),
            lost=lost,
            pauli=pauli,
            locations=locs,
            gauge=gauge,
            coins=coins,
            atoms=atoms,
        )


def check_batch(model: LossDem, batch: LossBatch) -> None:
    """
    Raise unless a batch's labels reproduce its shots: the fired Pauli
    mechanisms and coins give every detector value and observable, every coin
    is one of its shot's open mechanisms, and the loss flags are the open
    mechanisms' wires.

    Raises:
        ValueError: On the first mismatch, with the number of shots it holds in.

    """
    det = _flips(batch.pauli, model.pauli_check) ^ _flips(batch.coins, model.loss_check)
    obs = _flips(batch.pauli, model.pauli_obs) ^ _flips(batch.coins, model.loss_obs)
    bad = (det != batch.det).any(1) | (obs != batch.obs).any(1)
    if bad.any():
        raise ValueError(f"the labels do not reproduce {int(bad.sum())} shots")
    stray = batch.coins.astype(np.int32) - batch.coins.multiply(batch.gauge).astype(
        np.int32
    )
    if stray.nnz:
        raise ValueError("a coin fired outside its shot's open mechanisms")
    if (model.opened(batch.locations) != batch.gauge).nnz:
        raise ValueError("the open mechanisms are not the locations'")
    if (model.flags(batch.locations) != batch.lost).any():
        raise ValueError("the loss flags are not the locations' measurements")
