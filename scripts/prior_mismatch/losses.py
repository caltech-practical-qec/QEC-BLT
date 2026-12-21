"""
A circuit's loss sites, a shot's loss events, and the shot's loss-applied
circuit.

QEC-Atom's samplers do not report the losses they draw, so the draw is made
here first, by the loss writer's own rule (each `I_ERROR(p)` target an
independent Bernoulli(p), each `II_ERROR(p)` pair one Bernoulli(p) that loses
both atoms). The writer is then handed the circuit with exactly those losses
forced at probability 1: `LossSites.write` gives the loss-applied circuit and
lost readouts, and `TableauSampler(sites.forced(events))` samples it.

A SLOT is one `I_ERROR` target in circuit order, numbered as
`alg_decoder.dem_tools.circuit_to_map.locations` numbers them. A PAIR is one
`II_ERROR` target pair in circuit order; it sits at the two slots of the
`I_ERROR` right before it, which must have the same targets.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import stim


@dataclasses.dataclass(frozen=True)
class LossEvents:
    """
    One shot's loss events.

    Attributes:
        slots: int64 sorted, the single-atom events' slots.
        pairs: int64 sorted, the pair events' pairs.

    """

    slots: npt.NDArray[np.int64]
    pairs: npt.NDArray[np.int64]

    @classmethod
    def none(cls) -> LossEvents:
        """No loss."""
        return cls(np.zeros(0, np.int64), np.zeros(0, np.int64))


@dataclasses.dataclass(frozen=True)
class _LossInstruction:
    name: str  # "I_ERROR" or "II_ERROR"
    first: int  # its first slot, or its first pair
    targets: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class LossSites:
    """
    The loss sites of one circuit.

    Attributes:
        num_qubits: the circuit's qubits.
        slot_p: float64 `[n_slot]` each slot's loss probability.
        pair_p: float64 `[n_pair]` each pair's.
        pair_slots: int64 `[n_pair, 2]` the two slots a pair event loses.
        lines: per flattened instruction, its text, or its `_LossInstruction`.

    """

    num_qubits: int
    slot_p: npt.NDArray[np.float64]
    pair_p: npt.NDArray[np.float64]
    pair_slots: npt.NDArray[np.int64]
    lines: tuple[str | _LossInstruction, ...]

    @classmethod
    def of(cls, circuit: stim.Circuit) -> LossSites:
        """
        Read the loss sites of `circuit`.

        Args:
            circuit: the noisy circuit, as the sampler takes it (SWAPs kept).

        Returns:
            Its `LossSites`.

        Raises:
            ValueError: If an `II_ERROR` does not follow an `I_ERROR` on the
                same targets.

        """
        slot_p: list[float] = []
        pair_p: list[float] = []
        pair_slots: list[tuple[int, int]] = []
        lines: list[str | _LossInstruction] = []
        last: _LossInstruction | None = None
        for ins in circuit.flattened():
            if ins.name not in ("I_ERROR", "II_ERROR"):
                lines.append(str(ins))
                continue
            targets = tuple(t.value for t in ins.targets_copy())
            p = float(ins.gate_args_copy()[0])
            if ins.name == "I_ERROR":
                last = _LossInstruction("I_ERROR", len(slot_p), targets)
                slot_p += [p] * len(targets)
                lines.append(last)
                continue
            if last is None or last.targets != targets:
                raise ValueError(
                    "an II_ERROR does not follow an I_ERROR on the same targets: "
                    "its pairs have no slots to sit at"
                )
            lines.append(_LossInstruction("II_ERROR", len(pair_p), targets))
            for j in range(0, len(targets), 2):
                pair_p.append(p)
                pair_slots.append((last.first + j, last.first + j + 1))
        return cls(
            num_qubits=circuit.num_qubits,
            slot_p=np.asarray(slot_p, np.float64),
            pair_p=np.asarray(pair_p, np.float64),
            pair_slots=np.asarray(pair_slots, np.int64).reshape(-1, 2),
            lines=tuple(lines),
        )

    def draw(self, rng: np.random.Generator, scale: float = 1.0) -> LossEvents:
        """
        Draw one shot's loss events.

        Args:
            rng: the generator.
            scale: multiplies every loss probability.

        Returns:
            The events.

        Raises:
            ValueError: If a scaled probability exceeds 1.

        """
        top = max(self.slot_p.max(initial=0.0), self.pair_p.max(initial=0.0))
        if scale < 0 or scale * top > 1:
            raise ValueError(f"loss scale {scale} takes a probability outside [0, 1]")
        return LossEvents(
            np.flatnonzero(rng.random(len(self.slot_p)) < scale * self.slot_p),
            np.flatnonzero(rng.random(len(self.pair_p)) < scale * self.pair_p),
        )

    def lost_slots(self, events: LossEvents) -> npt.NDArray[np.int64]:
        """The slots at which `events` lose an atom, sorted (a pair: both)."""
        slots: npt.NDArray[np.int64] = np.unique(
            np.concatenate([events.slots, self.pair_slots[events.pairs].ravel()])
        )
        return slots

    def forced(self, events: LossEvents) -> stim.Circuit:
        """
        Build the circuit with exactly `events` forced: every loss
        instruction at probability 1 on the events' targets, or left out.

        Args:
            events: the shot's events.

        Returns:
            The circuit, flattened, annotations kept.

        """
        slots, pairs = np.sort(events.slots), np.sort(events.pairs)
        out: list[str] = []
        for line in self.lines:
            if isinstance(line, str):
                out.append(line)
                continue
            t = line.targets
            if line.name == "I_ERROR":
                lo, hi = np.searchsorted(slots, (line.first, line.first + len(t)))
                hit = [str(t[int(s) - line.first]) for s in slots[lo:hi]]
            else:
                lo, hi = np.searchsorted(pairs, (line.first, line.first + len(t) // 2))
                hit = [
                    f"{t[2 * (int(k) - line.first)]} {t[2 * (int(k) - line.first) + 1]}"
                    for k in pairs[lo:hi]
                ]
            if hit:
                out.append(f"{line.name}(1) " + " ".join(hit))
        return stim.Circuit("\n".join(out))

    def write(self, events: LossEvents) -> tuple[str, npt.NDArray[np.bool_]]:
        """
        Write the shot's loss-applied circuit with QEC-Atom's loss writer.

        Args:
            events: the shot's events.

        Returns:
            `(text, meas_lost)`: the stim text (gates on lost atoms cancelled,
            a conjugate-basis reset before each lost measurement, every Pauli
            channel as the sampler emits it, no annotations) and bool
            `[n_meas]`, True where the measured atom is lost.

        """
        from qec_atom.simulation.loss_writer.loss_writer import SegmentWriter

        writer = SegmentWriter([self.forced(events)], self.num_qubits, seed=0)
        text, meas_lost, _ = writer.write(0, np.zeros(self.num_qubits, np.uint8))
        return text, np.asarray(meas_lost, dtype=bool)
