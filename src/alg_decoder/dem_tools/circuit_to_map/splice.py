"""
Build single-loss circuits by splicing one noiseless base circuit.

The base drops noise and turns observables into detectors. A loss removes the
lost atom from its two-qubit gates between the loss and its heralding
measurement, before which the atom is reset: in the measured basis (reads 0)
or, for an erased readout, in the conjugate basis (reads a coin). A noiseless
product measurement that reads
the lost atom in between reads it erased: before the first such measurement
the atom is entangled with a fresh, never-measured qubit.
"""

from __future__ import annotations

from collections import defaultdict

import stim

from alg_decoder.dem_tools.circuit_to_map.circuit import (
    BASIS,
    CONJUGATE,
    MEASURE,
    NOISELESS_MEASURE,
    RESET,
)


def _fuses(last: stim.CircuitInstruction, new: stim.CircuitInstruction) -> bool:
    """Tell whether stim merges `new` into `last` when appended after it."""
    if last.name != new.name:
        return False
    pair = stim.Circuit()
    pair.append(last)
    pair.append(new)
    return len(pair) == 1


class Splicer:
    """
    Single-loss circuits spliced from one noiseless base.

    Attributes:
        flat: The circuit the splices are made from.
        base: The noiseless circuit, observables as detectors: one
            instruction per kept instruction of `flat`, a TICK between two
            that stim would merge.
        pos: Per instruction of `flat`: its index in `base`, or -1.
        loss_at: Per `I_ERROR` instruction (layer): its index in `flat`.
        obs: Per observable: its detector index in `base`.
        two_at: Atom -> its two-qubit gates' indices.
        meas_at: Atom -> its measurements' indices.
        product_at: Atom -> the indices of the noiseless product measurements
            that read it.
        aux: The fresh qubit an erased atom is entangled with.

    """

    def __init__(self, flat: stim.Circuit) -> None:
        """
        Build the noiseless base and the per-atom gate indices once.

        Args:
            flat: Flattened circuit, SWAPs relabeled.

        """
        self.flat = flat
        self.base = stim.Circuit()
        self.pos: list[int] = []
        # (instruction, atom) -> that gate without the atom's pairs
        self._cut: dict[tuple[int, int], stim.CircuitInstruction] = {}
        self.loss_at: list[int] = []
        self.obs: list[int] = []
        self.two_at: dict[int, list[int]] = defaultdict(list)
        self.meas_at: dict[int, list[int]] = defaultdict(list)
        self.product_at: dict[int, list[int]] = defaultdict(list)
        self.aux = flat.num_qubits
        n_det = 0
        last: stim.CircuitInstruction | None = None
        for i, ins in enumerate(flat):
            name, gate, keep = ins.name, stim.gate_data(ins.name), ins
            if name == "I_ERROR":
                self.loss_at.append(i)
            if name in NOISELESS_MEASURE:
                for q in sorted(
                    {t.value for t in ins.targets_copy() if not t.is_combiner}
                ):
                    self.product_at[q].append(i)
            if name in MEASURE:
                for t in ins.targets_copy():
                    self.meas_at[t.value].append(i)
                if ins.gate_args_copy():  # the readout flip is noise
                    keep = stim.CircuitInstruction(name, ins.targets_copy())
            elif name == "DETECTOR":
                n_det += 1
            elif name == "OBSERVABLE_INCLUDE":
                self.obs.append(n_det)
                n_det += 1
                keep = stim.CircuitInstruction("DETECTOR", ins.targets_copy())
            elif gate.is_noisy_gate and not gate.produces_measurements:
                keep = None  # noise; a noiseless MPP (stim's noisy gate) stays
            elif gate.is_two_qubit_gate:
                for t in ins.targets_copy():
                    self.two_at[t.value].append(i)
            if keep is None:
                self.pos.append(-1)
                continue
            # dropping noise can make two equal instructions adjacent, and stim
            # would merge them, breaking `pos`; a TICK keeps them apart
            if last is not None and _fuses(last, keep):
                self.base.append("TICK")
            self.pos.append(len(self.base))
            self.base.append(keep)
            last = keep
            if len(self.base) != self.pos[-1] + 1:
                raise RuntimeError(
                    f"stim merged instruction {i} ({keep.name}) into the one "
                    "before it: the splicer's positions would be off by one"
                )

    def build(self, layer: int, q: int, zero: bool) -> stim.Circuit:
        """
        Splice one loss into the base.

        Args:
            layer: The `I_ERROR` ordinal (layer) the atom is lost at.
            q: The lost atom.
            zero: True: its heralding readout reads 0 (reset in the measured
                basis); False: reset in the conjugate basis, it reads a coin.

        Returns:
            The noiseless circuit with atom `q` lost at `I_ERROR` #`layer`.

        """
        start = self.loss_at[layer]
        detect = next((i for i in self.meas_at[q] if i > start), None)
        end = len(self.flat) if detect is None else detect
        # edits by instruction of `flat`: cut gates are replaced; the erasure
        # goes before the first product measurement reading the atom, the reset
        # before its heralding measurement
        edits: dict[int, str] = {i: "cut" for i in self.two_at[q] if start < i < end}
        erase = next((i for i in self.product_at[q] if start < i < end), None)
        if erase is not None:
            edits[erase] = "erase"
        if detect is not None:
            edits[detect] = "reset"
        out, cursor = stim.Circuit(), 0
        for i in sorted(edits):
            out += self.base[cursor : self.pos[i]]
            cursor = self.pos[i]
            if edits[i] == "cut":
                out.append(self._cut_gate(i, q))
                cursor += 1
            elif edits[i] == "erase":  # maximally mixed: a Bell pair with aux
                out.append("R", [q, self.aux])
                out.append("H", [self.aux])
                out.append("CX", [self.aux, q])
            else:
                basis = BASIS[self.flat[i].name]
                out.append(RESET[basis] if zero else RESET[CONJUGATE[basis]], [q])
        return out + self.base[cursor:]

    def _cut_gate(self, i: int, q: int) -> stim.CircuitInstruction:
        """Return two-qubit gate `i` without its pairs on atom `q` (cached)."""
        if (i, q) not in self._cut:
            g = self.flat[i]
            ts = g.targets_copy()
            kept: list[stim.GateTarget] = []
            for a, b in zip(ts[::2], ts[1::2]):
                if q not in (a.value, b.value):
                    kept += [a, b]
            self._cut[i, q] = stim.CircuitInstruction(g.name, kept, g.gate_args_copy())
        return self._cut[i, q]
