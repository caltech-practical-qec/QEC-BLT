"""
Check where the ladder factor graph of each circuit in a folder is not exact.

Uses `alg_decoder.loss.diagnostics`; nothing is decoded. Each `<name>.stim` in
the folder or its subfolders (the `factor-graph-checks*` output folders aside),
smallest first, is stripped of its noise with its observables merged into one,
measured out so that every loss is heralded, given the noise of `--noise`
(written to `<out>/<sub>/<name>.noisy.stim`), built into its `DemContext` and
factor graph under the loss model of `CONFIG`, and checked; the findings go to
`<out>/<sub>/<name>.csv` (`rows`).

`--anti-commons` builds each DEM with anti-common nodes and writes to
`<folder>/factor-graph-checks-anti-commons` by default. `--max-qubits` leaves
out the larger circuits, whose DEM maps are slow to build.

Usage:

    python scripts/logic-factor-graphs/check_factor_graphs.py [folder] [--out DIR]
        [--noise CONFIG] [--max-qubits N] [--anti-commons]
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import stim
import yaml
from qec_atom.experiment import AtomicNoiseParams
from qec_atom.experiment.noise_model import (
    _inject_noise_to_block,
    _set_final_readout_noise,
)

from alg_decoder import config
from alg_decoder.dem_tools import stim_to_context
from alg_decoder.loss.correlation import correlate
from alg_decoder.loss.diagnostics import AVERAGE_KINDS, Diagnostics, diagnose
from alg_decoder.loss.graph import factor_graph

REPO = Path(__file__).resolve().parents[2]
NOISE = REPO / "deploy/conf/data/gross144_prod_onebit4_r12_dep1e-3_lossy_Z.yaml"
CONFIG = "loss_relay_vote_1ms_2026_11"
ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
COLUMNS = [
    "check",
    "kind",
    "wire",
    "other_wire",
    "mechanism",
    "location",
    "count",
    "max_diff",
]


def strip_noise(circuit: stim.Circuit) -> stim.Circuit:
    """The flattened circuit without noise channels or measurement flips."""
    out = stim.Circuit()
    for inst in circuit.flattened():
        gate = stim.gate_data(inst.name)
        if gate.produces_measurements:
            out.append(inst.name, inst.targets_copy())
        elif not gate.is_noisy_gate:
            out.append(inst)
    return out


def merge_observables(circuit: stim.Circuit) -> stim.Circuit:
    """
    The flat circuit with each observable in one `OBSERVABLE_INCLUDE` at the end.

    The include holds the XOR of the records the original includes name (a
    record named twice cancels). The DEM tools read one include per observable.
    """
    out = stim.Circuit()
    records: dict[int, set[int]] = {}  # observable -> its records, absolute
    for inst in circuit:
        if inst.name != "OBSERVABLE_INCLUDE":
            out.append(inst)
            continue
        k = int(inst.gate_args_copy()[0])
        for t in inst.targets_copy():
            if not t.is_measurement_record_target:
                raise ValueError(f"observable {k} includes a Pauli target: {t}")
            records.setdefault(k, set()).symmetric_difference_update(
                {out.num_measurements + t.value}
            )
    for k in sorted(records):
        targets = [
            stim.target_rec(m - out.num_measurements) for m in sorted(records[k])
        ]
        out.append("OBSERVABLE_INCLUDE", targets, [k])
    return out


def is_feedback(inst: stim.CircuitInstruction) -> bool:
    """A classically controlled gate: a Pauli-frame update, done in software."""
    return any(
        t.is_measurement_record_target or t.is_sweep_bit_target
        for t in inst.targets_copy()
    )


def measure_out(circuit: stim.Circuit) -> stim.Circuit:
    """
    The circuit with every loss heralded.

    A qubit that may have been lost (gated or reset since its last single-qubit
    measurement) is measured before a reset of it, in the reset's basis (the
    reset discards the qubit in that basis anyway), and at the end, in Z. These
    measurements go into no detector; every later record lookback is renumbered
    to read the measurement it read before. An `MPP` heralds no loss and a
    feedback gate is a frame update: neither changes whether a qubit may be
    lost. A SWAP moves its qubits' states, as `inject_noise_atomic` reads it.
    """
    out = stim.Circuit()
    may_be_lost: set[int] = set()
    new_index: list[int] = []  # per measurement of `circuit`, its index in `out`
    for inst in circuit:
        gate = stim.gate_data(inst.name)
        targets = [
            stim.target_rec(new_index[len(new_index) + t.value] - out.num_measurements)
            if t.is_measurement_record_target
            else t
            for t in inst.targets_copy()
        ]
        inst = stim.CircuitInstruction(inst.name, targets, inst.gate_args_copy())
        qubits = [t.value for t in targets if t.is_qubit_target]
        if gate.is_reset and not gate.produces_measurements:
            lost = [q for q in qubits if q in may_be_lost]
            if lost:
                out.append("M" + inst.name[1:], lost)  # R -> M, RX -> MX, RY -> MY
        if gate.produces_measurements:
            n = len(inst.target_groups())
            new_index += range(out.num_measurements, out.num_measurements + n)
        out.append(inst)
        if inst.name == "MPP" or is_feedback(inst):
            continue
        if inst.name == "SWAP":
            for a, b in zip(qubits[::2], qubits[1::2]):
                in_a, in_b = a in may_be_lost, b in may_be_lost
                may_be_lost -= {a, b}
                may_be_lost |= {q for q, moved in ((a, in_b), (b, in_a)) if moved}
        elif gate.produces_measurements and not gate.is_reset:
            may_be_lost -= set(qubits)
        elif gate.is_unitary or gate.is_reset:
            may_be_lost |= set(qubits)
    if may_be_lost:
        out.append("TICK")
        out.append("M", sorted(may_be_lost))
    return out


def inject_noise(circuit: stim.Circuit, params: AtomicNoiseParams) -> stim.Circuit:
    """
    QEC-Atom's `inject_noise_atomic` on a flat circuit with `MPP`s and feedback.

    `inject_noise_atomic` refuses both. Each run between two `MPP`s gets its
    noise from QEC-Atom's block injector, the qubits holding a state carried
    across; every `MPP` stays noiseless and lossless. A feedback gate gets no
    noise, no loss and no time: it passes the injector as a tagged no-op and is
    put back after. The last single-qubit measurement takes the final-readout
    noise.

    Raises:
        ValueError: If an `MPP` follows a gate without a TICK between them
            (the step's idle noise would be split across two runs), or the
            circuit's last measurement is an `MPP`.

    """
    noisy, run = stim.Circuit(), stim.Circuit()
    active: set[int] = set()  # the qubits holding a state
    feedback: dict[str, stim.CircuitInstruction] = {}  # placeholder tag -> gate
    for inst in circuit:
        if is_feedback(inst):
            tag = f"feedback-{len(feedback)}"
            feedback[tag] = inst
            inst = stim.CircuitInstruction("SHIFT_COORDS", [], [], tag=tag)
        if inst.name != "MPP":
            run.append(inst)
            continue
        work = [i for i in run if i.name not in ANNOTATIONS]
        if work and work[-1].name != "TICK":
            raise ValueError(f"an MPP after {work[-1].name}, not after a TICK")
        block, active = _inject_noise_to_block(run, params, active)
        noisy += block
        noisy.append(inst)
        active |= {t.value for t in inst.targets_copy() if not t.is_combiner}
        run = stim.Circuit()
    block, _ = _inject_noise_to_block(run, params, active)
    noisy += block
    last = [i for i in noisy if stim.gate_data(i.name).produces_measurements][-1:]
    if last and last[0].name == "MPP":
        raise ValueError("the circuit ends on an MPP: measure its atoms out first")
    out = stim.Circuit()
    for inst in _set_final_readout_noise(noisy, params.p_data_meas):
        out.append(feedback.get(inst.tag, inst))
    return out


def check(
    circuit: stim.Circuit, anti_commons: bool = False
) -> tuple[Diagnostics, dict[str, float | int | None]]:
    """
    The findings on a noisy circuit's factor graph, and its sizes; with
    `anti_commons`, its DEM built with anti-common nodes (`ladder`).
    """
    dem = stim_to_context(circuit, anti_commons=anti_commons)
    loss_model = config.named(CONFIG).decoder.loss_model
    # built as the decoder builds it, for its logged warnings; the graph does not
    # keep the ladder it runs, so the checks rebuild it
    graph = factor_graph(dem, loss_model)
    lad, corr = correlate(dem) if loss_model.correlation_patches else (dem, None)
    diag = diagnose(dem, lad, corr)
    sizes: dict[str, float | int | None] = {
        "wires": graph.num_wires,
        "anti_commons": graph.num_anti,
        "loss_mechanisms": int(dem.num_mech - dem.num_mech_pauli),
        "correlated_pairs": 0 if corr is None else corr.num_pairs,
        "unheralded_loss": int(dem.num_unheralded_loss),
    }
    return diag, sizes


def rows(
    diag: Diagnostics, sizes: dict[str, float | int | None]
) -> list[dict[str, object]]:
    """
    The CSV rows of one circuit: summary rows (`check` "summary"), then one row
    per finding.

    Columns: `check` (summary, degenerate, inexact_average, multi_patch,
    shared_gate_cell); `kind` (a summary's quantity, or an average's node kind);
    `wire`; `other_wire` (a multi_patch's second); `mechanism` (index among the
    loss mechanisms); `location` (a shared_gate_cell's); `count` (nodes,
    locations, pairs, pair ends, or a summary's value); `max_diff` (an inexact
    average's largest p_{e,k} less its smallest; per kind on a summary row).
    """

    def summary(kind: str, count: object, max_diff: object = None) -> dict[str, object]:
        return {"check": "summary", "kind": kind, "count": count, "max_diff": max_diff}

    out = [summary(k, v) for k, v in sizes.items()]
    out.append(summary("degenerate_mechanisms", len(diag.degenerate)))
    for kind in AVERAGE_KINDS:  # each node kind counted on its own
        spreads = [a.max_diff for a in diag.inexact if a.kind == kind]
        out.append(summary(f"averaged_{kind}", diag.num_averages[kind]))
        out.append(summary(f"inexact_{kind}", len(spreads), max(spreads, default=None)))
    out.append(summary("multi_patch_wire_pairs", len(diag.multi_patch)))
    out.append(summary("girth", diag.girth))  # empty: the patch graph is a forest
    out.append(summary("shared_gate_cells", len(diag.shared_cells)))
    out += [
        {
            "check": "degenerate",
            "wire": d.wire,
            "mechanism": d.mech,
            "count": d.num_nodes,
        }
        for d in diag.degenerate
    ]
    out += [
        {
            "check": "inexact_average",
            "kind": a.kind,
            "wire": a.wire,
            "mechanism": a.mech,
            "count": a.num_locs,
            "max_diff": a.max_diff,
        }
        for a in diag.inexact
    ]
    out += [
        {"check": "multi_patch", "wire": a, "other_wire": b, "count": n}
        for a, b, n in diag.multi_patch
    ]
    out += [
        {"check": "shared_gate_cell", "location": loc, "count": n}
        for loc, n in diag.shared_cells
    ]
    return out


def main() -> None:
    """Check every circuit of the folder (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "folder", nargs="?", default=REPO / "external-circuits", type=Path
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="default: <folder>/factor-graph-checks[-anti-commons]",
    )
    parser.add_argument("--noise", type=Path, default=NOISE, help="a data config")
    parser.add_argument(
        "--max-qubits", type=int, help="skip the circuits with more qubits"
    )
    parser.add_argument(
        "--anti-commons",
        action="store_true",
        help="build the DEMs with anti-common nodes (a suffix error on one node)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    suffix = "-anti-commons" if args.anti_commons else ""
    out_dir = args.out or args.folder / f"factor-graph-checks{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    noise = AtomicNoiseParams(**yaml.safe_load(args.noise.read_text())["noise"])

    # smallest first: a DEM map's build time grows fast with size
    outputs = [out_dir.resolve()]
    outputs += [p.resolve() for p in args.folder.glob("factor-graph-checks*")]
    circuits = []
    for path in args.folder.rglob("*.stim"):
        if any(path.resolve().is_relative_to(o) for o in outputs):
            continue
        circuit = stim.Circuit.from_file(path)
        if args.max_qubits is None or circuit.num_qubits <= args.max_qubits:
            circuits.append((circuit.num_qubits, len(circuit.flattened()), path))
    for _, _, path in sorted(circuits):
        rel = path.relative_to(args.folder)
        logging.info("%s", rel)
        noiseless = measure_out(
            merge_observables(strip_noise(stim.Circuit.from_file(path)))
        )
        noisy = inject_noise(noiseless, noise)
        out = out_dir / rel.parent
        out.mkdir(parents=True, exist_ok=True)
        noisy.to_file(out / f"{path.stem}.noisy.stim")
        diag, sizes = check(noisy, args.anti_commons)
        with open(out / f"{path.stem}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows(diag, sizes))


if __name__ == "__main__":
    main()
