"""
Draw the study's shards: per weight bin, rounds of one shot per weight, with
their drawn mechanisms (`scripts.shot_weight.weight`).

    python -m scripts.shot_weight.sample --rounds 2000
    python -m scripts.shot_weight.sample --loss --rounds 20000 --shard-rounds 400

One shard per bin and round range; a shard already written is skipped. A
later range replays the sampler from its seed, so a round does not depend on
how the rounds were cut into shards. Without `--loss`, each bin is checked:
the decoder's DEM equals the sampled one, and no move of the weight search
flips an observable. `--loss` draws shots with atom loss (`loss_design`,
`loss_model`), each shard's labels checked to reproduce its shots. CPU only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import stim

from scripts.shot_weight import loss_design, loss_model, store, weight


def check_decoder_dem(circuit: stim.Circuit, check: Any, probs: Any) -> None:
    """
    Raise unless the decoder decodes on the sampled model.

    Args:
        circuit: the bin's noisy circuit.
        check: the sampled DEM's check matrix (`weight.dem_check_matrix`).
        probs: its mechanisms' probabilities.

    Raises:
        ValueError: If the decoder's DEM of the circuit has other columns or
            other priors.

    """
    from alg_decoder import problem

    ctx = problem.circuit_dem(circuit)
    n_mech = int(ctx.num_mech_pauli)
    if (
        ctx.H_csr.shape[1] != n_mech
        or n_mech != check.shape[1]
        or (sp.csc_matrix(ctx.H_csr) != check).nnz
        or np.abs(np.asarray(ctx.pauli_p, dtype=np.float64) - probs).max() > 1e-12
    ):
        raise ValueError("the decoder's DEM of the bin is not the sampled one")


def draw_loss(
    a: argparse.Namespace, ranges: list[tuple[int, int]], design: Any = loss_design
) -> None:
    """Draw the shards asked for with atom loss (`loss_design` by default)."""
    root = a.root or design.ROOT
    move_set = None
    for lo in a.bins or design.bins():
        if lo not in design.bins():
            raise SystemExit(f"{lo} is not a bin of the design ({design.bins()})")
        todo = []
        for start, stop in ranges:
            name = store.shard_name(a.basis, lo, start, stop, design)
            if (root / "shots" / f"{name}.npz").exists():
                print(f"skip {name}.npz (written)", flush=True)
            else:
                todo.append((start, stop, name))
        if not todo:
            continue
        t0 = time.perf_counter()
        p, p_loss = design.rate(lo), design.loss_rate(lo)
        seed = design.seed(a.basis, lo) if a.seed is None else a.seed + lo
        # the model checks the decoder's Pauli columns against the sampled DEM
        model = loss_model.LossDem.of(design.experiment(a.basis, lo).circuit)
        if move_set is None:
            move_set = model.move_set()  # the same tables at every rate
        r = design.draw_rounds(model, move_set, lo, seed, todo[-1][1])
        loss_model.check_batch(model, r.shots)
        for start, stop, name in todo:
            rows = np.arange(start * design.BIN, stop * design.BIN)
            shots = r.shots.take(rows)
            meta = {
                "name": name,
                "basis": a.basis,
                "per": p,
                "p_loss": p_loss,
                "weight_bin": lo,
                "width": design.BIN,
                "rounds": [start, stop],
                "seed": seed,
                "chunk": design.CHUNK_SHOTS,
                "draws": r.draws,
                "dropped_free": r.dropped,
                "stim": stim.__version__,
                "loss": True,
            }
            store.LossShard(
                det=shots.det,
                obs=shots.obs,
                pauli=shots.pauli,
                weight=r.weight[rows],
                drawn=np.diff(shots.pauli.indptr).astype(np.int64),
                meta=meta,
                lost=shots.lost,
                locations=shots.locations,
                coins=shots.coins,
                atoms=shots.atoms,
                absorbed=r.absorbed[rows],
                in_class=r.in_class[rows],
            ).save(root / "shots" / f"{name}.npz")
            line = {
                "shard": name,
                "bin": lo,
                "p": p,
                "shots": len(rows),
                "draws": r.draws,
                "dropped_free": r.dropped,
                "atoms_mean": round(float(shots.atoms.mean()), 1),
                "out_of_class": int((~r.in_class[rows]).sum()),
                "s": round(time.perf_counter() - t0, 1),
            }
            print(json.dumps(line), flush=True)


def main() -> None:
    """Draw the shards asked for."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--basis", choices=weight.BASES, default="Z")
    ap.add_argument("--bins", type=int, nargs="*", help="lowest weights; default all")
    ap.add_argument("--rounds", type=int, required=True, help="draw rounds up to this")
    ap.add_argument("--from-round", type=int, default=0)
    ap.add_argument("--shard-rounds", type=int, help="rounds a shard; default one")
    ap.add_argument("--seed", type=int, help="default: the design's")
    ap.add_argument("--root", type=Path, help="default: the design's")
    ap.add_argument("--loss", action="store_true", help="the part with atom loss")
    a = ap.parse_args()
    try:
        ranges = weight.round_ranges(a.from_round, a.rounds, a.shard_rounds)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if a.loss:
        draw_loss(a, ranges)
        return
    a.root = a.root or weight.ROOT
    a.seed = weight.SEED if a.seed is None else a.seed
    reference = move_set = None
    for lo in a.bins or weight.bins():
        if lo not in weight.bins():
            raise SystemExit(f"{lo} is not a bin of the design ({weight.bins()})")
        todo = []
        for start, stop in ranges:
            name = store.shard_name(a.basis, lo, start, stop)
            if (a.root / "shots" / f"{name}.npz").exists():
                print(f"skip {name}.npz (written)", flush=True)
            else:
                todo.append((start, stop, name))
        if not todo:
            continue
        t0 = time.perf_counter()
        p = weight.rate(lo)
        circuit = weight.experiment(a.basis, p).circuit
        dem = weight.noisy_dem(circuit)
        check = weight.dem_check_matrix(dem)
        if reference is None or move_set is None:
            reference, move_set = check, weight.build_move_set(check)
            # the search reads detectors only; the moves are the same at every rate
            weight.check_moves_keep_observables(dem, move_set)
        elif (check != reference).nnz:
            raise SystemExit(f"bin {lo}: the DEM at p={p} has another check matrix")
        check_decoder_dem(circuit, check, weight.dem_probabilities(dem))
        r = weight.draw_rounds(dem, move_set, lo, a.seed + lo, todo[-1][1])
        for start, stop, name in todo:
            rows = slice(start * weight.BIN, stop * weight.BIN)
            meta = {
                "name": name,
                "basis": a.basis,
                "per": p,
                "weight_bin": lo,
                "width": weight.BIN,
                "rounds": [start, stop],
                "seed": a.seed + lo,
                "chunk": weight.CHUNK_SHOTS,
                "draws": r.draws,
                "stim": stim.__version__,
            }
            store.Shard(
                det=r.det[rows],
                obs=r.obs[rows],
                pauli=r.pauli[rows],
                weight=r.weight[rows],
                drawn=r.drawn[rows],
                meta=meta,
            ).save(a.root / "shots" / f"{name}.npz")
            line = {
                "shard": name,
                "bin": lo,
                "p": p,
                "shots": rows.stop - rows.start,
                "draws": r.draws,
                "drawn_mean": round(float(r.drawn[rows].mean()), 2),
                "s": round(time.perf_counter() - t0, 1),
            }
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
