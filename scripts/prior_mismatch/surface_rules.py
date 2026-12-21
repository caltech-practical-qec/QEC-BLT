"""
The two lost-readout rules on the rotated surface code, decoded by most likely error.

Shots are drawn (`oracle_arms.draw_shot`) on a rotated surface-code Z memory without
teleportation under the study's noise at `--per`. The decoder is told the true loss
locations and has the linear approximation's priors under two models: ED
(erase-determined, `model.OurModel`) and RO (the random outcome of earlier work), the
same with the flip phi of every lost readout added to the gauge span. Both are decoded
by one most-likely-error decoder, a min-weight MILP over F2 (HiGHS through scipy) on
the Pauli mechanisms merged modulo the span plus the span's basis at weight 0, solved
with the observable forced to 0 and to 1. Ties count as half a failure; a shot whose
two models have the same span is decoded once.

`run` writes runs/prior_mismatch/surface_rules/<point>/block_<n>.npz and resumes at the
blocks not yet written; `summary` pools them into data/surface_rules.json: per point,
the failures under each rule, the shots whose models differ, and the ratio RO / ED with
its 95% interval.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from scripts.prior_mismatch import census, gauge, points
from scripts.prior_mismatch.oracle_arms import _save, draw_shot

ROOT = points.ROOT / "surface_rules"
OUT = Path(__file__).parent / "data" / "surface_rules.json"
SEED = 20261206
BLOCK = 200
TIE = 1e-6  # objectives closer than this are equally likely answers
_W: dict[str, Any] = {}


def tag(distance: int, rounds: int, per: float) -> str:
    """A point's directory name."""
    return f"surface_d{distance}_z_r{rounds}_standard_dep{per:g}"


def write_circuit(distance: int, rounds: int, per: float) -> Path:
    """Put a point's noisy circuit in its directory, unless it is there."""
    from qec_atom.codes.standard_codes import rotated_surface_code
    from qec_atom.experiment import (
        AtomicNoiseParams,
        MemoryCircuitParams,
        build_full_shot_context,
    )

    path = ROOT / tag(distance, rounds, per) / "noisy_circuit.stim"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ctx = build_full_shot_context(
            rotated_surface_code(distance),
            MemoryCircuitParams(
                memory_basis="Z",
                num_rounds=rounds,
                circuit_type="standard",
            ),
            AtomicNoiseParams(**points.noise(per)),
        )
        ctx.circuit.to_file(str(path))
    return path


def flips(det: Any) -> list[int]:
    """Per measurement, its flip phi: the detectors and observables that contain it."""
    out = [0] * det.num_measurements
    for i, rec in enumerate(det.records):
        for m in rec:
            out[m] ^= 1 << i
    return out


def _bits(v: int) -> list[int]:
    out = []
    while v:
        low = v & -v
        out.append(low.bit_length() - 1)
        v ^= low
    return out


def mle(
    weights: npt.NDArray[np.float64],
    cols: list[int],
    free: list[int],
    syndrome: int,
    n_det: int,
) -> tuple[float, float]:
    """
    The least total weight that explains a syndrome, with the observable forced.

    Args:
        weights: each column's weight, log((1 - p) / p).
        cols: the columns' signatures (detectors, then the one observable).
        free: the gauge span's basis, at weight 0.
        syndrome: the detectors that fired.
        n_det: the number of detectors.

    Returns:
        The least weight with the observable 0 and with it 1 (inf when none).

    """
    every = cols + free
    rows, cidx = [], []
    for j, v in enumerate(every):
        on = _bits(v)
        rows += on
        cidx += [j] * len(on)
    n_rows, n_cols = n_det + 1, len(every)
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cidx)), shape=(n_rows, n_cols))
    nnz = np.asarray((a != 0).sum(axis=1)).ravel()
    slack = sp.diags(-2.0 * np.ones(n_rows))
    a_full = sp.hstack([a, slack]).tocsr()
    cost = np.concatenate([weights, np.zeros(len(free) + n_rows)])
    lower = np.zeros(n_cols + n_rows)
    upper = np.concatenate([np.ones(n_cols), np.ceil(nnz / 2.0)])
    integrality = np.ones(n_cols + n_rows)
    target = np.array([(syndrome >> i) & 1 for i in range(n_det)] + [0], float)
    out = []
    for b in (0, 1):
        target[-1] = b
        res = milp(
            cost,
            constraints=LinearConstraint(a_full, target, target),
            integrality=integrality,
            bounds=Bounds(lower, upper),
            options={"mip_rel_gap": 0.0, "time_limit": 600.0},
        )
        if res.status == 0:
            out.append(float(res.fun))
        elif res.status == 2:  # infeasible
            out.append(math.inf)
        else:
            raise RuntimeError(f"the MILP stopped: {res.message}")
    return out[0], out[1]


def model_columns(
    point: census.Point, span: gauge.GaugeSpan
) -> tuple[npt.NDArray[np.float64], list[int], list[int]]:
    """The decoder's columns under a gauge span: merged classes, then the free basis."""
    merged, _ = point.model.merged(point.model.classes(span))
    sigs = list(merged)
    p = np.array([merged[s] for s in sigs])
    return np.log((1 - p) / p), sigs, list(span.basis.values())


def failure(objs: tuple[float, float], obs: int) -> float:
    """1 if the decoder's answer is wrong, 1/2 for a tie, 0 if right."""
    o0, o1 = objs
    if math.isinf(o0) and math.isinf(o1):
        raise AssertionError("no explanation of the syndrome")
    if abs(o0 - o1) <= TIE:
        return 0.5
    return float((0 if o0 < o1 else 1) != obs)


def _init(dem_dir: str) -> None:
    try:
        _W["point"] = census.Point.load(dem_dir)
        _W["phi"] = flips(_W["point"].detectors)
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def _block(task: tuple[str, int, int, int, int, int]) -> str:
    if "error" in _W:
        raise _W["error"]
    out, block, n, distance, rounds, per_key = task
    if Path(out).exists():
        return out
    point, phi, t0 = _W["point"], _W["phi"], time.time()
    n_det = point.detectors.num_detectors
    rec = {k: np.zeros(n) for k in ("fail_ed", "fail_ro")}
    meta = {k: np.zeros(n, np.int64) for k in ("nlocs", "differ", "obs")}
    for s in range(n):
        rng = census.shot_rng(SEED, distance, rounds, per_key, block, s)
        shot, data = draw_shot(point, rng, 1.0)
        syndrome = sum(1 << int(i) for i in np.flatnonzero(data.det_values[0]))
        obs = int(np.asarray(data.obs[0])[0])
        span_ed = shot.span
        span_ro = gauge.GaugeSpan(
            [*span_ed.basis.values(), *(phi[m] for m in np.flatnonzero(shot.meas_lost))]
        )
        f_ed = failure(mle(*model_columns(point, span_ed), syndrome, n_det), obs)
        differ = span_ro.rank != span_ed.rank
        f_ro = (
            failure(mle(*model_columns(point, span_ro), syndrome, n_det), obs)
            if differ
            else f_ed
        )
        rec["fail_ed"][s], rec["fail_ro"][s] = f_ed, f_ro
        meta["nlocs"][s], meta["differ"][s], meta["obs"][s] = (
            len(shot.locs),
            differ,
            obs,
        )
    _save(Path(out), **rec, **meta, seconds=np.array(time.time() - t0))
    return out


def run(args: argparse.Namespace) -> None:
    """Decode a point's shots under both rules, block by block."""
    circuit = write_circuit(args.distance, args.rounds, args.per)
    if census.Point.load(circuit.parent).detectors.num_observables != 1:
        raise SystemExit("a one-observable memory is expected")
    out = circuit.parent
    per_key = round(args.per * 1e6)
    tasks = [
        (str(out / f"block_{b:05d}.npz"), b, BLOCK, args.distance, args.rounds, per_key)
        for b in range(math.ceil(args.shots / BLOCK))
        if not (out / f"block_{b:05d}.npz").exists()
    ]
    print(f"[surface_rules] {out.name}: {len(tasks)} blocks of {BLOCK}", flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(str(out),)) as pool:
        for i, done in enumerate(pool.imap_unordered(_block, tasks)):
            print(
                f"[surface_rules] {i + 1}/{len(tasks)} {Path(done).name} "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    print("SURFACE_RULES DONE", flush=True)


def ratio_interval(
    pairs: Counter[tuple[float, float]], draws: int = 200_000, seed: int = 0
) -> tuple[float, float, float]:
    """
    RO / ED failures and the 95% interval of the ratio over the paired outcomes.

    The four outcomes of whole failures, (ED, RO) in {0, 1}^2, hold their 1/2 of
    the Dirichlet whether seen or not; a tie's outcomes only where seen.
    """
    keys = sorted(set(pairs) | {(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)})
    n = np.array([pairs[k] for k in keys], float)
    ed = np.array([k[0] for k in keys])
    ro = np.array([k[1] for k in keys])
    w = np.random.default_rng(seed).dirichlet(n + 0.5, size=draws)
    r = (w @ ro) / (w @ ed)
    return float((n @ ro) / (n @ ed)), *np.quantile(r, [0.025, 0.975]).tolist()


def summary(_: argparse.Namespace) -> None:
    """Pool each point's blocks into data/surface_rules.json."""
    table = {}
    for d in sorted(ROOT.glob("surface_*")):
        blocks = sorted(d.glob("block_*.npz"))
        if not blocks:
            continue
        z = [np.load(b) for b in blocks]
        ed = np.concatenate([b["fail_ed"] for b in z])
        ro = np.concatenate([b["fail_ro"] for b in z])
        differ = np.concatenate([b["differ"] for b in z]).astype(bool)
        pairs = Counter(zip(ed.tolist(), ro.tolist(), strict=True))
        ratio, lo, hi = ratio_interval(pairs)
        table[d.name] = {
            "shots": int(len(ed)),
            "shots_models_differ": int(differ.sum()),
            "failures_erase_determined": float(ed.sum()),
            "failures_random_outcome": float(ro.sum()),
            "only_random_outcome_fails": float(np.clip(ro - ed, 0, None).sum()),
            "only_erase_determined_fails": float(np.clip(ed - ro, 0, None).sum()),
            "ratio": round(ratio, 4),
            "ratio_95": [round(lo, 4), round(hi, 4)],
            "seconds": float(sum(float(b["seconds"]) for b in z)),
        }
    OUT.write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))


def main() -> None:
    """Run a point, or pool the points."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("run", "summary"))
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--per", type=float, default=0.004)
    ap.add_argument("--shots", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"run": run, "summary": summary}[a.what](a)


if __name__ == "__main__":
    main()
