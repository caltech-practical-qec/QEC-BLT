"""
Every pair of loss locations against its exact model, up to the circuit's automorphisms.

Check every loss location and every pair of locations on two wires against the exact
model (coverage, reachable and extra directions, missing Pauli mechanisms), one per
class under the qubit relabellings that map the memory circuit onto itself.

`automorphisms` finds the relabellings that map each instruction's targets and the set
of detectors onto themselves. A pair's result (the checks of `gauge_scan.shot_record`
and `n_new`) is that of every image of the pair. Pairs on one wire are a single loss.

Phases (per memory; `--per` picks the circuit, which the results do not depend on),
writing under runs/prior_mismatch/pair_census/<basis>/:

  plan     the automorphisms, the location classes and every pair class with the
           number of pairs it stands for (plan.npz).
  singles  one location of each class (singles.npz).
  check    pair classes [A, B) of the plan (pairs/range_<A>_<B>.npz).
  summary  the counts, weighted by the locations or pairs each class stands for, each
           pair against its two locations' singles: data/pair_census_<basis>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch import census, gauge, gauge_excess, points
from scripts.prior_mismatch.losses import LossEvents, _LossInstruction
from scripts.prior_mismatch.oracle_arms import _save

Array = npt.NDArray[np.int64]
FIELDS = ("status", "extra", "costly", "logical_ours", "logical_exact", "n_new")
DATA = Path(__file__).resolve().parent / "data"
_W: dict[str, Any] = {}


def out_dir(basis: str) -> Path:
    """The memory's directory of this census."""
    return points.ROOT / "pair_census" / basis


def automorphisms(circuit: stim.Circuit) -> Array:
    """
    The qubit relabellings that map `circuit` onto itself.

    Each is grown from one seed through the two-qubit gates (in an instruction a qubit
    has at most one partner) and kept if every instruction's targets and the set of
    detectors map onto themselves.

    Returns:
        `[n_automorphism, n_qubit]`, the image of each qubit; the identity included.

    """
    flat = circuit.flattened()
    n_q = flat.num_qubits
    ops: list[tuple[bool, list[int]]] = []
    meas: list[tuple[int, int]] = []
    dets: list[frozenset[int]] = []
    partner: list[list[tuple[int, int]]] = [[] for _ in range(n_q)]
    for ins in flat:
        if ins.name in ("QUBIT_COORDS", "TICK", "SHIFT_COORDS", "OBSERVABLE_INCLUDE"):
            continue
        if ins.name == "DETECTOR":
            dets.append(frozenset(len(meas) + t.value for t in ins.targets_copy()))
            continue
        ts = [t.value for t in ins.targets_copy()]
        data = stim.gate_data(ins.name)
        ops.append((data.is_two_qubit_gate, ts))
        if data.is_two_qubit_gate:
            for a, b in zip(ts[::2], ts[1::2], strict=True):
                partner[a].append((len(ops) - 1, b))
                partner[b].append((len(ops) - 1, a))
        if data.produces_measurements:
            meas += [(len(ops) - 1, q) for q in ts]
    pmap: list[dict[int, int]] = [{} for _ in ops]
    for k, (two, ts) in enumerate(ops):
        if two:
            for a, b in zip(ts[::2], ts[1::2], strict=True):
                pmap[k][a], pmap[k][b] = b, a
    meas_index = {m: j for j, m in enumerate(meas)}
    det_set = set(dets)

    def grow(q0: int, q1: int) -> list[int] | None:
        pi, stack = {q0: q1}, [q0]
        while stack:
            q = stack.pop()
            for k, p in partner[q]:
                p2 = pmap[k].get(pi[q])
                if p2 is None:
                    return None
                if p in pi:
                    if pi[p] != p2:
                        return None
                else:
                    pi[p] = p2
                    stack.append(p)
        if len(pi) != n_q or len(set(pi.values())) != n_q:
            return None
        return [pi[q] for q in range(n_q)]

    def maps_onto_itself(perm: list[int]) -> bool:
        for two, ts in ops:
            if two:
                pairs = set(zip(ts[::2], ts[1::2], strict=True))
                if {(perm[a], perm[b]) for a, b in pairs} != pairs:
                    return False
            elif {perm[q] for q in ts} != set(ts):
                return False
        image = [meas_index.get((k, perm[q])) for k, q in meas]
        if any(m is None for m in image):
            return False
        return all(frozenset(image[m] for m in d) in det_set for d in dets)

    q0 = next(q for q in range(n_q) if partner[q])
    found = [
        perm
        for q1 in range(n_q)
        if (perm := grow(q0, q1)) is not None and maps_onto_itself(perm)
    ]
    return np.array(found, np.int64)


def location_maps(point: census.Point, qperm: Array) -> tuple[Array, Array]:
    """
    Each location's image under each automorphism, and one slot of each location.

    A slot is one target of an `I_ERROR`; its image is the same instruction's slot on
    the target's image (the automorphism maps the instruction's targets onto
    themselves).
    """
    where: dict[tuple[int, int], int] = {}
    line_q = []
    for li, line in enumerate(point.sites.lines):
        if isinstance(line, _LossInstruction) and line.name == "I_ERROR":
            for j, q in enumerate(line.targets):
                where[(li, q)] = line.first + j
                line_q.append((li, q))
    if len(line_q) != len(point.sites.slot_p):
        raise AssertionError("the slots are not the I_ERROR targets")
    slot_perm = np.array(
        [[where[(li, int(g[q]))] for li, q in line_q] for g in qperm], np.int64
    )
    loc_of = point.model.target_loc
    n_loc = len(point.model.loc_meas)
    slot_of = np.full(n_loc, -1, np.int64)
    for s, lo in enumerate(loc_of.tolist()):
        if lo >= 0 and slot_of[lo] < 0:
            slot_of[lo] = s
    if (slot_of < 0).any():
        raise AssertionError("a location has no slot")
    loc_perm = loc_of[slot_perm[:, slot_of]]
    if (loc_perm < 0).any() or any(len(set(p.tolist())) != n_loc for p in loc_perm):
        raise AssertionError("an automorphism does not map locations onto locations")
    return loc_perm, slot_of


def pair_classes(loc_perm: Array, wire: Array) -> tuple[Array, Array, Array]:
    """
    One pair of each class of pairs on two wires, and the pairs each class stands for.

    Returns:
        `(classes [n, 2], weight [n], rep [n_loc])`: a class's pair has the first
        location its class's representative; `rep` gives each location's.

    """
    n_g, n_loc = loc_perm.shape
    rep = np.full(n_loc, -1, np.int64)
    to_rep = np.full(n_loc, -1, np.int64)  # an automorphism taking it to rep
    for lo in range(n_loc):
        if rep[lo] < 0:
            for g in range(n_g):
                y = loc_perm[g, lo]
                if rep[y] < 0:
                    rep[y] = lo
            for g in range(n_g):
                y = loc_perm[g, lo]
                if to_rep[y] < 0:
                    to_rep[y] = int(np.flatnonzero(loc_perm[:, y] == lo)[0])
    if (np.bincount(rep)[np.unique(rep)] != n_g).any():
        raise AssertionError("the automorphisms do not act freely on the locations")
    keys = []
    for a in np.unique(rep):
        b = np.arange(n_loc)
        b = b[wire[b] != wire[a]]
        a2 = loc_perm[to_rep[b], a]  # the pair (b, a) moved so that b is its rep
        k1 = a * n_loc + b
        k2 = rep[b] * n_loc + a2
        keys.append(np.minimum(k1, k2))
    uniq = np.unique(np.concatenate(keys))
    classes = np.stack([uniq // n_loc, uniq % n_loc], axis=1)
    weight = np.zeros(len(classes), np.int64)
    for g in range(n_g):  # the distinct images of each class's pair
        x, y = loc_perm[g, classes[:, 0]], loc_perm[g, classes[:, 1]]
        img = np.minimum(x, y) * n_loc + np.maximum(x, y)
        weight += img == np.minimum(classes[:, 0], classes[:, 1]) * n_loc + np.maximum(
            classes[:, 0], classes[:, 1]
        )
    weight = n_g // weight  # orbit size: n_g over the pair's stabilizer
    _, size = np.unique(wire, return_counts=True)
    on_two = n_loc * (n_loc - 1) // 2 - int((size * (size - 1) // 2).sum())
    if int(weight.sum()) != on_two:
        raise AssertionError(
            f"the classes stand for {weight.sum()} pairs, not {on_two}"
        )
    return classes, weight, rep


def check_slots(point: census.Point, n_det: int, slots: Array) -> tuple[int, ...]:
    """The census result of the loss of these slots (`FIELDS`)."""
    ev = LossEvents(np.sort(np.asarray(slots, np.int64)), np.zeros(0, np.int64))
    try:
        shot = point.models(ev)
    except AssertionError as err:
        return (2 if "shift" in str(err) else 3, 0, 0, 0, 0, -1)
    exact = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
    if not all(v in shot.span for v in exact.basis.values()):
        return (1, 0, 0, 0, 0, -1)
    e = gauge_excess.excess(shot, n_det)
    n_new = len(point.shift(shot).new)
    return (0, e.extra, e.costly, e.logical_ours, e.logical_exact, n_new)


def _init(dem_dir: str, slot_of: Array) -> None:
    _W["point"] = census.Point.load(dem_dir)
    _W["n_det"] = int(points.load_context(dem_dir).num_detectors)
    _W["slot_of"] = slot_of


def _check(pair: tuple[int, ...]) -> tuple[int, ...]:
    slots = _W["slot_of"][np.asarray(pair, np.int64)]
    return check_slots(_W["point"], _W["n_det"], slots)


def run_plan(args: argparse.Namespace) -> None:
    """The automorphisms, the location classes and the pair classes."""
    t0 = time.time()
    d = points.dem_dir(args.basis, args.per)
    point = census.Point.load(d)
    qperm = automorphisms(stim.Circuit.from_file(str(d / "noisy_circuit.stim")))
    loc_perm, slot_of = location_maps(point, qperm)
    classes, weight, rep = pair_classes(loc_perm, point.model.loc_meas)
    n_loc = loc_perm.shape[1]
    out = out_dir(args.basis)
    out.mkdir(parents=True, exist_ok=True)
    _save(
        out / "plan.npz",
        qubit_perm=qperm,
        loc_perm=loc_perm,
        slot_of=slot_of,
        rep=rep,
        classes=classes,
        weight=weight,
    )
    on_two = int(weight.sum())
    print(
        f"[plan] {args.basis}: {len(qperm)} automorphisms, {n_loc} locations in "
        f"{len(np.unique(rep))} classes, {len(classes):,} pair classes standing for "
        f"{on_two:,} pairs on two wires ({time.time() - t0:.0f} s)",
        flush=True,
    )


def _plan(basis: str) -> Any:
    return np.load(out_dir(basis) / "plan.npz")


def run_singles(args: argparse.Namespace) -> None:
    """One location of each class, alone."""
    plan = _plan(args.basis)
    reps = np.unique(plan["rep"])
    d = str(points.dem_dir(args.basis, args.per))
    with Pool(args.workers, _init, (d, plan["slot_of"])) as pool:
        got = pool.map(_check, [(int(a),) for a in reps], chunksize=4)
    rec = {k: np.array([g[i] for g in got], np.int64) for i, k in enumerate(FIELDS)}
    _save(out_dir(args.basis) / "singles.npz", loc=reps, **rec)
    status, extra = np.bincount(rec["status"]), np.bincount(rec["extra"])
    new = np.bincount(np.maximum(rec["n_new"], 0))
    print(
        f"[singles] {args.basis}: {len(reps)} classes, status {status.tolist()}, "
        f"extra {extra.tolist()}, costly {int((rec['costly'] > 0).sum())}, "
        f"new classes {new.tolist()}",
        flush=True,
    )


def run_check(args: argparse.Namespace) -> None:
    """Pair classes [A, B) of the plan."""
    plan = _plan(args.basis)
    classes = plan["classes"]
    lo, hi = (int(x) for x in args.range.split(":"))
    hi = min(hi, len(classes))
    path = out_dir(args.basis) / "pairs" / f"range_{lo:08d}_{hi:08d}.npz"
    if path.exists():
        print(f"[check] {path.name} written already", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = str(points.dem_dir(args.basis, args.per))
    with Pool(args.workers, _init, (d, plan["slot_of"])) as pool:
        got = pool.map(
            _check, [tuple(map(int, p)) for p in classes[lo:hi]], chunksize=16
        )
    rec = {k: np.array([g[i] for g in got], np.int64) for i, k in enumerate(FIELDS)}
    _save(
        path,
        lo=np.array(lo),
        hi=np.array(hi),
        seconds=np.array(time.time() - t0),
        **rec,
    )
    print(
        f"[check] {args.basis} {lo}:{hi}: {hi - lo} pairs, status "
        f"{np.bincount(rec['status']).tolist()}, "
        f"costly {int((rec['costly'] > 0).sum())} "
        f"({time.time() - t0:.0f} s, {args.workers} workers)",
        flush=True,
    )


def run_summary(args: argparse.Namespace) -> None:
    """Counts over the records, each pair against its two locations' singles."""
    out = out_dir(args.basis)
    plan, singles = _plan(args.basis), np.load(out / "singles.npz")
    classes, weight, rep = plan["classes"], plan["weight"], plan["rep"]
    row = {int(lo): k for k, lo in enumerate(singles["loc"])}
    s = {k: singles[k] for k in FIELDS}
    done = np.zeros(len(classes), bool)
    rec = {k: np.zeros(len(classes), np.int64) for k in FIELDS}
    for p in sorted((out / "pairs").glob("range_*.npz")):
        r = np.load(p)
        lo, hi = int(r["lo"]), int(r["hi"])
        done[lo:hi] = True
        for k in FIELDS:
            rec[k][lo:hi] = r[k]
    ia = np.array([row[int(x)] for x in rep[classes[:, 0]]])
    ib = np.array([row[int(x)] for x in rep[classes[:, 1]]])
    ok = done & (rec["status"] == 0)
    beyond_extra = rec["extra"] - s["extra"][ia] - s["extra"][ib]
    beyond_new = (
        rec["n_new"] - np.maximum(s["n_new"][ia], 0) - np.maximum(s["n_new"][ib], 0)
    )

    def count(mask: Any) -> dict[str, int]:
        return {"classes": int(mask.sum()), "pairs": int(weight[mask].sum())}

    size = np.array([int((rep == x).sum()) for x in singles["loc"]])

    def alone(mask: Any) -> dict[str, int]:
        return {"classes": int(mask.sum()), "locations": int(size[mask].sum())}

    tab = {
        "basis": args.basis,
        "singles": {
            "locations": alone(size > 0),
            "status_nonzero": alone(s["status"] != 0),
            "reachable": alone(s["costly"] > 0),
            "extra": alone(s["extra"] > 0),
            "classes_ours_lacks": alone(s["n_new"] > 0),
        },
        "pair_classes": int(len(classes)),
        "pairs_on_two_wires": int(weight.sum()),
        "checked": count(done),
        "status": {str(v): count(done & (rec["status"] == v)) for v in range(4)},
        "reachable": count(ok & (rec["costly"] > 0)),
        "extra_beyond_singles": count(ok & (beyond_extra > 0)),
        "extra_below_singles": count(ok & (beyond_extra < 0)),
        "classes_beyond_singles": count(ok & (beyond_new > 0)),
        "logical_ours_nonzero": count(ok & (rec["logical_ours"] > 0)),
    }
    path = DATA / f"pair_census_{args.basis}.json"
    path.write_text(json.dumps(tab, indent=1) + "\n")
    print(json.dumps(tab, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("phase", choices=("plan", "singles", "check", "summary"))
    ap.add_argument("--basis", required=True, choices=("X", "Z"))
    ap.add_argument("--per", type=float, default=0.004)
    ap.add_argument("--range", default="0:20000", help="check: pair classes A:B")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {
        "plan": run_plan,
        "singles": run_singles,
        "check": run_check,
        "summary": run_summary,
    }[args.phase](args)


if __name__ == "__main__":
    main()
