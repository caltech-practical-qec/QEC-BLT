"""
Where the extra directions of our gauge span come from.

Two kinds of loss give our model a direction the exact gauge span lacks: a lost
DETERMINED readout (erase-determined opens its flip phi, which the exact model holds
fixed), and TWICE LOST readouts, each random, whose parity the detectors determine
(e.g. a check whose ancilla is lost in two rounds while its value stays the same): the
exact model has one direction for their shared value, ours one per loss.

`census` lists the determined readouts by kind and round and counts both kinds at every
location and pair of `pair_census`. `shots` counts both kinds on each point's decoded
shots against the extra directions `gauge_scan` found. Each writes its part of
data/extra_sources.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch import pair_census, points

Array = npt.NDArray[np.int64]
OUT = Path(__file__).resolve().parent / "data" / "extra_sources.json"
#: The rate of the circuit the pair census ran on (`pair_census --per`'s default);
#: the readouts and the locations do not depend on it.
CENSUS_PER = 0.004


class Readouts:
    """
    Per loss location of a memory's circuit, the kind of its lost readout.

    `determined[l]`: the readout is a parity of detectors. `group[l]`: for a readout
    that is not, the set of readouts it shares a random value with (their remainders
    modulo the detectors' span are equal); -1 for a determined readout. `check[l]`:
    the check of an ancilla readout (`2 * check + type`), -1 for a data readout.
    """

    def __init__(self, basis: str, per: float) -> None:
        from alg_decoder.dem_tools.circuit_to_map.circuit import flatten
        from alg_decoder.dem_tools.circuit_to_map.loss_dems import erased_readouts

        exp = points.experiment(basis, per)
        ctx = points.load_context(points.dem_dir(basis, per))
        loc_meas = np.asarray(ctx.loc_meas, np.int64)
        flat = flatten(exp.circuit)
        rows = _detector_rows(flat)
        n_meas = flat.num_measurements
        pivots = sorted(rows, reverse=True)
        remainder = [_remainder(rows, pivots, 1 << m) for m in range(n_meas)]
        det = {m for m in range(n_meas) if remainder[m] == 0}
        if det != set(erased_readouts(flat)):
            raise SystemExit(f"{basis}: the determined readouts are not the decoder's")
        ids: dict[int, int] = {}
        group = [ids.setdefault(v, len(ids)) if v else -1 for v in remainder]
        kind = {"X": 0, "Z": 1}
        check = {a.meas: 2 * a.check + kind[a.check_type] for a in exp.ancillas}
        self.determined = np.array([int(m) in det for m in loc_meas])
        self.group = np.array([group[int(m)] for m in loc_meas], np.int64)
        self.check = np.array([check.get(int(m), -1) for m in loc_meas], np.int64)
        self.n_determined_readouts = len(det)
        kinds: dict[tuple[str, int], list[int]] = {}
        for a in exp.ancillas:
            kinds.setdefault((f"{a.check_type} check", a.round), [0, 0])
            kinds[f"{a.check_type} check", a.round][0] += a.meas in det
            kinds[f"{a.check_type} check", a.round][1] += 1
        for r in exp.readouts:
            kinds.setdefault((f"{r.role} data", r.round), [0, 0])
            kinds[f"{r.role} data", r.round][0] += sum(m in det for m in r.meas)
            kinds[f"{r.role} data", r.round][1] += len(r.meas)
        #: per kind of readout and round: [determined, readouts]
        self.determined_by_kind = {f"{k} round {n}": v for (k, n), v in kinds.items()}


def _detector_rows(flat: Any) -> dict[int, int]:
    """The detectors' measurement parities in echelon form: leading bit -> row."""
    rows: dict[int, int] = {}
    n_meas = 0
    for ins in flat:
        if ins.name == "DETECTOR":
            v = 0
            for t in ins.targets_copy():
                if t.is_measurement_record_target:
                    v ^= 1 << (n_meas + t.value)
            while v and v.bit_length() - 1 in rows:
                v ^= rows[v.bit_length() - 1]
            if v:
                rows[v.bit_length() - 1] = v
        elif stim.gate_data(ins.name).produces_measurements:
            n_meas += len(ins.target_groups())
    return rows


def _remainder(rows: dict[int, int], pivots: list[int], v: int) -> int:
    """
    Clear in `v` every leading bit of `rows` (`pivots`, descending).

    Two vectors give the same remainder exactly when their sum is in the span.
    """
    for bit in pivots:
        if v >> bit & 1:
            v ^= rows[bit]
    return v


def run_census(args: argparse.Namespace) -> dict[str, Any]:
    """Each memory's singles and pairs with extra directions, against the two kinds."""
    out: dict[str, Any] = {}
    for basis in points.BASES:
        r = Readouts(basis, CENSUS_PER)
        d = pair_census.out_dir(basis)
        plan, singles = np.load(d / "plan.npz"), np.load(d / "singles.npz")
        rep, classes, weight = plan["rep"], plan["classes"], plan["weight"]
        if len(rep) != len(r.determined):
            raise SystemExit(f"{basis}: the plan's locations are not the context's")
        row = {int(lo): k for k, lo in enumerate(singles["loc"])}
        extra = np.array([singles["extra"][row[int(x)]] for x in rep])
        pair_extra = np.full(len(classes), -1, np.int64)
        for p in sorted((d / "pairs").glob("range_*.npz")):
            rec = np.load(p)
            if np.any(rec["status"] != 0):
                raise SystemExit(f"{p}: a pair failed a check")
            pair_extra[int(rec["lo"]) : int(rec["hi"])] = rec["extra"]
        if np.any(pair_extra < 0):
            raise SystemExit(f"{basis}: pair classes without a record")
        a, b = classes[:, 0], classes[:, 1]
        beyond = pair_extra - extra[a] - extra[b]
        twice = (r.group[a] >= 0) & (r.group[a] == r.group[b])
        same_check = (r.check[a] >= 0) & (r.check[a] == r.check[b])

        def pairs(mask: Any) -> int:
            return int(weight[mask].sum())

        out[basis] = {
            "locations": len(rep),
            "determined_readouts": r.n_determined_readouts,
            "determined_by_kind": r.determined_by_kind,
            "locations_at_determined_readouts": int(r.determined.sum()),
            "locations_with_extra": int((extra > 0).sum()),
            "locations_with_extra_not_determined": int(
                ((extra > 0) & ~r.determined).sum()
            ),
            "determined_without_extra": int((r.determined & (extra == 0)).sum()),
            "largest_extra_alone": int(extra.max()),
            "pairs": pairs(np.ones(len(classes), bool)),
            "pairs_twice_lost": pairs(twice),
            "pairs_twice_lost_not_one_check": pairs(twice & ~same_check),
            "pairs_with_extra_beyond": pairs(beyond > 0),
            "pairs_with_extra_beyond_not_twice_lost": pairs((beyond > 0) & ~twice),
            "pairs_twice_lost_without_extra_beyond": pairs(twice & (beyond != 1)),
            "pairs_below_singles": pairs(beyond < 0),
        }
        print(f"[census] {basis}: {json.dumps(out[basis])}", flush=True)
    return out


def _shot_counts(r: Readouts, ptr: Array, locs: Array) -> tuple[Array, Array]:
    """Per shot of a block, its lost determined readouts and its twice-lost splits."""
    n = len(ptr) - 1
    shot = np.repeat(np.arange(n), np.diff(ptr))
    determined = np.bincount(shot, weights=r.determined[locs], minlength=n)
    g = r.group[locs]
    keep = g >= 0
    lost = np.bincount(shot[keep], minlength=n)
    distinct = np.unique(np.stack([shot[keep], g[keep]]), axis=1)
    groups = np.bincount(distinct[0], minlength=n)
    return determined.astype(np.int64), (lost - groups).astype(np.int64)


def run_shots(args: argparse.Namespace) -> dict[str, Any]:
    """Both kinds on every decoded shot, against the extra directions of the scan."""
    rows: list[dict[str, Any]] = []
    root = points.ROOT / "oracle" / args.tag
    for basis, per in points.found(root):
        r = Readouts(basis, per)
        scan = points.ROOT / "gauge_scan" / args.tag / points.tag(basis, per)
        n = extra = det = twice = over = exact = 0
        for path in sorted((root / points.tag(basis, per)).glob("block_*.npz")):
            blk, g = np.load(path), np.load(scan / path.name)
            if np.any(g["status"] != 0):
                raise SystemExit(f"{scan / path.name}: a shot failed a check")
            e = g["extra"].astype(np.int64)
            d, t = _shot_counts(r, blk["loc_ptr"], blk["locs"])
            n, extra = n + len(e), extra + int(e.sum())
            det, twice = det + int(d.sum()), twice + int(t.sum())
            over += int((d + t > e).sum())
            exact += int((d + t == e).sum())
        rows.append(
            {
                "basis": basis,
                "per": per,
                "paper_p": 2 * per,
                "shots": n,
                "extra": int(extra),
                "determined": int(det),
                "twice_lost": int(twice),
                "share": (det + twice) / extra if extra else None,
                "shots_both_kinds_exceed_extra": over,
                "shots_both_kinds_equal_extra": exact,
            }
        )
        print(
            f"[shots] {basis} {200 * per:g}%: {n} shots, {extra} extra directions, "
            f"{det} determined + {twice} twice lost = {(det + twice) / extra:.1%}; "
            f"exceed on {over} shots",
            flush=True,
        )
    pooled = {}
    for basis in (*points.BASES, "both"):
        here = [x for x in rows if basis in (x["basis"], "both")]
        e = sum(x["extra"] for x in here)
        k = sum(x["determined"] + x["twice_lost"] for x in here)
        pooled[basis] = {"extra": e, "both_kinds": k, "share": k / e}
    return {"tag": args.tag, "rows": rows, "pooled": pooled}


def main() -> None:
    """Run one phase and add its part to the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=("census", "shots"))
    ap.add_argument("--tag", default="fig3", help="shots: the oracle run")
    args = ap.parse_args()
    part = {"census": run_census, "shots": run_shots}[args.phase](args)
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    table[args.phase] = part
    OUT.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
