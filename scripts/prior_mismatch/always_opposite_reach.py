"""
How often a shot holds a reachable direction under the always-opposite rule of earlier
work, against ours (erase-determined), on the Z memory's decoded shots.

Each shot of a point's first blocks is drawn again from its key and checked against the
block. Its gauge span is taken twice: ours, and ours plus the flip phi of every lost
readout where the rules differ (`always_opposite build`'s table). `gauge_excess.excess`
counts the reachable ("costly") directions of each.

Needs `always_opposite build` of each point. Writes `data/always_opposite_reach.json`:
per point, the shots, those with a lost final data readout, and those with a reachable
direction under each rule.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from scripts.prior_mismatch import census, gauge, gauge_excess, oracle_arms, points
from scripts.prior_mismatch.always_opposite import ao_root

OUT = Path(__file__).resolve().parent / "data" / "always_opposite_reach.json"
BASIS = "Z"  # the rules differ on the Z memory only (`always_opposite build`)
_W: dict[str, Any] = {}


def _init(tag: str, per: float) -> None:
    a = argparse.Namespace(tag=tag, basis=BASIS, per=per)
    point = census.Point.load(points.dem_dir(BASIS, per))
    tab = dict(np.load(ao_root(a) / "table.npz"))
    flip = {int(m): 0 for m in tab["wire_meas"]}
    for i, recs in enumerate(point.detectors.records):  # observables after detectors
        for r in recs:
            if r in flip:
                flip[r] ^= 1 << i
    _W.update(
        args=a,
        point=point,
        n_det=int(points.load_context(points.dem_dir(BASIS, per)).num_detectors),
        phi={
            int(lo): flip[int(tab["wire_meas"][w])]
            for lo, w in zip(tab["locs"], tab["loc_wire"])
        },
    )


def _block(path: str) -> list[int]:
    """[shots, failed checks, with a lost final data readout, reachable ours, AO]."""
    a, point, n_det, phi = _W["args"], _W["point"], _W["n_det"], _W["phi"]
    blk = np.load(path)
    seeding, seed = points.seeding_of(blk), int(blk["seed"])
    number = int(Path(path).stem.split("_")[1])
    ptr, locs = blk["loc_ptr"], blk["locs"]
    out = [0, 0, 0, 0, 0]
    for s in range(len(ptr) - 1):
        key = points.shot_key(seeding, seed, a.basis, a.per, number, s)
        events = point.sites.draw(census.shot_rng(*key), 1.0)
        mine = point.model.locations_of(point.sites.lost_slots(events))
        if not np.array_equal(np.asarray(mine, np.int64), locs[ptr[s] : ptr[s + 1]]):
            raise SystemExit(f"{path} shot {s}: not the block's loss locations")
        out[0] += 1
        try:
            shot = point.models(events)
        except AssertionError:  # a per-shot check of `census` failed: counted
            out[1] += 1
            continue
        ours = gauge_excess.excess(shot, n_det)
        span = gauge.GaugeSpan(shot.span.basis.values())
        flips = [phi[int(lo)] for lo in mine if int(lo) in phi]
        for v in flips:
            span.add(v)
        theirs = gauge_excess.excess(dataclasses.replace(shot, span=span), n_det)
        out[2] += bool(flips)
        out[3] += ours.costly > 0
        out[4] += theirs.costly > 0
    return out


def main() -> None:
    """Count both rules' reachable directions on each point's first blocks."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="fig3")
    ap.add_argument("--per", type=float, nargs="+", required=True)
    ap.add_argument("--blocks", type=int, default=8, help="the first blocks of a point")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = []
    for per in args.per:
        a = argparse.Namespace(tag=args.tag, basis=BASIS, per=per)
        paths = sorted(oracle_arms.root(a).glob("block_*.npz"))[: args.blocks]
        tot = np.zeros(5, np.int64)
        with Pool(args.workers, initializer=_init, initargs=(args.tag, per)) as pool:
            for out in pool.imap_unordered(_block, [str(p) for p in paths]):
                tot += out
        shots, failed, lost_final, ours, theirs = (int(x) for x in tot)
        checked = shots - failed
        rows.append(
            {
                "basis": BASIS,
                "per": per,
                "paper_p": 2 * per,
                "blocks": [p.name for p in paths],
                "shots": shots,
                "failed_checks": failed,
                "lost_final_data_readout": lost_final,
                "reachable_erase_determined": ours,
                "reachable_always_opposite": theirs,
                "share_erase_determined": ours / checked,
                "share_always_opposite": theirs / checked,
            }
        )
        print(
            f"{BASIS} {200 * per:g}%: {shots} shots, reachable under ours {ours} "
            f"({ours / checked:.2%}), under always-opposite {theirs} "
            f"({theirs / checked:.2%}); a lost final data readout in {lost_final}",
            flush=True,
        )
    OUT.write_text(json.dumps({"tag": args.tag, "rows": rows}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
