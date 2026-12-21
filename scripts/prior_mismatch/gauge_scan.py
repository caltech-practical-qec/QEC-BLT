"""
The gauge census on the decoded shots themselves: for every shot of a point's
prepared blocks, where our gauge differs from the exact one.

Each shot is drawn again from its key (`points.shot_key`) and checked to have the
block's loss locations. Per shot it records:

- `status`: 0 when every check holds; 1 when our gauge does not hold the exact one
  (a missing gauge vector); 2 when the noiseless data shift; 3 when our locations'
  lost readouts are not the loss writer's. A failed check is recorded, not raised.
- `extra`, `costly`, `logical_ours`, `logical_exact`: `gauge_excess.Excess` (costly >
  0: a reachable vector).
- for a shot with a costly direction, its extra directions (packed, observables last).

Writes `runs/prior_mismatch/gauge_scan/<tag>/<point>/block_<n>.npz`, one per block,
and resumes at the blocks not yet written.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from scripts.prior_mismatch import census, complete, gauge, gauge_excess, points
from scripts.prior_mismatch.oracle_arms import _block_range, _save

_W: dict[str, Any] = {}


def _init(dem_dir: str) -> None:
    try:
        _W["point"] = census.Point.load(dem_dir)
        ctx = points.load_context(dem_dir)
        _W["n_det"] = int(ctx.num_detectors)
        _W["bits"] = int(ctx.num_detectors) + int(ctx.num_observables)
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def shot_record(
    point: census.Point, events: Any, n_det: int
) -> tuple[int, Any, list[int]]:
    """
    One shot's checks and excess.

    Returns:
        `(status, excess or None, extra directions when any is costly)`.

    """
    try:
        shot = point.models(events)
    except AssertionError as err:
        return (2 if "shift" in str(err) else 3), None, []
    exact = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
    if not all(v in shot.span for v in exact.basis.values()):
        return 1, None, []
    e = gauge_excess.excess(shot, n_det)
    extra = gauge_excess.extra_directions(shot.span, exact) if e.costly else []
    return 0, e, extra


def _scan_block(task: tuple[str, str, str, float, float, int]) -> str:
    if "error" in _W:
        raise _W["error"]
    path, out, basis, per, scale, prep_seed = task
    if Path(out).exists():
        return out
    point, n_det, bits, t0 = _W["point"], _W["n_det"], _W["bits"], time.time()
    blk = np.load(path)
    seeding = points.seeding_of(blk)
    seed = int(blk["seed"] if "seed" in blk else prep_seed)
    block = int(Path(path).stem.split("_")[1])
    loc_ptr, locs = blk["loc_ptr"], blk["locs"]
    n = len(loc_ptr) - 1
    fields = ("nlocs", "status", "extra", "costly", "logical_ours", "logical_exact")
    rec = {k: np.zeros(n, np.int64) for k in fields}
    ptr, vecs = [0], []
    for s in range(n):
        rng = census.shot_rng(*points.shot_key(seeding, seed, basis, per, block, s))
        events = point.sites.draw(rng, scale)
        mine = point.model.locations_of(point.sites.lost_slots(events))
        if not np.array_equal(
            np.asarray(mine, np.int64), locs[loc_ptr[s] : loc_ptr[s + 1]]
        ):
            raise AssertionError(
                f"{Path(path).name} shot {s}: drawn again, not the block's"
            )
        status, e, extra = shot_record(point, events, n_det)
        rec["nlocs"][s], rec["status"][s] = len(mine), status
        if e is not None:
            for k in ("extra", "costly", "logical_ours", "logical_exact"):
                rec[k][s] = getattr(e, k)
        vecs += extra
        ptr.append(len(vecs))
    _save(
        Path(out),
        **rec,
        costly_ptr=np.array(ptr, np.int64),
        costly_vecs=complete.pack(vecs, bits),
        seconds=np.array(time.time() - t0),
    )
    return out


def main() -> None:
    """Scan the blocks of one point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--per", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--block-range", default=None, help="A:B, blocks A to B - 1")
    a = ap.parse_args()
    src = points.ROOT / "oracle" / a.tag / points.tag(a.basis, a.per)
    out = points.ROOT / "gauge_scan" / a.tag / points.tag(a.basis, a.per)
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((src / "prep.json").read_text())
    scale, prep_seed = float(prep["loss_scale"]), int(prep["seed"])
    lo, hi = _block_range(a.block_range)
    tasks = [
        (str(p), str(out / p.name), a.basis, a.per, scale, prep_seed)
        for p in sorted(src.glob("block_*.npz"))
        if not (out / p.name).exists() and lo <= int(p.stem.split("_")[1]) < hi
    ]
    print(f"[gauge_scan] {a.basis} {a.per}: {len(tasks)} blocks", flush=True)
    t0 = time.time()
    dem_dir = str(points.dem_dir(a.basis, a.per))
    with Pool(a.workers, initializer=_init, initargs=(dem_dir,)) as pool:
        for i, done in enumerate(pool.imap_unordered(_scan_block, tasks)):
            print(
                f"[gauge_scan] {i + 1}/{len(tasks)} {Path(done).name} "
                f"{time.time() - t0:.0f} s",
                flush=True,
            )
    print("GAUGE_SCAN DONE", flush=True)


if __name__ == "__main__":
    main()
