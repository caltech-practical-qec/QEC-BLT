"""
The census: how far our loss model is from the exact one, against the number
of lost atoms (Fig. prior-mismatch (a)).

Per point and loss scale, loss events are drawn at the circuit's loss rates
times the scale, the Pauli channels left at the point's rates, and each shot's
exact model is compared with ours (`census`). CPU only. A point whose file
exists is skipped.

Output, under runs/prior_mismatch/census/<tag>/: `<point tag>.npz` (one row
per shot: `scale`, `shot` and the record's fields; the finite shifts' log-odds
shifts concatenated in `delta` with `delta_ptr`), and `run.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from scripts.prior_mismatch import census, points

SCALES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
_W: dict[str, Any] = {}


def _init(dem_dir: str, seed: int) -> None:
    # A Pool respawns a failing initializer forever: raise from the first task.
    try:
        _W["point"], _W["seed"] = census.Point.load(dem_dir), seed
    except Exception as e:  # noqa: BLE001
        _W["error"] = e


def _shot(task: tuple[int, float, int]) -> dict[str, Any]:
    if "error" in _W:
        raise _W["error"]
    scale_index, scale, shot = task
    point = _W["point"]
    rng = census.shot_rng(_W["seed"], scale_index, shot)
    t0 = time.time()
    rec = point.record(point.models(point.sites.draw(rng, scale)), rng)
    return {"scale": scale, "shot": shot, "seconds": time.time() - t0, **rec}


def run_point(basis: str, per: float, args: argparse.Namespace, out: Path) -> None:
    """Run one point's shots and save them."""
    path = out / f"{points.tag(basis, per)}.npz"
    if path.exists():
        print(f"[census] {path.name}: exists, skipped", flush=True)
        return
    dem_dir = points.dem_dir(basis, per)
    census.Point.load(dem_dir).anchor()
    seed = int(
        np.random.SeedSequence(
            [args.seed, points.BASES.index(basis), round(per * 1e6)]
        ).generate_state(1)[0]
    )
    tasks = [(i, s, k) for i, s in enumerate(args.scales) for k in range(args.shots)]
    t0, recs = time.time(), []
    with Pool(args.workers, initializer=_init, initargs=(str(dem_dir), seed)) as pool:
        for r in pool.imap_unordered(_shot, tasks, chunksize=4):
            recs.append(r)
            if len(recs) % max(1, len(tasks) // 10) == 0:
                print(
                    f"[census] {basis} {per:g}: {len(recs)}/{len(tasks)} shots, "
                    f"{time.time() - t0:.0f} s",
                    flush=True,
                )
    recs.sort(key=lambda r: (r["scale"], r["shot"]))
    delta = [r.pop("delta") for r in recs]
    arrays: dict[str, Any] = {k: np.array([r[k] for r in recs]) for k in recs[0]}
    arrays["delta"] = np.concatenate(delta).astype(np.float32)
    arrays["delta_ptr"] = np.concatenate([[0], np.cumsum([len(d) for d in delta])])
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, seed=seed, **arrays)
    tmp.replace(path)
    bad = int((arrays["n_new"] > 0).sum()), int((~arrays["gauge_inside"]).sum())
    print(
        f"[census] {basis} {per:g}: {len(recs)} shots in {time.time() - t0:.0f} s; "
        f"anchor passed; shots with a class ours lacks {bad[0]}, with the exact "
        f"gauge outside ours {bad[1]}",
        flush=True,
    )


def main() -> None:
    """Run the census over the points."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bases", nargs="+", default=list(points.BASES))
    ap.add_argument("--pers", nargs="+", type=float, default=list(points.CENSUS_PERS))
    ap.add_argument("--scales", nargs="+", type=float, default=list(SCALES))
    ap.add_argument("--shots", type=int, default=100, help="per point and scale")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261119)
    args = ap.parse_args()
    out = points.ROOT / "census" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(vars(args), indent=1))
    for basis in args.bases:
        for per in args.pers:
            run_point(basis, per, args, out)
    print("CENSUS DONE", flush=True)


if __name__ == "__main__":
    main()
