"""
The exact model with every class against the same graph with the new classes off.

On the X memory, arm `Eall` decodes each shot's exact model in full (`complete`),
`Eoff` the same extended context with the added columns off, and `E` the exact
priors on the point's own context. The added columns change the relay's
schedule, so the missing Pauli mechanisms' effect is `Eall` over `Eoff`.

Per X point and pooled: each arm's failures (ML fallback scoring) and the paired
ratios with 95% intervals, over the blocks all three arms decoded. Writes
`vote_fig3/data/every_class.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import decode, points, score

OUT = Path(__file__).resolve().parent / "vote_fig3" / "data" / "every_class.json"
ARMS = ("E", "Eoff", "Eall")
SCORING = "fallback"


def pair(fail: npt.NDArray[Any], ref: npt.NDArray[Any], shots: int) -> dict[str, Any]:
    """An arm against a reference on the same shots."""
    both = int((fail & ref).sum())
    only_arm, only_ref = int((fail & ~ref).sum()), int((~fail & ref).sum())
    r = score.ratio_of_counts(both, only_arm, only_ref, shots)
    return {
        "both": both, "only_arm": only_arm, "only_ref": only_ref,
        "ratio": r and r[0], "lo": r and r[1], "hi": r and r[2],
    }  # fmt: skip


def counts(run: score.Run) -> dict[str, Any]:
    """The three arms' failures and the two pairs' counts on one run."""
    f = {arm: run.failures(arm, SCORING) for arm in ARMS}
    return {
        "shots": run.shots,
        "failures": {arm: int(f[arm].sum()) for arm in ARMS},
        "eall_over_eoff": pair(f["Eall"], f["Eoff"], run.shots),
        "eoff_over_e": pair(f["Eoff"], f["E"], run.shots),
    }


def pooled(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts added over points; the ratios of the sums."""
    shots = sum(r["shots"] for r in rows)
    out: dict[str, Any] = {
        "point": "X, pooled",
        "shots": shots,
        "failures": {arm: sum(r["failures"][arm] for r in rows) for arm in ARMS},
    }
    for name in ("eall_over_eoff", "eoff_over_e"):
        c = {k: sum(r[name][k] for r in rows) for k in ("both", "only_arm", "only_ref")}
        ratio = score.ratio_of_counts(c["both"], c["only_arm"], c["only_ref"], shots)
        out[name] = {
            **c, "ratio": ratio and ratio[0], "lo": ratio and ratio[1],
            "hi": ratio and ratio[2],
        }  # fmt: skip
    return out


def main() -> None:
    """Score every X point the three arms decoded, and write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="fig3")
    ap.add_argument("--config", default=decode.CONFIG)
    args = ap.parse_args()
    cascade = decode.cascade_name(args.config, None)
    root = points.ROOT / "oracle" / args.tag
    rows = []
    for basis, per in points.found(root):
        point = root / points.tag(basis, per)
        if basis != "X" or not all(
            (point / cascade / f"arm_{a}").is_dir() for a in ARMS
        ):
            continue
        run = score.Run.load(point, cascade, arms=ARMS)
        ext = np.load(point / "extension.npz")["sig"]
        row = {
            "point": f"X {100 * per:g}%",
            "blocks": score.ranges_text(run.block_numbers),
            "extension_columns": len(ext),
            **counts(run),
        }
        rows.append(row)
        e = row["eall_over_eoff"]
        print(
            f"X {100 * per:g}%: {run.shots} shots, failures "
            + " / ".join(str(row["failures"][a]) for a in ARMS)
            + f"; Eall over Eoff {e['ratio']:.3f} ({e['lo']:.3f} to {e['hi']:.3f})"
        )
    if not rows:
        raise SystemExit(f"no X point of {args.tag} has arms {ARMS} decoded")
    total = pooled(rows)
    e, o = total["eall_over_eoff"], total["eoff_over_e"]
    print(
        f"pooled: {total['shots']} shots; Eall over Eoff {e['ratio']:.3f} "
        f"({e['lo']:.3f} to {e['hi']:.3f}); Eoff over E {o['ratio']:.3f} "
        f"({o['lo']:.3f} to {o['hi']:.3f})"
    )
    table = {
        "what": (
            "The X memory's shots decoded under the exact model in full: arm Eall "
            "(every class of the exact model, the classes ours lacks on columns of "
            "their own, each shot's own on at its exact probability) paired with "
            "Eoff (the same extended context, those classes off); and Eoff against "
            "E (the exact priors on the point's own context). Fallback scoring (the "
            f"ML decoder behind every arm). Tag {args.tag}, the blocks all three "
            "arms decoded."
        ),
        "cascade": cascade,
        "rows": [*rows, total],
    }
    OUT.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
