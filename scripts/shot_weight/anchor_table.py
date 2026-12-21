"""
Compare the model's shots with the tableau sampler's at the same circuit and
rate, through the same two decoders, and write `loss/data/anchor.json`.

    python -m scripts.shot_weight.anchor_table --tableau <folder of the points>

The model's shots are `anchor`'s records (`--model`); the tableau shots are the
prior-mismatch study's blocks (`--tableau`, `scripts/prior_mismatch`), decoded
there by the same shipped cascade (`--arm`) and lossy ML decoder (`ml/`). Per
point (`POINTS`) both sides count the ML-only decoder's wrong shots, the
cascade's wrong accepts, the unaccepted shots, BP+ML's wrong shots and each
read's accepts, compared by a two-sided Fisher exact test. CPU only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
#: The committed table.
OUT = HERE / "loss" / "data" / "anchor.json"
#: The compared points: the memory and rate, `anchor`'s record of them
#: (`anchor.record_name`) and the prior-mismatch study's folder of the point.
POINTS = (
    (
        "Z",
        0.0025,
        "gross144_z_r12_onebit4_loss0.0025_n16000_s20261126.npz",
        "gross144_z_r12_onebit4_dep0.0025_ls0.0025_l20.0025_c0.5_li0.00025",
    ),
    (
        "Z",
        0.003,
        "gross144_z_r12_onebit4_loss0.003_n8000_s20261126.npz",
        "gross144_z_r12_onebit4_dep0.003_ls0.003_l20.003_c0.5_li0.0003",
    ),
)
#: From the repository root: `anchor`'s records, and the prior-mismatch
#: study's points where that study runs in the same checkout.
MODEL = Path("runs/shot_weight_loss/anchor")
TABLEAU = Path("runs/prior_mismatch/oracle/fig2")
#: The prior-mismatch study's records of the shipped cascade (its arm A).
ARM = "loss_relay_vote_8ms_2026_11/arm_A"
#: A shot no read accepted.
NONE = "none"


@dataclasses.dataclass
class Side:
    """One side's shots: the truth and both decoders' answers, row-aligned."""

    obs: npt.NDArray[np.bool_]
    ml_pred: npt.NDArray[np.bool_]
    ml_sure: npt.NDArray[np.bool_]
    bp_pred: npt.NDArray[np.bool_]
    tier: npt.NDArray[np.str_]

    def counts(self, labels: list[str]) -> dict[str, int]:
        """Give the side's counts, the reads' accepts cumulative in `labels` order."""
        ml_wrong = (self.ml_pred != self.obs).any(1)
        bp_wrong = (self.bp_pred != self.obs).any(1)
        none = self.tier == NONE
        out = {
            "ml_wrong": int(ml_wrong.sum()),
            "wrong_accepts": int((bp_wrong & ~none).sum()),
            "unaccepted": int(none.sum()),
            "bp_ml_wrong": int(((bp_wrong & ~none) | (none & ml_wrong)).sum()),
        }
        for k, label in enumerate(labels):
            out[f"accepted_by_{label}"] = int(np.isin(self.tier, labels[: k + 1]).sum())
        return out


def model_side(path: Path) -> tuple[Side, list[str]]:
    """Read `anchor`'s record: the shots, and the reads' labels in order."""
    with np.load(path) as z:
        side = Side(z["obs"], z["ml_pred"], z["ml_sure"], z["bp_pred"], z["tier"])
        return side, [str(x) for x in z["labels"]]


def tableau_side(point: Path, arm: str, n_obs: int) -> tuple[Side, list[int]]:
    """
    Read the prior-mismatch study's blocks of one point.

    Args:
        point: the point's folder (`block_*.npz`, `ml/`, the arm's records).
        arm: the cascade's records under `point`.
        n_obs: the observables a shot has (where a block packs them).

    Returns:
        The shots of every block, in block order, and the blocks' numbers.

    Raises:
        ValueError: If the point has no block, a block lacks the ML or the
            cascade's record, or the ML decoded only some of its shots.

    """
    parts: list[list[Any]] = [[], [], [], [], []]
    numbers = []
    for path in sorted(point.glob("block_*.npz")):
        recs = (point / "ml" / path.name, point / arm / path.name)
        if not all(r.exists() for r in recs):
            raise ValueError(f"{path.name} of {point.name}: no ML or cascade record")
        with np.load(path) as b, np.load(recs[0]) as m, np.load(recs[1]) as c:
            if "decoded" in m.files and not m["decoded"].all():
                raise ValueError(f"{path.name}: the ML decoded only some shots")
            obs = b["obs"]
            if obs.dtype != np.bool_:
                obs = np.unpackbits(obs, axis=1, count=n_obs)
            got = (obs, m["pred"], m["sure"], c["pred"])
            for part, x in zip(parts, got):
                part.append(np.asarray(x).astype(bool))
            parts[4].append(c["tier"])
        numbers.append(int(path.stem.split("_")[1]))
    if not numbers:
        raise ValueError(f"{point}: no block")
    return Side(*(np.concatenate(p) for p in parts)), numbers


def fisher(a: int, n_a: int, b: int, n_b: int) -> float:
    """Give the two-sided Fisher exact p-value of `a` of `n_a` against `b` of `n_b`."""
    from scipy.stats import fisher_exact

    return float(fisher_exact([[a, n_a - a], [b, n_b - b]])[1])


def table(
    model: Path, tableau: Path, arm: str = ARM, points: tuple[Any, ...] = POINTS
) -> dict[str, Any]:
    """
    Give the comparison of every point.

    Args:
        model: the folder of `anchor`'s records.
        tableau: the prior-mismatch study's folder of the points.
        arm: the cascade's records under a point's folder.
        points: (memory, rate, model record, tableau folder) per point.

    Returns:
        `{"rows": ..., "meta": ...}`: per point and count, both sides' counts,
        shots and rates and the Fisher p-value; the meta names each point's
        sources.

    Raises:
        ValueError: If the tableau shots carry a read the model's do not.

    """
    rows, meta = [], []
    for basis, per, record, folder in points:
        mod, labels = model_side(model / record)
        tab, blocks = tableau_side(tableau / folder, arm, mod.obs.shape[1])
        if extra := set(tab.tier.tolist()) - {*labels, NONE}:
            raise ValueError(f"{folder}: reads {sorted(extra)} the model's lack")
        n_m, n_t = len(mod.obs), len(tab.obs)
        c_m, c_t = mod.counts(labels), tab.counts(labels)
        for name in c_m:
            rows.append(
                {
                    "memory": basis,
                    "p": per,
                    "count": name,
                    "model": c_m[name],
                    "model_shots": n_m,
                    "model_rate": c_m[name] / n_m,
                    "tableau": c_t[name],
                    "tableau_shots": n_t,
                    "tableau_rate": c_t[name] / n_t,
                    "p_fisher": fisher(c_m[name], n_m, c_t[name], n_t),
                }
            )
        meta.append(
            {
                "label": f"{basis} {per:g}",
                "value": f"model: anchor's {record}; tableau: the prior-mismatch "
                f"study's {folder}, blocks {blocks[0]} to {blocks[-1]} "
                f"({len(blocks)}), records {arm} and ml",
            }
        )
    meta += [
        {
            "label": "Counts",
            "value": "ml_wrong: the ML decoder alone wrong; wrong_accepts: the "
            "cascade accepted with the wrong logical flip; unaccepted: no read "
            "accepted; bp_ml_wrong: a wrong accept, or no accept and the ML "
            "decoder wrong; accepted_by_<read>: accepted by that read or an "
            "earlier one",
        },
        {
            "label": "Test",
            "value": "p_fisher: two-sided Fisher exact test on the 2 x 2 table of "
            "shots counted and not counted, model against tableau",
        },
        {"label": "Made by", "value": "python -m scripts.shot_weight.anchor_table"},
    ]
    return {"rows": rows, "meta": meta}


def main() -> None:
    """Write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL, help="anchor's records")
    ap.add_argument(
        "--tableau", type=Path, default=TABLEAU,
        help="the prior-mismatch study's folder of the points of tag fig2",
    )  # fmt: skip
    ap.add_argument("--arm", default=ARM, help="the cascade's records in a point")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    text = json.dumps(table(a.model, a.tableau, a.arm), indent=1) + "\n"
    a.out.write_text(text)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
