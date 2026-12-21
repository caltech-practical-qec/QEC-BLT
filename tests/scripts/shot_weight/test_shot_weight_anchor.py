"""The model's shots against the tableau sampler's: the table and its inputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.shot_weight import anchor_table
from scripts.shot_weight.anchor_table import NONE

REPO = Path(__file__).resolve().parents[3]
LABELS = ["A20", "B40", "C80"]


def _side(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    obs = rng.random((n, 3)) < 0.5
    ml = obs.copy()
    ml[: n // 4, 0] ^= True  # the ML decoder wrong on the first quarter
    bp = obs.copy()
    bp[n // 2 : n // 2 + 3, 1] ^= True  # three wrong cascade answers
    tier = np.array([LABELS[i % 3] for i in range(n)], dtype="U32")
    tier[-5:] = NONE  # the last five not accepted
    tier[n // 2] = NONE  # one wrong answer not accepted either
    return {"obs": obs, "ml": ml, "sure": rng.random(n) < 0.9, "bp": bp, "tier": tier}


def _model(path: Path, s: dict[str, np.ndarray]) -> None:
    np.savez(
        path, obs=s["obs"], ml_pred=s["ml"], ml_sure=s["sure"], bp_pred=s["bp"],
        tier=s["tier"], labels=np.array(LABELS),
    )  # fmt: skip


def _tableau(point: Path, s: dict[str, np.ndarray], blocks: int) -> None:
    for d in (point / "ml", point / anchor_table.ARM):
        d.mkdir(parents=True)
    for b, rows in enumerate(np.array_split(np.arange(len(s["obs"])), blocks)):
        name = f"block_{b:05d}.npz"
        np.savez(point / name, obs=s["obs"][rows])
        np.savez(point / "ml" / name, pred=s["ml"][rows], sure=s["sure"][rows])
        np.savez(
            point / anchor_table.ARM / name, pred=s["bp"][rows], tier=s["tier"][rows]
        )


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, Path, tuple[tuple[str, float, str, str]]]:
    rng = np.random.default_rng(7)
    _model(tmp_path / "model.npz", _side(rng, 40))
    _tableau(tmp_path / "fig2" / "point", _side(rng, 100), blocks=4)
    return tmp_path, tmp_path / "fig2", (("Z", 0.002, "model.npz", "point"),)


def test_counts_and_test(
    run: tuple[Path, Path, tuple[tuple[str, float, str, str]]],
) -> None:
    model, tableau, points = run
    rows = {
        r["count"]: r for r in anchor_table.table(model, tableau, points=points)["rows"]
    }
    m, t = rows["ml_wrong"], rows["bp_ml_wrong"]
    assert (m["model"], m["model_shots"], m["tableau"], m["tableau_shots"]) == (
        10, 40, 25, 100,
    )  # fmt: skip
    # two wrong accepts, one wrong answer not accepted, and the ML decoder
    # wrong on none of the six unaccepted shots
    assert (rows["wrong_accepts"]["model"], rows["unaccepted"]["model"]) == (2, 6)
    assert (t["model"], t["tableau"]) == (2, 2)
    assert [rows[f"accepted_by_{x}"]["model"] for x in LABELS] == [12, 24, 34]
    from scipy.stats import fisher_exact

    assert m["p_fisher"] == pytest.approx(fisher_exact([[10, 30], [25, 75]])[1])
    assert rows["wrong_accepts"]["p_fisher"] == pytest.approx(
        fisher_exact([[2, 38], [2, 98]])[1]
    )


def test_a_block_without_its_records_is_refused(
    run: tuple[Path, Path, tuple[tuple[str, float, str, str]]],
) -> None:
    model, tableau, points = run
    (tableau / "point" / "ml" / "block_00002.npz").unlink()
    with pytest.raises(ValueError, match="no ML or cascade record"):
        anchor_table.table(model, tableau, points=points)


def test_a_partial_ml_record_is_refused(
    run: tuple[Path, Path, tuple[tuple[str, float, str, str]]],
) -> None:
    model, tableau, points = run
    path = tableau / "point" / "ml" / "block_00001.npz"
    with np.load(path) as z:
        rec = dict(z)
    np.savez(path, **rec, decoded=np.arange(len(rec["sure"])) > 0)
    with pytest.raises(ValueError, match="only some"):
        anchor_table.table(model, tableau, points=points)


def test_a_read_the_model_lacks_is_refused(
    run: tuple[Path, Path, tuple[tuple[str, float, str, str]]],
) -> None:
    model, tableau, points = run
    path = tableau / "point" / anchor_table.ARM / "block_00000.npz"
    with np.load(path) as z:
        rec = dict(z)
    rec["tier"][0] = "D160"
    np.savez(path, **rec)
    with pytest.raises(ValueError, match="D160"):
        anchor_table.table(model, tableau, points=points)


def test_record_names_are_anchors() -> None:
    pytest.importorskip("numba")
    from scripts.shot_weight import anchor

    for basis, per, record, _ in anchor_table.POINTS:
        shots = int(record.split("_n")[1].split("_")[0])
        assert anchor.record_name(basis, per, shots) == record


@pytest.mark.slow
def test_committed_table_is_what_the_records_give() -> None:
    """Needs the run data: `anchor`'s records and the prior-mismatch blocks."""
    model = REPO / anchor_table.MODEL
    tableau = Path(os.environ.get("ANCHOR_TABLEAU", REPO / anchor_table.TABLEAU))
    if not all(
        (model / p[2]).exists() and (tableau / p[3]).exists()
        for p in anchor_table.POINTS
    ):
        pytest.skip("the run data are not on this host")
    got = json.loads(json.dumps(anchor_table.table(model, tableau)))
    assert got == json.loads(anchor_table.OUT.read_text())
