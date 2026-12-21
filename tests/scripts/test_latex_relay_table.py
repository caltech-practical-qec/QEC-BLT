"""The relay comparison's LaTeX table (`bp-comparison/latex_relay_table.py`)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bp-comparison"))

import latex_relay_table as lt  # noqa: E402
import relay_tune  # noqa: E402

CELLS = relay_tune.CELLS


def _row(ceiling: str, picks: dict[str, tuple | None]) -> dict[str, str]:
    """A CSV row: per column group, (converged, wrong) of 1000 shots, or blank."""
    row = {"ler_ceiling": ceiling}
    for group, pick in picks.items():
        r = None if pick is None else relay_tune.Row("A", 1000, *pick, 10.0)
        row |= {k: str(v) for k, v in relay_tune._cells(group, r).items()}
    return row


def test_cells_rows_and_columns(tmp_path: Path) -> None:
    groups = ["c_100_loss", "c_300_loss", "c_100_ladder"]
    later = {"c_100_loss": (850, 2), "c_300_loss": (950, 2), "c_100_ladder": (900, 0)}
    rows = [
        _row("0.0001", dict.fromkeys(groups)),  # blank everywhere: left out
        _row(
            "0.002",
            {"c_100_loss": (800, 1), "c_300_loss": None, "c_100_ladder": (900, 0)},
        ),
        _row("0.0025", later),
        _row("0.00315", later),  # repeats 2.5e-3: trimmed
    ]
    path = tmp_path / "t.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "t.txt"
    lt.main(["--csv", str(path), "--out", str(out)])
    tex = out.read_text()
    assert tex.count(r"\begin{table}") == 1 and r"\begin{tabular}{|l|c|c|}" in tex
    assert r"LER ceiling & Loss BP & Ladder BP \\" in tex
    lines = [ln for ln in tex.splitlines() if ln.startswith(r"$\le")]
    assert [ln.split(" & ")[0] for ln in lines] == [
        r"$\le 2\times10^{-3}$", r"$\le 2.5\times10^{-3}$"
    ]  # fmt: skip
    assert all(ln.endswith(r"\\ \hline") for ln in lines)
    loss, ladder = lines[0].split(" & ")[1:]
    # the only loss pick at 2e-3 is at 100 iterations: 80% of 1000, and 1
    # wrong of 800: 1.2e-3 over 1e-3
    lo, hi = relay_tune.wilson(800, 1000)
    l_lo, l_hi = relay_tune.wilson(1, 800)
    assert f"$80.00^{{+{100 * (hi - 0.8):.2f}}}_{{-{100 * (0.8 - lo):.2f}}}$" in loss
    s = 1e-3
    want = f"$(1.2^{{+{(l_hi - 1 / 800) / s:.1f}}}_{{-{(1 / 800 - l_lo) / s:.1f}}}"
    assert want + r"\times10^{-3})$" in loss
    # no wrong output: 0 over its bound's power of ten
    assert r"$(0.0^{+4.3}_{-0.0}\times10^{-3})$" in ladder
    # at 2.5e-3 the loss pick at 300 iterations converges more than at 100
    loss = lines[1].split(" & ")[1]
    assert "$95.00^" in loss and "iterations" not in loss
