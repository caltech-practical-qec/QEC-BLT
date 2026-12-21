r"""
Write the factor-graph checks of every circuit as one LaTeX table.

Reads every `*.csv` that `check_factor_graphs.py` wrote below the folders
`gidney_circuits`, `bhardwaj_circuits`, `tqec_circuits` and `qec_atom_circuits`
of `--checks`; nothing is rebuilt. One row per circuit, grouped by provenance,
smallest first, in the columns (`circuit` with `--circuit` and `two patches`
with `--two-patches` only)

    circuit       a short name, read off the file name
    description   what the circuit is, read off the file name
    provenance    Gidney, Bhardwaj, tqec or QEC-Atom
    wires         the factor graph's wires
    degenerate    loss mechanisms on two or more nodes of their wire
    inexact       nodes whose averaged prior is not exact, every node kind
    two patches   wires in some pair of wires sharing two or more patches

The table uses `booktabs` (`\usepackage{booktabs}`).

Usage:

    python scripts/logic-factor-graphs/latex_table.py [--checks DIR] [--out FILE]
        [--circuit] [--two-patches]
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[2]
CHECKS = REPO / "external-circuits" / "factor-graph-checks-anti-commons"
#: provenance -> its folder under the checks folder
FOLDERS = {
    "Gidney": "gidney_circuits",
    "Bhardwaj": "bhardwaj_circuits",
    "tqec": "tqec_circuits",
    "QEC-Atom": "qec_atom_circuits",
}
#: tqec gadget -> its description (tqec compiles every gate to lattice surgery)
TQEC_GADGETS = {
    "memory": "memory",
    "stability": "stability",
    "cnot": "CNOT via surgery",
    "move_rotation": "move-rotation via surgery",
    "three_cnots": "three CNOTs via surgery",
    "steane_encoding": "Steane encoding via surgery",
    "cz": "CZ via surgery",
}


class Row(NamedTuple):
    """One circuit's row (module docstring)."""

    circuit: str
    description: str
    provenance: str
    wires: int
    degenerate: int
    inexact: int
    two_patches: int


def _gidney(stem: str) -> tuple[str, str]:
    """A Gidney circuit's name and description: its file name is `key=value,...`."""
    params = dict(kv.split("=", 1) for kv in stem.split(",") if "=" in kv)
    kind = params["c"]
    if kind == "surface-code-cnot":
        basis, d = params["b"], params["d2"]
        return f"surface-code-cnot_{basis}_d{d}", f"surface-code CNOT, {basis}, $d={d}$"
    if kind.endswith("+cultivate"):  # e.g. inject[bell]+cultivate
        injection = kind[kind.index("[") + 1 : kind.index("]")]
        d, p = params["d1"], params["p"]
        shown = injection.replace("bell", "Bell")
        return f"cultivate_{injection}_d{d}_p{p}", f"cultivation ({shown}), $d={d}$"
    if kind == "escape-to-big-color-code":
        d1, d2 = params["d1"], params["d2"]
        return f"color-code-escape_d{d1}_d{d2}", rf"color-code escape, $d={d1}\to{d2}$"
    return kind, kind


def _bhardwaj(stem: str) -> tuple[str, str]:
    """A Bhardwaj circuit's: e.g. `surgery_300_60_14_single_X_o0_full_...`."""
    m = re.match(r"surgery_(\d+)_(\d+)_(\d+)_single_([XZ])", stem)
    if m is None:
        return stem, stem
    n, k, d, basis = m.groups()
    version = "full" if "_full_" in stem else "short"
    return (
        f"surgery_{n}_{k}_{d}_{basis}_{version}",
        f"surgery $[[{n},{k},{d}]]$, {basis}, {version}",
    )


def _tqec(stem: str) -> tuple[str, str]:
    """A tqec circuit's: `tqec_<gadget>_<basis or CZ flow>_d<d>`."""
    m = re.match(r"tqec_(.+)_([^_]+)_d(\d+)$", stem)
    if m is None:
        return stem, stem
    gadget, basis, d = m.groups()
    what = TQEC_GADGETS.get(gadget, gadget.replace("_", " "))
    if gadget == "cz":  # a CZ is given by the flow it supports, e.g. ZItoZI
        flow = basis.replace("to", r" $\to$ ")
        return f"cz_{basis}_d{d}", f"{what} ({flow}), $d={d}$"
    return f"{gadget}_{basis}_d{d}", f"{what}, {basis}, $d={d}$"


def _qec_atom(stem: str) -> tuple[str, str]:
    """A QEC-Atom full shot's: `full_shot_mem<B>` (`qec_atom_circuits.py`)."""
    basis = stem.rsplit("mem", 1)[-1]
    return f"gross144_onebit4_r12_mem{basis}", f"gross $[[144,12,12]]$, {basis}"


#: provenance -> how its circuits' names and descriptions are read
DESCRIBE = {
    "Gidney": _gidney,
    "Bhardwaj": _bhardwaj,
    "tqec": _tqec,
    "QEC-Atom": _qec_atom,
}


def describe(provenance: str, stem: str) -> tuple[str, str]:
    """A circuit's short name and description, from its file name's stem."""
    return DESCRIBE[provenance](stem)


def row(provenance: str, path: Path) -> Row:
    """The row of one circuit's CSV."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    summary = {r["kind"]: r["count"] for r in rows if r["check"] == "summary"}
    shared = {
        w
        for r in rows
        if r["check"] == "multi_patch"
        for w in (r["wire"], r["other_wire"])
    }
    name, description = describe(provenance, path.stem)
    return Row(
        circuit=name,
        description=description,
        provenance=provenance,
        wires=int(summary["wires"]),
        degenerate=int(summary["degenerate_mechanisms"]),
        inexact=sum(1 for r in rows if r["check"] == "inexact_average"),
        two_patches=len(shared),
    )


def latex(rows: list[Row], circuit: bool = False, two_patches: bool = False) -> str:
    """
    The rows as a `booktabs` tabular, a rule between provenances.

    Sized for the full width of a two-column page (`table*`).
    """
    head = ["description", "provenance", "wires", "degenerate", "inexact"]
    align = "llrrr"
    if circuit:
        head, align = ["circuit", *head], "l" + align
    if two_patches:
        head, align = [*head, "two patches"], align + "r"
    lines = [
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        if i and r.provenance != rows[i - 1].provenance:
            lines.append(r"\midrule")
        cells: list[object] = [r.description, r.provenance, r.wires, r.degenerate]
        cells.append(r.inexact)
        if circuit:
            cells.insert(0, r"\texttt{" + r.circuit.replace("_", r"\_") + "}")
        if two_patches:
            cells.append(r.two_patches)
        lines.append(" & ".join(str(c) for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the table (module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--checks", type=Path, default=CHECKS, help="the CSVs' folder")
    parser.add_argument(
        "--out", type=Path, help="default: <checks>/factor_graph_table.txt"
    )
    parser.add_argument("--circuit", action="store_true", help="add the circuit column")
    parser.add_argument(
        "--two-patches", action="store_true", help="add the two-patches column"
    )
    args = parser.parse_args()
    rows = []
    for provenance, folder in FOLDERS.items():
        found = [
            row(provenance, p) for p in sorted((args.checks / folder).rglob("*.csv"))
        ]
        rows += sorted(found, key=lambda r: (r.wires, r.circuit))
    out = args.out or args.checks / "factor_graph_table.txt"
    out.write_text(latex(rows, args.circuit, args.two_patches))
    print(f"{len(rows)} circuits -> {out}")


if __name__ == "__main__":
    main()
