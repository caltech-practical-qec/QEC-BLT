"""The LaTeX table of the factor-graph checks (`latex_table.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts" / "logic-factor-graphs")
)

import latex_table  # noqa: E402


@pytest.mark.parametrize(
    ("provenance", "stem", "want"),
    [
        (
            "Gidney",
            "c=surface-code-cnot,p=0.001,noise=uniform,g=css,q=169,b=X,r=14,d2=5",
            ("surface-code-cnot_X_d5", "surface-code CNOT, X, $d=5$"),
        ),
        (
            "Gidney",
            "c=inject[bell]+cultivate,p=0.001,noise=uniform,g=css,q=14,b=Y,r=5,d1=3",
            ("cultivate_bell_d3_p0.001", "cultivation (Bell), $d=3$"),
        ),
        (
            "Bhardwaj",
            "surgery_300_60_14_single_X_o0_full_p0.002_ts11",
            (
                "surgery_300_60_14_X_full",
                "surgery $[[300,60,14]]$, X, full",
            ),
        ),
        (
            "tqec",
            "tqec_three_cnots_Z_d5",
            ("three_cnots_Z_d5", "three CNOTs via surgery, Z, $d=5$"),
        ),
        (
            "tqec",
            "tqec_cz_ZItoZI_d3",
            ("cz_ZItoZI_d3", r"CZ via surgery (ZI $\to$ ZI), $d=3$"),
        ),
        (
            "QEC-Atom",
            "full_shot_memZ",
            (
                "gross144_onebit4_r12_memZ",
                "gross $[[144,12,12]]$, Z",
            ),
        ),
    ],
)
def test_describe(provenance: str, stem: str, want: tuple[str, str]) -> None:
    assert latex_table.describe(provenance, stem) == want


def test_a_row_counts_wires_in_shared_patches_not_pairs(tmp_path: Path) -> None:
    """Two pairs of wires share patches, three wires in all; two inexact nodes."""
    path = tmp_path / "tqec_memory_X_d3.csv"
    path.write_text(
        "check,kind,wire,other_wire,mechanism,location,count,max_diff\n"
        "summary,wires,,,,,33,\n"
        "summary,degenerate_mechanisms,,,,,1,\n"
        "degenerate,,4,,7,,2,\n"
        "inexact_average,common,4,,8,,3,0.5\n"
        "inexact_average,all,5,,9,,4,0.25\n"
        "multi_patch,,1,2,,,2,\n"
        "multi_patch,,2,3,,,2,\n"
    )
    r = latex_table.row("tqec", path)
    assert (r.wires, r.degenerate, r.inexact, r.two_patches) == (33, 1, 2, 3)
    lines = latex_table.latex([r], circuit=True, two_patches=True).splitlines()
    assert lines[0] == r"\begin{tabular}{lllrrrr}"
    assert lines[4] == (
        r"\texttt{memory\_X\_d3} & memory, X, $d=3$ & tqec & 33 & 1 & 2 & 3 \\"
    )
    # by default neither the circuit nor the two-patches column
    lines = latex_table.latex([r]).splitlines()
    assert lines[0] == r"\begin{tabular}{llrrr}"
    assert lines[2] == r"description & provenance & wires & degenerate & inexact \\"
    assert lines[4] == r"memory, X, $d=3$ & tqec & 33 & 1 & 2 \\"
