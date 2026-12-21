"""
The stored outputs of `scripts/fpga_estimates` are what the code gives.

Host only. Each part is rebuilt as `report` builds it; `engines` (slow) and
`reference_design` (a download) are left out.
"""

from __future__ import annotations

import pytest

from scripts.fpga_estimates import report

PARTS = ("graph_counts", "sweep_units", "read_times", "area")


@pytest.mark.slow
@pytest.mark.parametrize("name", PARTS)
def test_the_stored_output_is_what_the_code_gives(name: str) -> None:
    text = "\n".join(report.PARTS[name]()) + "\n"
    assert (report.OUT / f"{name}.txt").read_text(encoding="utf-8") == text
