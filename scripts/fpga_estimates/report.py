"""
Run every estimate and store its output under `out/`.

    CUDA_VISIBLE_DEVICES= python -m scripts.fpga_estimates.report [name ...]

Without names, all of `PARTS`. Nothing is decoded and no GPU is used; most of
the time goes to building the body window at each of the paper's error rates.
`reference_design` downloads one file from GitHub.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from scripts.fpga_estimates import (
    area,
    engines,
    graph_counts,
    read_times,
    reference_design,
    sweep_units,
)

OUT = Path(__file__).resolve().parent / "out"
PARTS: dict[str, Callable[[], list[str]]] = {
    "graph_counts": graph_counts.report,
    "sweep_units": sweep_units.full_report,
    "engines": engines.report,
    "area": area.report,
    "read_times": read_times.report,
    "reference_design": reference_design.report,
}


def main(names: list[str]) -> None:
    """
    Write the named parts' outputs.

    Args:
        names: keys of `PARTS`; empty for all.

    Raises:
        ValueError: If a name is not a part.

    """
    unknown = set(names) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown part(s) {sorted(unknown)}; known: {list(PARTS)}")
    OUT.mkdir(exist_ok=True)
    for name in names or list(PARTS):
        text = "\n".join(PARTS[name]()) + "\n"
        (OUT / f"{name}.txt").write_text(text)
        print(f"# {name}\n{text}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
