"""
The reference design's decoding graph: the gross-code decoding matrix that
IBM publishes with Relay-BP, the graph its FPGA decoder (arXiv:2510.21600)
holds. That paper gives the design's LUTs but not its edges or the inputs of
a check; arXiv:2607.28795 (App. I, footnote 12) rebuilt the edge count,
30,672. This script reads both from the published matrix.

It downloads one file from GitHub at a pinned commit into a new temporary
directory, checks its SHA-256 and reads it with numpy alone (no pickle).

    python -m scripts.fpga_estimates.reference_design
"""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

#: IBM's Relay-BP repository at the commit the matrix was read at.
URL = (
    "https://raw.githubusercontent.com/trmue/relay/"
    "5eb5b8fc61b2169066962ef90e4a6826024b5565/"
    "crates/relay_bp/data/144_12_12_Hdec.npz"
)
SHA256 = "d50d0f50f5089f6f0ceb62b927f0096e5e228942fd6b6153c7fb95348f04a201"
#: The reference design on its device (arXiv:2510.21600, Fig. 5): LUTs used.
DESIGN_LUTS = 2_106_738
DESIGN_EDGES = 30_672


def report() -> list[str]:
    """
    Read the published matrix and describe the reference design's graph.

    Returns:
        The report's lines.

    Raises:
        ValueError: If the downloaded file is not the pinned one.

    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Hdec.npz"
        with urllib.request.urlopen(URL, timeout=60) as r:  # noqa: S310
            path.write_bytes(r.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA256:
            raise ValueError(f"{URL}: SHA-256 {digest}, expected {SHA256}")
        with np.load(path, allow_pickle=False) as z:
            shape = tuple(int(x) for x in z["shape"])
            indptr = np.asarray(z["indptr"], dtype=np.int64)
            fmt = z["format"].item()
            fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
    if fmt != "csr":
        raise ValueError(f"the matrix is stored as {fmt}, expected csr")
    inputs = np.diff(indptr)
    edges = int(indptr[-1])
    used = inputs[inputs > 0]
    return [
        "== IBM's 144_12_12_Hdec.npz (trmue/relay at 5eb5b8fc)",
        f"checks {shape[0]:,}, variables {shape[1]:,}, edges {edges:,}",
        f"inputs of a check: most {inputs.max()}; mean over the "
        f"{used.size} checks that have inputs {used.mean():.2f}; by size "
        f"{sorted(Counter(inputs.tolist()).items())}",
        f"the design's LUTs an edge: {DESIGN_LUTS:,} / {DESIGN_EDGES:,} = "
        f"{DESIGN_LUTS / DESIGN_EDGES:.2f}; edges match: {edges == DESIGN_EDGES}",
    ]


if __name__ == "__main__":
    print("\n".join(report()))
