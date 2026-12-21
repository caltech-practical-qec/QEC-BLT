"""
The size of the body window's factor graph, and the check logic one device
holds when the sub-layers of a pass share it.

A pass visits its checks in 24 sub-layers, the classes of a greedy coloring
(`alg_decoder.gpu.kernels.common.colored_check_order`). The shared logic has
one check unit for each position of a sub-layer, as wide as the widest check
any sub-layer places there: with every sub-layer's checks sorted by size, the
unit at rank j has the largest of the sub-layers' j-th sizes as its inputs.
Its edges are the sum of those maxima, never less than the largest sub-layer.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder import config
from alg_decoder.gpu.kernels.common import colored_check_order, layer_ranges
from scripts.fpga_estimates import window

#: Every sub-layer count the shared logic is also sized at (the paper: "at
#: each count from 16 to 48 sub-layers").
COUNTS = tuple(range(16, 49))


def pass_colorings() -> tuple[int, list[int]]:
    """
    Read the tuned decoder's sub-layer count and its passes' colorings.

    Returns:
        `(K, seeds)`: the sub-layers of a pass, and the coloring seed of each
        of its passes (`check_order` -2 - s is seed s; pass p of a relay with
        `pass_check_perm` takes the next coloring, s + p).

    """
    knobs = config.named(window.CONFIG).decoder.stages[-1].knobs
    first = -2 - int(knobs.check_order)
    if first < 0 or not knobs.pass_check_perm:
        raise ValueError("the config's passes do not each run a colored cut")
    return int(knobs.k), [first + p for p in range(int(knobs.consensus))]


def shared_logic(
    H: sp.csr_matrix, k: int, seed: int
) -> tuple[int, int, npt.NDArray[np.int64]]:
    """
    Size the check logic shared by the sub-layers of one coloring.

    Args:
        H: the window's check matrix.
        k: the number of sub-layers.
        seed: the coloring's seed.

    Returns:
        `(shared, largest, layers)`: the edges of the shared logic, the edges
        of the largest sub-layer, and int64 `[k]` each sub-layer's edges.

    """
    size = np.diff(H.indptr).astype(np.int64)
    order = colored_check_order(H, k, seed=seed)
    ranks = [np.sort(size[order[a:b]])[::-1] for a, b in layer_ranges(H.shape[0], k)]
    width = max(len(r) for r in ranks)
    table = np.zeros((k, width), dtype=np.int64)
    for i, r in enumerate(ranks):
        table[i, : len(r)] = r
    layers = table.sum(axis=1)
    return int(table.max(axis=0).sum()), int(layers.max()), layers


def report() -> list[str]:
    """
    Describe the graph and the shared check logic.

    Returns:
        The report's lines.

    """
    g = window.body_graph()
    H = g.H_csr.tocsr()
    n_pauli = int(g.num_mech_pauli)
    csc = H.tocsc()
    pauli = np.diff(csc[:, :n_pauli].tocsr().indptr)
    loss = np.diff(csc[:, n_pauli:].tocsr().indptr)
    size = pauli + loss
    var = np.diff(csc.indptr)
    k, seeds = pass_colorings()
    lines = [
        "== body window of 24 rounds, gross code memory with atom loss",
        f"checks {H.shape[0]:,}, variable nodes {H.shape[1]:,} "
        f"(Pauli {n_pauli:,}, loss {H.shape[1] - n_pauli:,}), edges {H.nnz:,}",
        f"inputs of a check: mean {size.mean():.1f}, least {size.min()}, most "
        f"{size.max()}; from Pauli mechanisms mean {pauli.mean():.1f}, most "
        f"{pauli.max()}; from loss mechanisms mean {loss.mean():.1f}, most "
        f"{loss.max()}",
        f"checks of a variable: mean {var.mean():.2f}, most {var.max()}",
        f"== shared check logic, {k} sub-layers of {H.shape[0] // k} checks, "
        f"the passes' colorings (seeds {seeds[0]} to {seeds[-1]})",
    ]
    worst_over, worst_shared = 0.0, 0
    for s in seeds:
        shared, largest, layers = shared_logic(H, k, s)
        over = shared / largest - 1
        worst_over, worst_shared = max(worst_over, over), max(worst_shared, shared)
        lines.append(
            f"coloring {s}: sub-layers of {layers.min():,} to {layers.max():,} "
            f"edges; shared logic {shared:,} edges, {over * 100:.2f}% above the "
            f"largest sub-layer"
        )
    lines.append(
        f"over the passes: shared logic at most {worst_shared:,} edges, at most "
        f"{worst_over * 100:.2f}% above a coloring's largest sub-layer"
    )
    lines.append(
        f"== every sub-layer count from {COUNTS[0]} to {COUNTS[-1]}, "
        f"{len(seeds)} colorings each"
    )
    worst_count = 0.0
    for kk in COUNTS:
        rows = [shared_logic(H, kk, s)[:2] for s in seeds]
        over = max(r[0] / r[1] - 1 for r in rows)
        worst_count = max(worst_count, over)
        lines.append(
            f"{kk} sub-layers of {H.shape[0] / kk:.1f} checks: shared logic at "
            f"most {max(r[0] for r in rows):,} edges, at most "
            f"{over * 100:.2f}% above the largest sub-layer"
        )
    lines.append(
        f"over every count: at most {worst_count * 100:.2f}% above the largest "
        f"sub-layer"
    )
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
