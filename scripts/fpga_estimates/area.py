"""
The LUTs of one pass of the tuned decoder on a device, from the counts of the
other scripts and four prices.

    logic an edge       the reference design's (arXiv:2510.21600, Fig. 5):
                        2,106,738 LUTs for 30,672 edges, 68.7 LUTs an edge
    compare-select unit 24 to 45 LUTs: our rough count for a two-input
                        log-sum of 6-bit words (subtract, select, a small
                        table, add), without and with the additions around
                        it. Not synthesized.
    table               6 LUTs: one 6-input LUT for each bit of a 6-bit
                        result. A shared engine holds one copy for each
                        distinct set of constants among its ladders.
    selector            g / 4 + 1 LUTs a bit for one of g sources: our rough
                        count on 6-input LUTs. Not synthesized.

What is not counted: the selectors of the sub-layers, the routing of the
patch factors' messages, the memory of the window graph's messages and
posteriors, control, and every adder.
"""

from __future__ import annotations

import numpy as np

from alg_decoder.loss.graph import FactorGraph
from scripts.fpga_estimates import engines, graph_counts, window
from scripts.fpga_estimates.reference_design import DESIGN_EDGES, DESIGN_LUTS
from scripts.fpga_estimates.sweep_units import PAIR_UNITS, table_steps, wire_units

#: LUTs of the largest FPGA we know of, an AMD Versal Premium VP1902.
DEVICE_LUTS = 8_460_288
LUTS_AN_EDGE = DESIGN_LUTS / DESIGN_EDGES
UNIT_LUTS = (24, 45)
TABLE_LUTS = 6
WORD_BITS = 6
#: Patch factors the pool evaluates at once; it works through the live ones
#: beside the sub-layers.
POOL_PAIRS = 64


def selector_luts(sources: int) -> float:
    """
    Price one bit of a selector among `sources` inputs.

    Args:
        sources: the inputs it chooses from.

    Returns:
        `sources / 4 + 1` LUTs.

    """
    return sources / 4 + 1


def million(x: float) -> str:
    """Format LUTs in millions."""
    return f"{x / 1e6:.2f} million"


def engine_logic(g: FactorGraph, *, shared: bool) -> tuple[int, int, float, list[str]]:
    """
    Size the sweep engines of a pass and the selectors that feed them.

    An engine is wired for the largest ladder of its kind. Each of its tables
    is held once for each distinct set of constants among the ladders of its
    group. An engine reads and writes one word for each loss mechanism and
    link variable of its ladder, through a selector among the group's ladders
    on its side and one among the group's engines on the ladder's side.

    Args:
        g: the body window's factor graph.
        shared: as `sweep_units.leave_one_out`.

    Returns:
        `(units, tables, selector_luts, lines)`: the compare-select units and
        table copies of all engines and the patch factor pool, the LUTs of the
        engines' selectors, and the lines that describe them.

    """
    c = wire_units(g, shared=shared)
    steps = table_steps(g)
    if [len(s) for s in steps] != c.wire_tables.tolist():
        raise ValueError("the tables' steps and their count disagree")
    rungs = c.rungs
    members = np.diff(np.asarray(g.member_ptr, dtype=np.int64))
    links = np.diff(np.asarray(g.common_ptr, dtype=np.int64))
    wire_of = np.repeat(np.arange(rungs.size), rungs)
    values = np.bincount(wire_of, weights=members + links, minlength=rungs.size)
    units = tables = 0
    selectors = 0.0
    lines = []
    for kind, sel in (("data", rungs >= 2), ("ancilla", rungs == 1)):
        ids = np.flatnonzero(sel)
        n_eng = engines.ENGINES[kind]
        groups = [ids[i : i + engines.GROUP] for i in range(0, ids.size, engines.GROUP)]
        unit = int(c.wire_units[ids].max())
        copies, most = [], 0
        for grp in groups:
            keys = set().union(*(steps[w].keys() for w in grp))
            sets = [len({steps[w].get(key) for w in grp}) for key in keys]
            copies.append(sum(sets))
            most = max(most, *sets)
        words = int(values[ids].max())
        sel_luts = (
            len(groups)
            * words
            * WORD_BITS
            * (
                n_eng * selector_luts(engines.GROUP)
                + engines.GROUP * selector_luts(n_eng)
            )
        )
        units += len(groups) * n_eng * unit
        tables += n_eng * sum(copies)
        selectors += sel_luts
        lines.append(
            f"{kind}: {len(groups)} groups of {engines.GROUP}, {n_eng} engines "
            f"each, {len(groups) * n_eng} engines; an engine has {unit} units "
            f"and at most {max(copies)} table copies (mean {np.mean(copies):.1f}; "
            f"sets of constants of one step in a group: at most {most}); it "
            f"reads {words} {WORD_BITS}-bit words; selectors {million(sel_luts)} "
            f"LUTs"
        )
    units += POOL_PAIRS * PAIR_UNITS
    lines.append(
        f"patch factor pool: {POOL_PAIRS} patch factors at once, "
        f"{POOL_PAIRS * PAIR_UNITS} units"
    )
    return units, tables, selectors, lines


def report() -> list[str]:
    """
    Add up the LUTs of one pass.

    Returns:
        The report's lines.

    """
    g = window.body_graph()
    H = g.H_csr.tocsr()
    k, seeds = graph_counts.pass_colorings()
    shared_edges = max(graph_counts.shared_logic(H, k, s)[0] for s in seeds)
    check_luts = shared_edges * LUTS_AN_EDGE
    lines = [
        f"== prices: {LUTS_AN_EDGE:.2f} LUTs an edge; {UNIT_LUTS[0]} to "
        f"{UNIT_LUTS[1]} a compare-select unit; {TABLE_LUTS} a table; device "
        f"{DEVICE_LUTS:,} LUTs",
        f"logic for every edge: {H.nnz:,} edges, {H.nnz / DESIGN_EDGES:.1f} times "
        f"the reference design's; {million(H.nnz * LUTS_AN_EDGE)} LUTs, "
        f"{H.nnz * LUTS_AN_EDGE / DEVICE_LUTS:.2f} devices",
        f"shared check logic: {shared_edges:,} edges, {million(check_luts)} LUTs",
    ]
    for shared in (True, False):
        how = "shared" if shared else "direct"
        lines.append(f"== {how} leave-one-out sums: own sweep logic for every ladder")
        for patches in (False, True):
            c = wire_units(window.body_graph(patches=patches), shared=shared)
            lo, hi = (
                c.total_units * u + c.total_tables * TABLE_LUTS for u in UNIT_LUTS
            )
            lines.append(
                f"{'with' if patches else 'without'} patch factors: "
                f"{c.total_units:,} units, {c.total_tables:,} tables: "
                f"{million(lo)} to {million(hi)} LUTs, {lo / check_luts:.2f} to "
                f"{hi / check_luts:.2f} times the shared check logic"
            )
        lines.append(f"== {how} leave-one-out sums: engines shared by groups")
        units, tables, selectors, described = engine_logic(g, shared=shared)
        lo, hi = (units * u + tables * TABLE_LUTS for u in UNIT_LUTS)
        lines += [
            *described,
            f"engines and pool: {units:,} units, {tables:,} table copies: "
            f"{million(lo)} to {million(hi)} LUTs; their selectors "
            f"{million(selectors)}",
            f"one pass: shared check logic {million(check_luts)} + engines "
            f"{million(lo)} to {million(hi)} + selectors {million(selectors)} = "
            f"{million(check_luts + lo + selectors)} to "
            f"{million(check_luts + hi + selectors)} LUTs: "
            f"{(check_luts + lo + selectors) / DEVICE_LUTS * 100:.1f}% to "
            f"{(check_luts + hi + selectors) / DEVICE_LUTS * 100:.1f}% of the "
            f"device",
        ]
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
