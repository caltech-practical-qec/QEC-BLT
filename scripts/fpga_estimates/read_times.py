"""
The time of an iteration and of each read of the tuned decoder on a device,
by the package's own latency model (`alg_decoder.schedule_cost`).

One iteration is a sweep along the ladders and then the sub-layers of checks
one after the other:

    t_iter = (N_sub * C_sub + N_pos + 1) * T_clk

with N_sub the sub-layers, C_sub the clock cycles of a sub-layer pass (an
estimate, 6), N_pos the positions of the longest ladder and T_clk the clock
period of the reference design, 12 ns. A read falls at its iteration count
times t_iter. Input, output, convergence detection and the comparison of the
passes at a read are not timed.
"""

from __future__ import annotations

from alg_decoder import config
from alg_decoder import schedule_cost as sc
from scripts.fpga_estimates import window

#: Clock cycles of a sub-layer pass: the paper's estimate.
SUB_LAYER_CYCLES = 6


def iteration_cycles(n_sub: int, n_pos: int, c_sub: int = SUB_LAYER_CYCLES) -> int:
    """
    Count the clock cycles of one iteration.

    Args:
        n_sub: the sub-layers of a pass.
        n_pos: the positions of the longest ladder.
        c_sub: the clock cycles of a sub-layer pass.

    Returns:
        `n_sub * c_sub + n_pos + 1`.

    """
    return n_sub * c_sub + n_pos + 1


def report() -> list[str]:
    """
    Time the tuned decoder's reads on the body window.

    Returns:
        The report's lines.

    """
    cfg = config.named(window.CONFIG)
    g = window.body_graph()
    costs = sc.graph_costs(g, cfg)
    reads = sc.read_seconds(costs, colored_step_s=SUB_LAYER_CYCLES * sc.CLOCK_S)
    bare = sc.read_seconds(
        costs, colored_step_s=SUB_LAYER_CYCLES * sc.CLOCK_S, sweep=False
    )
    n_sub, n_pos = costs[-1].layers, int(g.max_rounds)
    cycles = iteration_cycles(n_sub, n_pos)
    clock_ns = sc.CLOCK_S * 1e9
    lines = [
        f"== {window.CONFIG} on the body window",
        f"clock period {clock_ns:.0f} ns; sub-layers {n_sub}, {SUB_LAYER_CYCLES} "
        f"cycles each ({SUB_LAYER_CYCLES * clock_ns:.0f} ns); longest ladder "
        f"{n_pos} positions, sweep {n_pos + 1} cycles "
        f"({sc.sweep_seconds(n_pos) * 1e9:.0f} ns)",
        f"one iteration: {n_sub} x {SUB_LAYER_CYCLES} + {n_pos + 1} = {cycles} "
        f"cycles, {cycles * clock_ns:,.0f} ns",
        f"one more cycle a sub-layer adds {n_sub * clock_ns:.0f} ns an iteration, "
        f"{n_sub / cycles * 100:.1f}% of it: every read time scales by "
        f"({n_sub} C_sub + {n_pos + 1}) / {cycles}",
        "== reads",
    ]
    for c, t, t0 in zip(costs, reads, bare, strict=True):
        lines.append(
            f"{c.name}: {c.engines} passes, first leg {c.first_run}, legs of "
            f"{c.leg}; read at {c.cap_iters} iterations: {t * 1e3:.4f} ms "
            f"({t0 * 1e3:.4f} ms without the sweeps)"
        )
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
