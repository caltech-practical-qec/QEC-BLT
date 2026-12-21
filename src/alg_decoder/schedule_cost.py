"""
The latency model: what a GPU stage's schedule costs in time on an FPGA.

A BP engine in logic updates one layer of the layered schedule per pass. A
device that holds `C` edges at once takes `ceil(E_k / C)` passes for a layer of
`E_k` edges. A loss stage also runs a ladder sweep before the layers of every
`ladder_every`-th iteration, one clock cycle per hop of the longest wire:

    passes per iteration = sum over the K layers of ceil(E_k / C)
    time = sum over the iterations of (step_s * passes + sweep_s)
    sweep_s = CLOCK_S * (R_max + 1) on an iteration that sweeps, else 0

Calibration: IBM's Relay-BP decoder of the gross code on a VU19P (arXiv
2510.21600), a flooding iteration in two 12 ns cycles; a device's capacity
scales its graph by LUT count. `COLORED_STEP_S` is an estimate, not a placed
design. A stage is read at its cap (`cap_iters`); stages and consensus passes
run side by side from the window's arrival (`read_seconds`, `usable_from`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.flops import FLOPS_PER_NNZ_ITER
from alg_decoder.gpu.kernels.common import (
    COLORED,
    canonical_csr,
    layer_ranges,
    schedule_order,
)

if TYPE_CHECKING:
    import scipy.sparse as sp

    from alg_decoder.config import Config, StageConfig
    from alg_decoder.loss.graph import FactorGraph

#: One clock cycle of IBM's design (arXiv 2510.21600).
CLOCK_S = 12e-9
#: One pass: IBM's flooding iteration, two cycles.
STEP_S = 2 * CLOCK_S
#: A pass with a third cycle for a check of our degree.
DEEP_STEP_S = 3 * CLOCK_S
#: A pass of a layer of a colored cut, each input behind a selector: six
#: cycles.
COLORED_STEP_S = 6 * CLOCK_S
#: The edges of the decoding graph that design holds at once (arXiv
#: 2607.28795's rebuild of it, footnote 12), on the VU19P's LUTs.
IBM_EDGES = 30_672
IBM_LUTS = 4_085_760
#: Orders drawn for a relay that reshuffles its checks every leg: its layers'
#: sizes, so its passes, are a mean over them.
RESHUFFLE_DRAWS = 32
#: The stage kinds that run relay passes: one pass's schedule, `consensus`
#: passes side by side.
RELAY_KINDS = (
    "gpu_relay",
    "gpu_relay_agree",
    "gpu_relay_largest",
    # the same schedules with fixed-point messages (`stages.gpu.QUANT_KINDS`)
    "gpu_relay_agree_quant",
    "gpu_relay_largest_quant",
    # and wholly in fixed point (`stages.gpu.FIXED_KINDS`)
    "gpu_relay_agree_fixed",
    "gpu_relay_largest_fixed",
)


@dataclass(frozen=True)
class Device:
    """
    An FPGA as the model sees it: its LUTs.

    Attributes:
        name: the device.
        luts: its 6-input LUTs, from the vendor's table.

    """

    name: str
    luts: int

    @property
    def capacity(self) -> float:
        """Edges it holds at once, at the density and fill of IBM's design."""
        return IBM_EDGES * self.luts / IBM_LUTS


#: The devices latency is quoted on: `vp1902`, the largest; `vu19p`, IBM's;
#: three smaller ones, for how a time grows as the device shrinks.
DEVICES = {
    "vp1902": Device("AMD Versal Premium VP1902", 8_460_288),
    "vu19p": Device("AMD Virtex UltraScale+ VU19P", IBM_LUTS),
    "u55c": Device("AMD Alveo U55C (VU47P)", 1_304_000),
    "vc1902": Device("AMD Versal AI Core VC1902", 899_840),
    "ve2802": Device("AMD Versal AI Edge VE2802", 520_704),
}
#: The device a latency is quoted on unless another is named.
REFERENCE = "vp1902"


def sweep_seconds(max_rounds: int) -> float:
    """
    Time one ladder sweep.

    A wire of R rounds has R + 1 hops on its longest path (the backward pass
    runs beside the forward one); a hop is one clock cycle.

    Args:
        max_rounds: the most rounds of any wire of the graph
            (`loss.graph.FactorGraph.max_rounds`); 0: a graph without wires.

    Returns:
        `CLOCK_S * (max_rounds + 1)`; 0.0 for a graph without wires.

    Raises:
        ValueError: If `max_rounds` is negative.

    """
    if max_rounds < 0:
        raise ValueError(f"a wire's rounds are not negative, got {max_rounds}")
    return CLOCK_S * (max_rounds + 1) if max_rounds else 0.0


def iteration_seconds(
    passes: npt.ArrayLike,
    max_rounds: npt.ArrayLike,
    sweep_every: npt.ArrayLike,
    *,
    step_s: float = STEP_S,
    sweep: bool = True,
) -> npt.NDArray[np.float64]:
    """
    Time one iteration from its passes and sweeps (the arrays broadcast).

    Args:
        passes: the passes of an iteration (`StageCost.passes_per_iter`).
        max_rounds: as `sweep_seconds`, of the graph the stage decodes.
        sweep_every: the iterations between a stage's sweeps
            (`StageCost.sweep_every`); 0: it runs none.
        step_s: the seconds of a pass: `STEP_S`, or `DEEP_STEP_S`.
        sweep: whether the sweep's time is counted.

    Returns:
        float64, `step_s * passes` plus a sweep's seconds over `sweep_every`:
        the mean over the iterations of a stage that sweeps every few.

    Raises:
        ValueError: If `step_s` is not positive or a count is negative.

    """
    p = np.asarray(passes, dtype=np.float64)
    r = np.asarray(max_rounds, dtype=np.int64)
    every = np.asarray(sweep_every, dtype=np.int64)
    if step_s <= 0 or (r < 0).any() or (every < 0).any():
        raise ValueError("a pass takes time, and rounds and iterations count from 0")
    on = sweep & (every > 0) & (r > 0)
    swept = np.where(on, CLOCK_S * (r + 1) / np.maximum(every, 1), 0.0)
    out: npt.NDArray[np.float64] = step_s * p + swept
    return out


def layer_edges(
    H: sp.spmatrix | npt.NDArray[np.generic], k: int, check_order: int = 0
) -> npt.NDArray[np.int64]:
    """
    Count the edges of each layer of a layered schedule.

    Args:
        H: the check matrix the stage decodes on.
        k: the stage's layer count (`BpKnobs.k`), clamped to the checks.
        check_order: the order the schedule visits the checks in
            (`common.schedule_order`).

    Returns:
        int64 `[K]`, each layer's edges, in schedule order.

    """
    csr = canonical_csr(H)
    row_nnz = np.diff(csr.indptr).astype(np.int64)
    m = int(row_nnz.size)
    order = schedule_order(csr, min(int(k), m), check_order)
    if order is not None:
        row_nnz = row_nnz[order]
    ends = np.concatenate([[0], np.cumsum(row_nnz)])
    return np.array(
        [ends[le] - ends[ls] for ls, le in layer_ranges(m, min(int(k), m))],
        dtype=np.int64,
    )


def n_passes(edges: npt.ArrayLike, capacity: float | None) -> int:
    """
    Count the passes one iteration takes.

    Args:
        edges: each layer's edges.
        capacity: edges the logic holds at once; None for logic that holds any
            layer whole.

    Returns:
        The passes: the layers, each split over what the logic holds.

    Raises:
        ValueError: If `capacity` is not positive.

    """
    e = np.asarray(edges, dtype=np.int64)
    if capacity is None:
        return int(e.size)
    if capacity <= 0:
        raise ValueError(f"a device holds a positive number of edges, got {capacity}")
    # an empty layer is still a step of the schedule
    return int(np.maximum(1, np.ceil(e / float(capacity))).sum())


@dataclass(frozen=True)
class StageCost:
    """
    A GPU stage's schedule on one graph.

    Attributes:
        name: the stage's name.
        kind: its kind.
        layers: K, the layers of an iteration.
        edges: the graph's edges, an iteration's work (`flops`).
        cap_iters: the iterations one consensus pass runs on a shot it rejects.
        engines: the decodes it runs side by side: its consensus passes.
        orders: each priced check order's layer edges (one, or `RESHUFFLE_DRAWS`
            for a reshuffling relay; later `pass_check_perm` passes as the first).
        sweep_every: its `ladder_every`; 0: it runs no ladder.
        max_rounds: the most rounds of any wire of its graph; 0 with no ladder.
        colored: its layers are a colored cut (`check_order` <= -2).
        first_run: a relay's plain start (`gamma0_iters`); 0 for a BP stage.
        leg: each later relay run's iterations (`leg_max_iter`); 0 for a BP
            stage. Each run sweeps on its first iteration.

    """

    name: str
    kind: str
    layers: int
    edges: int
    cap_iters: int
    engines: int
    orders: tuple[tuple[int, ...], ...]
    sweep_every: int = 0
    max_rounds: int = 0
    colored: bool = False
    first_run: int = 0
    leg: int = 0

    def passes_per_iter(self, capacity: float | None = None) -> float:
        """
        Give the passes of one iteration.

        Args:
            capacity: edges the logic holds at once; None for unlimited logic,
                where the passes are the layers.

        Returns:
            The passes, a mean over a reshuffling relay's orders.

        """
        return float(np.mean([n_passes(o, capacity) for o in self.orders]))

    def passes(
        self, iters: npt.ArrayLike, capacity: float | None = None
    ) -> npt.NDArray[np.float64]:
        """
        Price iteration counts in passes.

        Args:
            iters: iterations run (a stage's `accept_iters`, or its cap);
                negative entries (no accept) stay negative.
            capacity: as `passes_per_iter`.

        Returns:
            float64, the passes; -1 where `iters` is negative.

        """
        it = np.asarray(iters, dtype=np.float64)
        return np.where(it < 0, -1.0, it * self.passes_per_iter(capacity))

    def iter_seconds(
        self,
        device: str = REFERENCE,
        *,
        step_s: float = STEP_S,
        sweep: bool = True,
    ) -> float:
        """
        Time one iteration on a device, the mean over iterations that sweep
        every few (over one leg for a relay, or its plain start where no leg
        runs).

        Args:
            device: a key of `DEVICES`.
            step_s: the seconds of a pass.
            sweep: whether the ladder sweep's time is counted.

        Returns:
            The seconds.

        """
        passes = self.passes_per_iter(DEVICES[device].capacity)
        if not (sweep and self.leg and self.sweep_every and self.max_rounds):
            return float(
                iteration_seconds(
                    passes,
                    self.max_rounds,
                    self.sweep_every,
                    step_s=step_s,
                    sweep=sweep,
                )
            )
        layers = float(iteration_seconds(passes, 0, 0, step_s=step_s))
        if self.cap_iters > self.first_run:
            # the sweeps of one leg: each leg begins with one
            held = float(self.sweeps(self.first_run + self.leg)) - float(
                self.sweeps(self.first_run)
            )
            run = self.leg
        else:
            # a read of the plain start alone: no leg is run
            held, run = float(self.sweeps(self.cap_iters)), self.cap_iters
        if not run:
            return layers
        return layers + sweep_seconds(self.max_rounds) * held / run

    def sweeps(self, iters: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Count the ladder sweeps of a run of iterations from the first.

        Args:
            iters: iterations run; negative entries (no accept) count none.

        Returns:
            float64, `ceil(n / sweep_every)` per run of n iterations; a BP
            stage is one run, a relay its plain start then its legs. 0 for a
            stage that runs no sweep.

        """
        it = np.maximum(np.asarray(iters, dtype=np.float64), 0.0)
        if not (self.sweep_every and self.max_rounds):
            return np.zeros_like(it)
        every = self.sweep_every
        if not self.leg:
            one_run: npt.NDArray[np.float64] = np.ceil(it / every)
            return one_run
        head = np.minimum(it, float(self.first_run))
        legs, part = np.divmod(it - head, float(self.leg))
        out: npt.NDArray[np.float64] = (
            np.ceil(head / every)
            + legs * np.ceil(self.leg / every)
            + np.ceil(part / every)
        )
        return out

    def seconds(
        self,
        iters: npt.ArrayLike,
        device: str = REFERENCE,
        *,
        step_s: float = STEP_S,
        sweep: bool = True,
    ) -> Any:
        """
        Price iteration counts in seconds on a device: their passes and the
        sweeps they hold (`sweeps`).

        Args:
            iters: as `passes`.
            device: a key of `DEVICES`.
            step_s: as `iter_seconds`.
            sweep: as `iter_seconds`.

        Returns:
            float64, the seconds; -1 where `iters` is negative.

        Raises:
            ValueError: If `step_s` is not positive.

        """
        if step_s <= 0:
            raise ValueError(f"a pass takes time, got step_s={step_s}")
        it = np.asarray(iters, dtype=np.float64)
        passes = it * self.passes_per_iter(DEVICES[device].capacity)
        swept = self.sweeps(it) * sweep_seconds(self.max_rounds) if sweep else 0.0
        return np.where(it < 0, -1.0, step_s * passes + swept)

    def flops(self, iters: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Price iteration counts in operations, one engine's (`flops`).

        Args:
            iters: as `passes`.

        Returns:
            float64, the operations; -1 where `iters` is negative.

        """
        it = np.asarray(iters, dtype=np.float64)
        return np.where(it < 0, -1.0, it * self.edges * FLOPS_PER_NNZ_ITER)


def cap_iters(stage: StageConfig) -> int:
    """
    Give the iterations a GPU stage runs on a shot it does not accept.

    Args:
        stage: a `gpu_bp`, `gpu_bp_split` or relay (`RELAY_KINDS`) stage.

    Returns:
        A BP stage's `iters` (each check type's, on a `gpu_bp_split`); a
        relay's leg 0 and every disordered leg, one consensus pass's.

    Raises:
        ValueError: If the stage is not a GPU stage.

    """
    kn = stage.knobs
    if stage.kind in ("gpu_bp", "gpu_bp_split"):
        return int(kn.iters)
    if stage.kind in RELAY_KINDS:
        return int(kn.gamma0_iters) + int(kn.num_sets) * int(kn.leg_max_iter)
    raise ValueError(f"stage {stage.name!r} of kind {stage.kind!r} has no schedule")


def stage_cost(
    H: sp.spmatrix | npt.NDArray[np.generic],
    stage: StageConfig,
    *,
    max_rounds: int,
) -> StageCost:
    """
    Read a GPU stage's schedule on the graph it decodes.

    The whole graph is priced, even for a stage that removes frozen
    mechanisms (`remove_frozen`).

    Args:
        H: the check matrix of the window kind (or circuit) it decodes.
        stage: the stage.
        max_rounds: the most rounds of any wire of that graph
            (`loss.graph.FactorGraph.max_rounds`); 0 for a graph without wires
            or a decoder that runs no ladder.

    Returns:
        Its cost.

    Raises:
        ValueError: If the stage is not a GPU stage, or `max_rounds` is
            negative.

    """
    kn = stage.knobs
    cap = cap_iters(stage)
    if max_rounds < 0:
        raise ValueError(f"a wire's rounds are not negative, got {max_rounds}")
    csr = canonical_csr(H)
    m = int(csr.shape[0])
    if stage.kind in RELAY_KINDS and int(kn.reshuffle) and not int(kn.check_order):
        rng = np.random.default_rng(int(kn.reshuffle))
        row_nnz = np.diff(csr.indptr).astype(np.int64)
        ranges = layer_ranges(m, min(int(kn.k), m))
        orders = []
        for _ in range(RESHUFFLE_DRAWS):
            ends = np.concatenate([[0], np.cumsum(row_nnz[rng.permutation(m)])])
            orders.append(tuple(int(ends[le] - ends[ls]) for ls, le in ranges))
    else:
        orders = [tuple(int(e) for e in layer_edges(csr, kn.k, int(kn.check_order)))]
    return StageCost(
        name=stage.name,
        kind=stage.kind,
        layers=min(int(kn.k), m),
        edges=int(csr.nnz),
        cap_iters=cap,
        engines=int(getattr(kn, "consensus", 1)),
        orders=tuple(orders),
        sweep_every=int(kn.ladder_every) if max_rounds else 0,
        max_rounds=int(max_rounds),
        colored=stage.kind in RELAY_KINDS and int(kn.check_order) <= COLORED,
        first_run=int(kn.gamma0_iters) if stage.kind in RELAY_KINDS else 0,
        leg=int(kn.leg_max_iter) if stage.kind in RELAY_KINDS else 0,
    )


def cascade_costs(
    H: sp.spmatrix | npt.NDArray[np.generic],
    cfg: Config,
    *,
    max_rounds: int,
    split: tuple[sp.spmatrix, int] | None = None,
) -> list[StageCost]:
    """
    Read the schedule of every GPU stage of a config, in cascade order.

    Args:
        H: the check matrix they decode.
        cfg: the config.
        max_rounds: as `stage_cost`; ignored at `blend_alpha` 0.
        split: the graph a `gpu_bp_split` stage decodes instead, with its
            most rounds (`gpu.split.pair_graph`): its two check types' graphs
            side by side on one engine.

    Returns:
        One `StageCost` per `gpu_bp` / `gpu_bp_split` / relay stage.

    Raises:
        ValueError: If a `gpu_bp_split` stage has no `split` graph.

    """
    csr = canonical_csr(H)
    on = cfg.decoder.blend_alpha > 0
    out = []
    for st in cfg.decoder.stages:
        if st.kind == "gpu_bp" or st.kind in RELAY_KINDS:
            out.append(stage_cost(csr, st, max_rounds=int(max_rounds) if on else 0))
        elif st.kind == "gpu_bp_split":
            if split is None:
                raise ValueError(
                    f"stage {st.name!r} decodes each check type alone: its cost "
                    "needs their graph (`gpu.split.pair_graph`), not the window's"
                )
            out.append(stage_cost(split[0], st, max_rounds=int(split[1]) if on else 0))
    return out


def graph_costs(g: FactorGraph, cfg: Config) -> list[StageCost]:
    """
    Read the schedule of every GPU stage of a config on one factor graph.

    Args:
        g: the factor graph of a window kind (or a circuit) under the config's
            loss model (`loss.graph.factor_graph`); with a `gpu_bp_split`
            stage in the config, one that has its detectors' check types.
        cfg: the config.

    Returns:
        `cascade_costs` on the graph's check matrix and most rounds, a
        `gpu_bp_split` stage on its two check types' graphs side by side.

    Raises:
        ValueError: If the config has a `gpu_bp_split` stage and the graph no
            check types.

    """
    split = None
    if any(st.kind == "gpu_bp_split" for st in cfg.decoder.stages):
        from alg_decoder.gpu.split import pair_graph

        split = pair_graph(g)
    return cascade_costs(g.H_csr, cfg, max_rounds=int(g.max_rounds), split=split)


def read_seconds(
    costs: Sequence[StageCost],
    device: str = REFERENCE,
    *,
    whole_step_s: float = DEEP_STEP_S,
    one_type_step_s: float = STEP_S,
    colored_step_s: float = COLORED_STEP_S,
    sweep: bool = True,
) -> npt.NDArray[np.float64]:
    """
    Time each stage's read: its cap's iterations on a device, with the
    sweeps they hold.

    Args:
        costs: the stages' costs, in cascade order (`graph_costs`).
        device: a key of `DEVICES`.
        whole_step_s: the seconds of a pass of a stage on the whole window.
        one_type_step_s: those of a pass of a `gpu_bp_split` stage.
        colored_step_s: those of a pass of a whole-window stage whose layers
            are a colored cut (`StageCost.colored`).
        sweep: whether the ladder sweep's time is counted.

    Returns:
        float64 `[n_stages]`, the seconds after the window's arrival at which
        each stage is read.

    """
    return np.array(
        [
            float(
                c.seconds(
                    c.cap_iters,
                    device,
                    step_s=one_type_step_s
                    if c.kind == "gpu_bp_split"
                    else (colored_step_s if c.colored else whole_step_s),
                    sweep=sweep,
                )
            )
            for c in costs
        ],
        dtype=np.float64,
    )


def usable_from(caps: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Give the latest time each stage's accepts can be used: the longest read
    up to and including it, the stages running side by side.

    Args:
        caps: each stage's read, in cascade order (`read_seconds`; any unit).

    Returns:
        The running maximum: a staircase when the reads rise.

    """
    return np.maximum.accumulate(np.asarray(caps, dtype=np.float64))


__all__ = [
    "CLOCK_S",
    "COLORED_STEP_S",
    "DEEP_STEP_S",
    "DEVICES",
    "IBM_EDGES",
    "IBM_LUTS",
    "REFERENCE",
    "RESHUFFLE_DRAWS",
    "STEP_S",
    "Device",
    "StageCost",
    "cap_iters",
    "cascade_costs",
    "graph_costs",
    "iteration_seconds",
    "layer_edges",
    "n_passes",
    "read_seconds",
    "stage_cost",
    "sweep_seconds",
    "usable_from",
]
