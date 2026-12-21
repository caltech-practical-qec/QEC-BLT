"""
The CPU stage: one strategy run as a cascade stage on a batch.

A stage decodes its batch shot by shot (the C kernel is single-shot) on a
thread pool, over the `engine.CpuEngine` that every CPU stage of a cascade on
one context shares. A shot's state passes between CPU stages in its
`ShotCarry`. A shot's work is recorded once, where it leaves the CPU stages:
under the accepting strategy's method ("bp_p0" .. "bp_p4"), or as "fail" by
the cascade's last CPU stage.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.flops import CostRecord, CostTotals

if TYPE_CHECKING:
    from alg_decoder.protocol import ShotBatch, StageOut

    from .engine import CpuEngine
    from .strategies import Strategy


@dataclass
class ShotCarry:
    """
    What one shot carries from a CPU stage to the next.

    Attributes:
        key: `engine.shot_key` of its detector values: every leg's seed
            derives from it.
        best_res: the residual of `best_llr`.
        best_llr: float32 `[n_mech]` the lowest-residual posterior so far
            among the legs that did not accept; the IP's warm start if no
            stage accepts the shot.
        cost: the shot's work over its CPU stages so far.
        rungs: most live rungs any of its ladder legs swept.
        elapsed: seconds its CPU stages have spent on it, the wall budget's
            clock (excluding its wait for the rest of the batch).
        over: whether the budget ran out; the remaining CPU stages pass it
            through.

    """

    key: int
    best_res: int
    best_llr: npt.NDArray[np.float32] | None = None
    cost: CostRecord = field(default_factory=CostRecord)
    rungs: int = 0
    elapsed: float = 0.0
    over: bool = False


@dataclass
class CpuStage:
    """
    One CPU strategy as a batch stage.

    Attributes:
        engine: the engine shared by the cascade's CPU stages on one context.
        block: the strategy (`strategies.P0Sweep` .. `P4RelayTable`).
        name: the stage's name; it keys the stage's timing.
        label: the label its accepts are recorded as.
        threads: worker threads.
        last_cpu: the cascade's last CPU stage, which records a failed shot's
            work as "fail".
        terminal: the cascade's last stage, which consumes every shot: a
            failed one gets `correction=None` and its IP warm start as `hint`.
            Otherwise failed shots pass on with their carry.
        device: "cpu".

    """

    engine: CpuEngine
    block: Strategy
    name: str
    label: str
    threads: int = 8
    last_cpu: bool = True
    terminal: bool = True
    device = "cpu"

    def run(self, batch: ShotBatch) -> StageOut:
        """
        Decode a batch shot by shot on the thread pool.

        Args:
            batch: the shots still unsolved.

        Returns:
            The accepted shots' results (on the terminal stage also the failed
            ones', with IP hints), the shots passed on with their carry, and
            the work of the shots that left the CPU stages.

        """
        from alg_decoder.protocol import StageOut, pack_hint

        n_shots = len(batch)
        if n_shots == 0:
            return StageOut([], batch)
        eng = self.engine
        det_values = np.ascontiguousarray(batch.det_values, dtype=np.uint8)
        llr = np.ascontiguousarray(batch.channel_llr, dtype=np.float32)
        carries: list[ShotCarry | None] = (
            list(batch.carry) if batch.carry is not None else [None] * n_shots
        )

        def one(
            i: int,
        ) -> tuple[int, npt.NDArray[np.uint8] | None, ShotCarry | None]:
            c = carries[i]
            if c is None:  # the shot's first CPU stage
                if not det_values[i].any():  # the zero error vector is always valid
                    return i, np.zeros(eng.num_mech, dtype=np.uint8), None
                from alg_decoder.cpu.engine import shot_key

                c = ShotCarry(
                    key=shot_key(det_values[i]), best_res=eng.num_detectors + 1
                )
            elif c.over:
                return i, None, c
            return i, eng.run_block(self.block, det_values[i], llr[i], c), c

        if self.threads <= 1 or n_shots <= 2:
            outs = [one(i) for i in range(n_shots)]
        else:
            with ThreadPoolExecutor(max_workers=self.threads) as pool:
                outs = list(pool.map(one, range(n_shots)))

        method = self.block.method
        tally, rungs = CostTotals(), 0
        results, rest, rest_carry = [], [], []
        for i, hit, c in outs:
            sid = int(batch.shot_ids[i])
            if hit is not None:
                tally.record(method, c.cost if c is not None else CostRecord())
                rungs = max(rungs, c.rungs if c is not None else 0)
                results.append(
                    {
                        "shot_id": sid,
                        "correction": hit,
                        "accept_tier": self.label,
                    }
                )
                continue
            # an unaccepted shot ran a block, so it has a carry
            c = cast(ShotCarry, c)
            if self.last_cpu:
                tally.record("fail", c.cost)
                rungs = max(rungs, c.rungs)
            if self.terminal:
                best = None if c.best_llr is None else c.best_llr.astype(np.float32)
                results.append(
                    {
                        "shot_id": sid,
                        "correction": None,
                        "accept_tier": "none",
                        "hint": None if best is None else pack_hint(best),
                    }
                )
            else:
                rest.append(i)
                rest_carry.append(c)
        out_batch = batch.select(rest)
        out_batch.carry = rest_carry
        return StageOut(
            results, out_batch, tally.payload(nnz=int(eng.nnz), rungs=rungs)
        )


__all__ = ["CpuStage", "ShotCarry"]
