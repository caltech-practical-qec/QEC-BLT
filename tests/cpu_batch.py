"""
Decode a batch through a `cpu.engine.CpuEngine`'s strategies as a cascade.

`decode_batch` wraps each block of the engine's stack in a `CpuStage` and runs
them with `decoder.run_cascade`, as a config of CPU stages would, so CPU tests
need not build a config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from alg_decoder.flops import CostTotals

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.cpu.stage import ShotCarry
    from alg_decoder.cpu.strategies import Strategy


@dataclass
class CpuResult:
    """
    One `decode_batch` call: every shot's outcome and the call's own work.

    Attributes:
        preds: uint8 `[n_shots, n_mech]`; all-zero for a shot nothing
            accepted.
        converged: bool `[n_shots]`, True where a block accepted the shot.
        methods: str `[n_shots]`: the accepting block's label (`bp_p0` to
            `bp_p4`), or "fail".
        best_llr: row -> float32 best posterior of the legs that did not
            accept (`cpu.stage.ShotCarry.best_llr`), for each failed row that
            has one: the IP's warm start.
        cost: This call's work, split by accepting block.
        rungs: Most live rungs any leg of this call swept.

    """

    preds: npt.NDArray[np.uint8]
    converged: npt.NDArray[np.bool_]
    methods: npt.NDArray[np.object_]
    best_llr: dict[int, npt.NDArray[np.float32]]
    cost: CostTotals
    rungs: int


def decode_batch(
    engine: CpuEngine,
    det_values: npt.ArrayLike,
    *,
    n_threads: int = 16,
    per_shot_priors: npt.ArrayLike | None = None,
) -> CpuResult:
    """
    Decode a batch through `engine`'s blocks; a shot leaves at the first accept.

    Args:
        engine: Engine whose stack of strategies decodes, one CPU stage per
            block.
        det_values: uint8 `[n_shots, n_det]`, or `[n_det]` for one shot.
        n_threads: Threads of every stage.
        per_shot_priors: float `[n_shots, n_mech]`: shot `i` decodes with
            `per_shot_priors[i]`; None: every shot with the engine's
            `test_channel_llr` (set by `legacy_specs.engine` or the test).

    Returns:
        Every shot's outcome and the call's work.

    Raises:
        ValueError: When `per_shot_priors` is not `[n_shots, n_mech]`.

    """
    from alg_decoder.cpu.bp import priors_to_llr
    from alg_decoder.cpu.engine import shot_key
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.decoder import run_cascade
    from alg_decoder.flops import accumulate_cost, blank_work
    from alg_decoder.protocol import ShotBatch

    det_values = np.ascontiguousarray(det_values, dtype=np.uint8)
    if det_values.ndim == 1:
        det_values = det_values.reshape(1, -1)
    n_shots = det_values.shape[0]
    if per_shot_priors is not None:
        per_shot_priors = np.asarray(per_shot_priors, dtype=np.float64)
        if per_shot_priors.shape != (n_shots, engine.num_mech):
            raise ValueError(
                f"per_shot_priors shape {per_shot_priors.shape} != "
                f"({n_shots}, {engine.num_mech})"
            )
        llr = priors_to_llr(per_shot_priors)
    else:
        llr = np.tile(cast("Any", engine).test_channel_llr, (n_shots, 1))
    stack = engine._stack
    n = len(stack)
    stages = [
        CpuStage(
            engine,
            block,
            name=f"b{k}",
            label=block.method,
            threads=n_threads,
            last_cpu=k == n - 1,
            terminal=k == n - 1,
        )
        for k, block in enumerate(stack)
    ]
    batch = ShotBatch(
        det_values=det_values, channel_llr=llr, shot_ids=np.arange(n_shots)
    )
    # the stage hands the IP only a hard decision, so record the failed shots'
    # best posteriors from the carries
    posterior: dict[int, npt.NDArray[np.float32]] = {}
    run_block = engine.run_block

    def recording(
        block: Strategy,
        det: npt.NDArray[np.uint8],
        channel_llr: npt.NDArray[np.float32],
        carry: ShotCarry,
    ) -> npt.NDArray[np.uint8] | None:
        hit = run_block(block, det, channel_llr, carry)
        if carry.best_llr is not None:
            posterior[carry.key] = carry.best_llr.astype(np.float32)
        return hit

    engine.run_block = recording  # type: ignore[method-assign,assignment]
    try:
        results, _rest, _seen, stats = run_cascade(stages, batch)
    finally:
        del engine.run_block
    preds = np.zeros((n_shots, engine.num_mech), dtype=np.uint8)
    conv = np.zeros(n_shots, dtype=bool)
    methods = np.full(n_shots, "fail", dtype=object)
    best_llr: dict[int, npt.NDArray[np.float32]] = {}
    for sid, r in results.items():
        if r["correction"] is not None:
            preds[sid] = r["correction"]
            conv[sid] = True
            methods[sid] = r["accept_tier"]
        elif r.get("hint") is not None:
            best_llr[sid] = posterior[shot_key(det_values[sid])]
    work = blank_work()
    for s in stats:
        accumulate_cost(work, s.work)
    return CpuResult(
        preds=preds,
        converged=conv,
        methods=methods,
        best_llr=best_llr,
        cost=CostTotals.from_payload(work),
        rungs=int(work["rungs"]),
    )
