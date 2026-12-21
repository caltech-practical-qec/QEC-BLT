"""
The `ip` stage kind: the in-process Gurobi IP (`alg_decoder.ip.ip_rescue`),
always the last stage.

Behind CPU stages it is warm-started from each shot's hard-decided best
posterior, and a shot it leaves unsolved keeps that posterior as its hint. A
time-limited incumbent counts as an accept; each accept records whether it was
proven minimum-weight (`ip_optimal`). Accepts are labeled "ip".

The stage solves a batch concurrently, so how far a time-limited solve gets
depends on the load of the other solves. A proven optimum (up to ties) and a
solve stopped by `work_limit`, which Gurobi counts in work, not seconds, do not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.stages.kind import Place, StageKind, StageSpec

if TYPE_CHECKING:
    import scipy.sparse as sp

    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.protocol import ShotBatch, StageOut


class IpStage:
    """
    The in-process Gurobi IP as the last stage of a cascade.

    Args:
        H: the DEM check matrix, CSR.
        name: the stage's name.
        label: the label its accepts are recorded as.
        time_limit: seconds per solve.
        threads: threads per solve.
        work_limit: Gurobi's deterministic work budget per solve; None: none.
        sessions: license sessions one call opens (`ip_rescue`).

    """

    device = "cpu"

    def __init__(
        self,
        H: sp.csr_matrix,
        name: str,
        label: str,
        time_limit: float,
        threads: int,
        work_limit: float | None = None,
        sessions: int = 2,
    ) -> None:
        self.H, self.name, self.label = H, name, label
        self.time_limit, self.threads = float(time_limit), int(threads)
        self.work_limit = None if work_limit is None else float(work_limit)
        self.sessions = int(sessions)

    @classmethod
    def from_knobs(
        cls, H: sp.csr_matrix, name: str, label: str, knobs: IpKnobs
    ) -> IpStage:
        """
        Build the stage from checked `IpKnobs`, in a cascade or not.

        Raises:
            ValueError: If `time_limit` or a set `work_limit` is not above 0,
                or `threads` or `sessions` is below 1.

        """
        _check(knobs, IpExecution(), 0.0)
        return cls(
            H,
            name,
            label,
            knobs.time_limit,
            knobs.threads,
            knobs.work_limit,
            knobs.sessions,
        )

    def run(
        self,
        batch: ShotBatch,
        hints: Sequence[npt.NDArray[np.uint8] | None] | None = None,
    ) -> StageOut:
        """
        Solve every shot of a batch.

        Args:
            batch: the shots to solve.
            hints: per-shot warm starts (0/1 corrections, or None); None: the
                hard decisions of the CPU stages' carried posteriors.

        Returns:
            One result per shot, and an empty batch passed on.

        """
        from alg_decoder.ip import ip_rescue
        from alg_decoder.loss.masking import ip_priors
        from alg_decoder.protocol import StageOut, pack_hint

        if len(batch) == 0:
            return StageOut([], batch)
        if hints is None and batch.carry is not None:
            hints = [
                None
                if c.best_llr is None
                else (np.asarray(c.best_llr) < 0).astype(np.uint8)
                for c in batch.carry
            ]
        # frozen mechanisms at exactly 0, which the solver may not use
        priors = ip_priors(np.asarray(batch.channel_llr, dtype=np.float64))
        corr, ok, optimal = ip_rescue(
            self.H,
            np.asarray(batch.det_values, dtype=np.uint8),
            priors,
            hints=hints,
            time_limit=self.time_limit,
            threads=self.threads,
            work_limit=self.work_limit,
            sessions=self.sessions,
            progress_every=10**9,
            return_optimal=True,
        )
        results = []
        for i, sid in enumerate(batch.shot_ids):
            r: dict[str, Any] = {
                "shot_id": int(sid),
                "correction": corr[i] if ok[i] else None,
                "accept_tier": self.label if ok[i] else "none",
            }
            if ok[i]:
                r["ip_optimal"] = bool(optimal[i])
            elif batch.carry is not None and batch.carry[i].best_llr is not None:
                r["hint"] = pack_hint(batch.carry[i].best_llr)
            results.append(r)
        return StageOut(results, batch.select([]))


@dataclass(frozen=True)
class IpKnobs:
    """
    An `ip` stage's knobs.

    Attributes:
        time_limit: seconds per solve.
        threads: threads per solve.
        work_limit: None, or Gurobi's deterministic work budget per solve
            (`WorkLimit`).
        sessions: license sessions one call opens. A knob, not an execution
            setting: it is the floor of the number of solves that run at once
            (`ip_rescue`), and that load changes a time-limited solve.

    """

    time_limit: float
    threads: int
    work_limit: float | None
    sessions: int


@dataclass(frozen=True)
class IpExecution:
    """
    An `ip` stage has no execution settings: its threads and time limit can
    change a time-limited solve, so they are knobs.
    """


def _check(knobs: IpKnobs, execution: IpExecution, blend_alpha: float) -> None:
    if not knobs.time_limit > 0 or knobs.threads < 1:
        raise ValueError(
            f"an ip stage needs time_limit > 0 and threads >= 1, got {knobs}"
        )
    if knobs.work_limit is not None and not knobs.work_limit > 0:
        raise ValueError(f"work_limit {knobs.work_limit} must be > 0 (None: none)")
    if knobs.sessions < 1:
        raise ValueError(f"an ip stage needs sessions >= 1, got {knobs.sessions}")


def _build(
    ctx: FactorGraph | DemContext,
    stage: StageSpec,
    execution: IpExecution,
    blend_alpha: float,
    place: Place,
) -> IpStage:
    return IpStage.from_knobs(ctx.H_csr, stage.name, stage.label, stage.knobs)


KINDS = (
    StageKind(
        name="ip",
        device="cpu",
        build=_build,
        knob_type=IpKnobs,
        execution_type=IpExecution,
        check=_check,
        label="ip",
    ),
)


__all__ = ["KINDS", "IpExecution", "IpKnobs", "IpStage"]
