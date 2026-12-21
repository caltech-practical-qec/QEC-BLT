"""
Analytic op-count model of the CPU stages' decode, and the work records it prices.

The count extrapolates to hardware where wall time does not; it ignores memory
traffic, so it complements wall time rather than replacing it. The CPU stages
record their work in `CostRecord` / `CostTotals`; `CostTotals.summary` reports
per shot and per escalated shot, since the tail sets a latency bound. The
per-iteration constants are coarse counts of the arithmetic in
`cpu/kernels/checkserial_bp.c`, not fitted numbers.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

#: Per (nonzero, iteration) of one check-serial min-sum leg: three visits per
#: nonzero (v2c, forward min/sign, backward c2v), each a few ops. An order of
#: magnitude, not a measurement.
FLOPS_PER_NNZ_ITER = 8.0

#: Per (rung, sweep) of the ladder sweep: two logaddexp combines over the rung's
#: live slots plus the forward/backward bookkeeping.
FLOPS_PER_RUNG_SWEEP = 40.0


@dataclass
class CostRecord:
    """
    Work performed, accumulated per shot.

    Counts are iterations run (the kernels' `out_iters`), not iterations
    requested.

    Attributes:
        legs: BP legs executed (one C kernel call each).
        iters: summed iterations run across those legs.
        sweeps: ladder sweeps executed (0 on a leg that runs no ladder).
        nnz_iters: iterations x the nnz of the graph each leg ran on (a
            shot's trimmed graph varies in nnz, `cpu.views.trim_view`).
        rung_sweeps: ladder sweeps x the rungs live on the leg that swept
            them.

    """

    legs: int = 0
    iters: int = 0
    sweeps: int = 0
    nnz_iters: int = 0
    rung_sweeps: int = 0

    def add(self, other: CostRecord) -> None:
        """
        Add another record's work to this one, field by field.

        Args:
            other: the record to add.

        """
        self.legs += other.legs
        self.iters += other.iters
        self.sweeps += other.sweeps
        self.nnz_iters += other.nnz_iters
        self.rung_sweeps += other.rung_sweeps

    def flops(self) -> float:
        """
        Estimate the FLOPs of this record from `nnz_iters` and `rung_sweeps`.

        Returns:
            The estimated FLOPs.

        """
        return (
            self.nnz_iters * FLOPS_PER_NNZ_ITER
            + self.rung_sweeps * FLOPS_PER_RUNG_SWEEP
        )


@dataclass
class CostTotals:
    """
    Work over a batch, split by the method of the stage that accepted each shot.

    Attributes:
        by_method: the accepting stage's method ("fail": none) -> the
            summed work of its shots.
        shots_by_method: the same key -> its number of shots.

    """

    by_method: dict[str, CostRecord] = field(default_factory=dict)
    shots_by_method: dict[str, int] = field(default_factory=dict)

    def record(self, method: str, cost: CostRecord) -> None:
        """
        Record one shot's work.

        Args:
            method: the accepting stage's method, or "fail".
            cost: the shot's work.

        """
        self.by_method.setdefault(method, CostRecord()).add(cost)
        self.shots_by_method[method] = self.shots_by_method.get(method, 0) + 1

    @property
    def shots(self) -> int:
        """Number of shots the tally holds."""
        return sum(self.shots_by_method.values())

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> CostTotals:
        """
        Read the tally a payload holds.

        Args:
            payload: a `payload`, or an `accumulate_cost` total of payloads;
                None: an empty tally.

        Returns:
            The tally.

        """
        out = cls()
        for m, c in ((payload or {}).get("by_method") or {}).items():
            out.by_method[m] = CostRecord(**c)
        for m, n in ((payload or {}).get("shots_by_method") or {}).items():
            out.shots_by_method[m] = int(n)
        return out

    def add(self, other: CostTotals) -> None:
        """
        Merge another tally into this one.

        Args:
            other: the tally to merge.

        """
        for m, c in other.by_method.items():
            self.by_method.setdefault(m, CostRecord()).add(c)
        for m, n in other.shots_by_method.items():
            self.shots_by_method[m] = self.shots_by_method.get(m, 0) + n

    def payload(self, *, nnz: int, rungs: int) -> dict[str, Any] | None:
        """
        Write the tally as a plain dict (`accumulate_cost` merges it back).

        Args:
            nnz: the nnz of the graph the tally ran on.
            rungs: the graph's `n_ladders * n_rungs`.

        Returns:
            The payload; None when the tally recorded nothing.

        """
        if not self.shots:
            return None
        return {
            "by_method": {m: asdict(c) for m, c in self.by_method.items()},
            "shots_by_method": dict(self.shots_by_method),
            "nnz": int(nnz),
            "rungs": int(rungs),
        }

    def summary(
        self,
        *,
        nnz: int,
        n_rungs_total: int = 0,
        cheap_methods: Collection[str] = ("bp_p0",),
    ) -> dict[str, Any]:
        """
        Summarize the per-cascaded-shot and per-escalated-shot cost.

        `cascaded_shots` averages over the shots the tally holds, the shots
        that reached the CPU stages; GPU stages report their work apart.
        Escalation here means past `cheap_methods` within the CPU stages.

        Args:
            nnz: the nnz of the graph the tally ran on, reported in
                `flops_model`.
            n_rungs_total: the graph's `n_ladders * n_rungs`, reported in
                `flops_model`.
            cheap_methods: the front stages' methods; everything else counts
                as escalated. The default is the method a `cpu_sweep` stage
                tallies under.

        Returns:
            `cascaded_shots` and `escalated_shots` (per-shot legs, iterations,
            sweeps and FLOPs), `escalation_rate`, `by_method` and the
            `flops_model` constants.

        """
        total, esc = CostRecord(), CostRecord()
        n_esc = 0
        for m, c in self.by_method.items():
            total.add(c)
            if m not in cheap_methods:
                esc.add(c)
                n_esc += self.shots_by_method[m]
        n = self.shots

        def _per(rec: CostRecord, k: int) -> dict[str, float]:
            if k == 0:
                return {"shots": 0}
            return {
                "shots": k,
                "legs_per_shot": rec.legs / k,
                "iters_per_shot": rec.iters / k,
                "sweeps_per_shot": rec.sweeps / k,
                "flops_per_shot": rec.flops() / k,
            }

        return {
            "cascaded_shots": _per(total, n),
            "escalated_shots": _per(esc, n_esc),
            "escalation_rate": (n_esc / n) if n else 0.0,
            "by_method": {
                m: {"shots": self.shots_by_method[m], **asdict(c)}
                for m, c in sorted(self.by_method.items())
            },
            "flops_model": {
                "per_nnz_iter": FLOPS_PER_NNZ_ITER,
                "per_rung_sweep": FLOPS_PER_RUNG_SWEEP,
                "nnz": nnz,
                "n_rungs_total": n_rungs_total,
            },
        }


# The wire form, accumulated.


def blank_work() -> dict[str, Any]:
    """Return an empty run total for `accumulate_cost`."""
    return {"by_method": {}, "shots_by_method": {}, "nnz": 0, "rungs": 0}


def _accumulate_one(acc: dict[str, Any], payload: Mapping[str, Any]) -> None:
    from dataclasses import fields

    keys = [f.name for f in fields(CostRecord)]
    for m, c in (payload.get("by_method") or {}).items():
        a = acc["by_method"].setdefault(m, dict.fromkeys(keys, 0))
        for k in keys:
            a[k] += int(c.get(k, 0))
    for m, n in (payload.get("shots_by_method") or {}).items():
        acc["shots_by_method"][m] = acc["shots_by_method"].get(m, 0) + int(n)
    acc["nnz"] = max(acc["nnz"], int(payload.get("nnz") or 0))
    acc["rungs"] = max(acc["rungs"], int(payload.get("rungs") or 0))


def accumulate_cost(acc: dict[str, Any], payload: Mapping[str, Any] | None) -> None:
    """
    Merge one call's work (a `BatchRecord.work`) into a run total, in place.

    Counts sum; `nnz` and `rungs` take the maximum, since they describe the
    graph. A windowed payload `{"parts": [...]}` accumulates per window kind;
    `"gpu"` (lane-iterations per GPU stage) sums. An accumulated total is itself
    a valid payload.

    Args:
        acc: the run total, a `blank_work` to start; updated in place.
        payload: one call's work; None or empty: nothing to add.

    """
    if not payload:
        return
    for name, g in (payload.get("gpu") or {}).items():
        a = acc.setdefault("gpu", {}).setdefault(
            name, {"lane_iters": 0, "real_lane_iters": 0, "shots": 0, "nnz": 0}
        )
        for k in ("lane_iters", "real_lane_iters", "shots"):
            a[k] += int(g.get(k, 0))
        a["nnz"] = max(a["nnz"], int(g.get("nnz", 0)))
        if "merges" in g:  # a soft-merging stage's (`gpu.stage.SoftMerge`)
            a["merges"] = a.get("merges", 0) + int(g["merges"])
    if "parts" in payload:
        # a decode lists its parts; an accumulated total keys them by kind
        src = payload["parts"]
        parts = acc.setdefault("parts", {})
        for i, p in src.items() if isinstance(src, dict) else enumerate(src):
            if p:
                _accumulate_one(parts.setdefault(int(i), blank_work()), p)
        return
    _accumulate_one(acc, payload)


__all__ = [
    "FLOPS_PER_NNZ_ITER",
    "FLOPS_PER_RUNG_SWEEP",
    "CostRecord",
    "CostTotals",
    "blank_work",
    "accumulate_cost",
]
