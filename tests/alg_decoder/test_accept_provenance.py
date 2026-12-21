"""
Per-shot accept provenance and GPU-tier work counters.

`accept_tier` / `accept_weight` name the tier that accepted each shot;
`cost_lane_iters` on T1/T2, reported per call by `gpu.stage.GpuStage`, counts
the GPU tiers' work.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.gpu.stage import GpuStage
from alg_decoder.protocol import ShotBatch


class _Tier:
    """A test double for a GPU tier: accepts the shots in `accept`."""

    def __init__(
        self, accept: Iterable[int], n: int = 4, quorum_tier: bool = True
    ) -> None:
        self.accept, self.n, self.quorum_tier = set(accept), n, quorum_tier

    def run(
        self,
        det_values: npt.NDArray[np.uint8],
        channel_llr: npt.NDArray[np.float32] | None = None,
        **_kw: Any,
    ) -> dict[str, npt.NDArray[Any]]:
        n_shots = det_values.shape[0]
        ids = det_values[:, 0].astype(int)  # column 0 carries the shot id
        out = {
            "converged": np.array([int(i) in self.accept for i in ids]),
            "correction": np.tile(ids[:, None] % 2, (1, self.n)).astype(np.uint8),
        }
        if self.quorum_tier:  # T2 returns a weight; T1 does not
            out["best_weight"] = ids.astype(np.float32) + 0.5
        return out


class _Named:
    """A tier double that names its corrections' set entries, in any order."""

    def __init__(self, n: int, seed: int) -> None:
        self.n, self.rng = n, np.random.default_rng(seed)

    def run(
        self,
        det_values: npt.NDArray[np.uint8],
        channel_llr: npt.NDArray[np.float32] | None = None,
        **_kw: Any,
    ) -> dict[str, Any]:
        ids = det_values[:, 0].astype(int)
        corr = ((ids[:, None] + np.arange(self.n)[None, :]) % 3 == 0).astype(np.uint8)
        rows, cols = np.nonzero(corr)
        mix = self.rng.permutation(rows.size)
        return {
            "converged": ids % 2 == 0,
            "correction": corr,
            "set_entries": (rows[mix], cols[mix], corr[rows, cols][mix]),
        }


def test_a_gpu_stage_hands_each_accepted_shot_its_set_entries() -> None:
    """
    A tier that names its correction's set entries (chunk rows, any order):
    each accepted shot's result carries its own row's, columns ascending, in
    every chunk of the batch; a tier that names none adds nothing.
    """
    acc = GpuStage("s", "S", _Named(9, seed=2), 3).run(_batch(7)).results
    assert [r["shot_id"] for r in acc] == [0, 2, 4, 6]
    for r in acc:
        cols, bits = r["set"]
        assert cols.tolist() == np.flatnonzero(r["correction"]).tolist()
        assert bits.tolist() == r["correction"][cols].tolist() and len(cols)
    plain = GpuStage("t2", "T2", _Tier({1, 3}), 8).run(_batch(4)).results
    assert all("set" not in r for r in plain)


def test_a_gpu_stage_carries_provenance() -> None:
    acc = GpuStage("t2", "T2", _Tier({1, 3}), 8).run(_batch(4)).results
    assert [(r["shot_id"], r["accept_tier"]) for r in acc] == [(1, "T2"), (3, "T2")]
    assert [r["accept_weight"] for r in acc] == [1.5, 3.5]
    acc = GpuStage("t1", "T1", _Tier({0}, quorum_tier=False), 8).run(_batch(4)).results
    assert acc[0]["accept_tier"] == "T1" and np.isnan(acc[0]["accept_weight"])


def _batch(n: int) -> ShotBatch:
    det_values = np.arange(n, dtype=np.uint8)[:, None].repeat(3, axis=1)
    return ShotBatch(
        det_values=det_values,
        channel_llr=np.zeros((n, 4), np.float32),
        shot_ids=np.arange(n),
    )


def test_batch_record_refuses_a_field_of_the_wrong_length() -> None:
    """A field that is not one entry per shot raises instead of being padded."""
    from alg_decoder.protocol import BatchRecord

    obs = np.zeros((2, 1), bool)
    rec = BatchRecord.of(obs, ["a", "b"], [False, True], accept_weight=[np.nan, 1.5])
    assert rec.accept_tier.tolist() == ["none", "none"] and rec.accept_weight[1] == 1.5
    with pytest.raises(ValueError, match="one entry per shot"):
        BatchRecord.of(obs, ["a", "b", "c"], [False, True])
    with pytest.raises(ValueError, match="one entry per shot"):
        BatchRecord.of(obs, ["a", "b"], [False, True], accept_tier=["T1"])
    # hints survive for failed rows only
    rec = BatchRecord.of(
        obs, ["a", "b"], [False, True], hints={0: (None, b""), 1: (None, b"")}
    )
    assert list(rec.hints) == [1]


def test_gpu_work_counters_and_the_blocks_per_call_work(cupy: ModuleType) -> None:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks

    ctx = factor_graph(r04_dem())
    n_shots, rng = 6, np.random.default_rng(0)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    lad_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    for b in range(n_shots):
        meas_lost[b, rng.choice(lad_meas, size=2, replace=False)] = True
    cllr, wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    det_values = rng.integers(0, 2, size=(n_shots, ctx.H_csr.shape[0])).astype(np.uint8)

    from legacy_specs import stage_of

    from alg_decoder.stages.gpu import build_tier

    def tier(kind: str, knobs: dict[str, Any]) -> Any:
        stage, ex = stage_of(
            {"kind": kind, "name": "t", "knobs": knobs}, blend_alpha=1.0
        )
        return build_tier(ctx, stage.knobs, ex, blend_alpha=1.0)

    t1 = tier("gpu_bp", {"k": 16})
    t2 = tier(
        "gpu_relay",
        {"k": 8, "num_sets": 2, "leg_max_iter": 3, "gamma0_iters": 3, "batch_size": 8},
    )
    out1 = t1.run(det_values, cllr, wire_active=wa)
    # T1 has no early exit: n_iters over every lane, no fewer.
    assert t1.cost_lane_iters == t1.cost_real_lane_iters == n_shots * t1.n_iters
    rej = np.flatnonzero(~np.asarray(out1["converged"]))
    assert rej.size, "random detector values should leave shots for T2"
    t2.run(det_values[rej], cllr[rej], wire_active=wa[:, rej])
    assert t2.cost_shots == rej.size
    assert 0 < t2.cost_real_lane_iters <= t2.cost_lane_iters

    # The block reports THIS call's share of the tiers' lifetime counters.
    batch = ShotBatch(
        det_values=det_values,
        channel_llr=cllr,
        shot_ids=np.arange(n_shots),
        wire_active=wa,
    )
    out = GpuStage("t1", "T1", t1, 8).run(batch)
    g = out.work["gpu"]["t1"]
    assert g["shots"] == n_shots and g["lane_iters"] == n_shots * t1.n_iters
    assert g["nnz"] == t1.E > 0


def test_cpu_stages_name_the_strategy_that_accepted() -> None:
    """The CPU stages name the strategy (bp_p0..bp_p4) that accepted each shot."""
    from decode_contexts import r04_dem
    from legacy_specs import config_of, cpu

    from alg_decoder.decoder import escalate
    from alg_decoder.flops import CostTotals, accumulate_cost, blank_work
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks
    from alg_decoder.stages.build import build_stages

    ctx = factor_graph(r04_dem())
    rng = np.random.default_rng(4)
    n_shots = 6
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    cllr, _wa = loss_masks(ctx, meas_lost, blend_alpha=1.0)
    err = np.zeros((n_shots, ctx.num_mech), dtype=np.uint8)
    # light Pauli errors: some shots resolve early, some late
    for b in range(n_shots):
        err[b, rng.choice(ctx.num_mech_pauli, size=1 + 2 * b, replace=False)] = 1
    det_values = (ctx.H_csr @ err.T % 2).T.astype(np.uint8)
    cfg = config_of(cpu({"loss_mode": "ladder"}, threads=1), blend_alpha=1.0)
    stages = build_stages(ctx, cfg)
    batch = ShotBatch(
        det_values=det_values, channel_llr=cllr, shot_ids=np.arange(n_shots)
    )
    out = escalate(stages, batch, ctx.num_mech)
    tiers = out.accept_tier.tolist()
    assert set(tiers) <= {"bp_p0", "bp_p1", "bp_p2", "bp_p3", "bp_p4", "none"}
    assert any(t.startswith("bp_p") for t in tiers), tiers
    work = blank_work()
    for s in out.stats:
        accumulate_cost(work, s.work)
    assert (
        CostTotals.from_payload(work).shots == n_shots
    )  # each shot once, where it left
