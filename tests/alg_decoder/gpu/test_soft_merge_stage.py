"""
The soft-conditional merge as a stage knob (`soft_merge`, `gpu.stage.SoftMerge`)
and its host side (`loss.soft_merge.PriorXorMerge`, `FullMerge`).

At the gauge level each Pauli whose plain twin (an all-round mechanism) is live
is frozen and the twin takes the XOR of the two priors; nothing else moves. T1
under either level keeps the frozen Paulis out of every correction and decodes a
shot alike in any batch.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR
from alg_decoder.loss.soft_merge import FullMerge, PriorXorMerge

if TYPE_CHECKING:
    from alg_decoder.gpu.stage import GpuStage
    from alg_decoder.loss.graph import FactorGraph


@functools.lru_cache(maxsize=1)
def _graph() -> FactorGraph:
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _shots(
    g: FactorGraph, n_shots: int, seed: int, n_lost: int = 6
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any], np.random.Generator]:
    """
    `n_shots` shots' masked LLRs, each losing `n_lost` one-round wires (whose
    all-round mechanisms are plain twins) and as many chains; with the wire
    activity and the masking's all-round activity `[n_all, n_shots]`.
    """
    from alg_decoder.loss.masking import loss_masks

    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, g.num_measurements), dtype=bool)
    one = np.diff(g.round_ptr) == 1
    for b in range(n_shots):
        for meas in (g.wire_meas[one], g.wire_meas[~one]):
            meas_lost[b, rng.choice(meas, size=n_lost, replace=False)] = True
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    return llr, wa, meas_lost[:, g.all_meas].T, rng


def test_the_dem_tools_derive_the_twin_pairs_and_the_decoder_reads_them() -> None:
    from decode_contexts import r04_dem

    from alg_decoder.dem_tools.context import derive_twin_pairs

    dem, g = r04_dem(), _graph()
    pairs = g.twin_pairs
    assert np.array_equal(pairs, derive_twin_pairs(dem))
    assert pairs.shape[1] == 2 and len(pairs)
    assert np.array_equal(pairs, pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))])
    n_P = g.num_mech_pauli
    assert (pairs[:, 0] < n_P).all() and (pairs[:, 1] >= n_P).all()
    H, L = g.H_csr.tocsc(), g.L_csr.tocsc()
    for j, c in pairs[:: max(1, len(pairs) // 200)]:
        assert (H[:, j] != H[:, c]).nnz == 0 and (L[:, j] != L[:, c]).nnz == 0


def test_the_gauge_merge_freezes_exactly_the_paulis_with_a_live_plain_twin() -> None:
    g = _graph()
    merge = PriorXorMerge.of(g, g.twin_pairs)
    assert merge.pauli.size and np.isin(merge.mechs, g.all_mech).all()
    n_shots = 16
    llr, _wa, all_live, _rng = _shots(g, n_shots, seed=7)
    out, merges = merge.apply(llr)
    # the masking's own record of which all-round mechanisms it unfroze
    cols = np.asarray(g.all_mech, dtype=np.int64)
    pairs = g.twin_pairs[np.isin(g.twin_pairs[:, 1], cols)]
    want = np.zeros((n_shots, g.num_mech), dtype=bool)
    for b in range(n_shots):
        live = set(cols[all_live[:, b]].tolist())
        for j, c in pairs.tolist():
            if c in live:
                want[b, j] = True
    assert want.any()
    assert np.array_equal(out == np.float32(BIG_LLR), (llr >= FROZEN_THR) | want)
    # nothing else moved: an all-round twin at 1/2 keeps LLR 0 (1/2 XOR p1 = 1/2)
    assert np.array_equal(out[~want], llr[~want])
    assert merges.tolist() == want.sum(axis=1).tolist()
    assert not np.shares_memory(out, llr)


# The stage knob.


class _Stub:
    """
    A tier that accepts every shot with an empty correction and keeps the
    priors it was handed.
    """

    cost_lane_iters = cost_real_lane_iters = cost_shots = 0
    E = 1

    def __init__(self) -> None:
        self.seen: list[npt.NDArray[Any]] = []

    def run(
        self,
        det_values: npt.NDArray[Any],
        channel_llr: npt.ArrayLike | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        """
        Accept every shot; keep `channel_llr` in `seen`.
        """
        self.seen.append(np.asarray(channel_llr))
        n = len(det_values)
        return {"converged": np.ones(n, bool), "correction": np.zeros((n, 1), bool)}


def test_the_knob_is_a_level_or_off() -> None:
    from legacy_specs import stage_of

    def check(knobs: dict[str, Any], kind: str = "gpu_bp") -> Any:
        spec = {"kind": kind, "name": "t", "knobs": knobs}
        return stage_of(spec, blend_alpha=1.0)[0].knobs

    for kind in ("gpu_bp", "gpu_relay"):
        for level in ("gauge", "full", None):
            assert check({"soft_merge": level}, kind).soft_merge == level
        with pytest.raises(ValueError, match="one of"):
            check({"soft_merge": "common"}, kind)
    check({"soft_merge": "gauge", "pauli_jitter": 0.2})
    check({"soft_merge": "full", "pauli_jitter": 0.2})  # the two compose
    with pytest.raises(ValueError, match="cost_veto"):
        check({"soft_merge": "full", "cost_veto": 265.0})
    with pytest.raises(ValueError, match="cost_veto"):  # a veto of 0 is built too
        check({"soft_merge": "full", "cost_veto": 0.0})
    check({"soft_merge": "full", "pauli_jitter": 0.0})  # 0 is off
    check({"soft_merge": "gauge", "cost_veto": 265.0})


def test_the_merge_needs_blend_alpha_1() -> None:
    """
    It composes with correlation patches at either level.
    """
    from alg_decoder.gpu.stage import SoftMerge

    g = _graph()
    for level in ("gauge", "full"):
        with pytest.raises(ValueError, match="blend_alpha 1"):
            SoftMerge.merge_of(g, level, 0.5)
        assert SoftMerge.merge_of(g, level, 1.0) is not None
    assert isinstance(SoftMerge.merge_of(g, "gauge", 1.0), PriorXorMerge)
    assert isinstance(SoftMerge.merge_of(g, "full", 1.0), FullMerge)
    assert SoftMerge.merge_of(g, None, 0.5) is None


def test_a_merging_stage_hands_its_tier_the_merged_llrs_and_reports_merges() -> None:
    from alg_decoder.gpu.stage import GpuStage, SoftMerge
    from alg_decoder.protocol import ShotBatch

    g = _graph()
    llr, wa, _all_live, _rng = _shots(g, 8, seed=3)
    batch = ShotBatch(
        det_values=np.zeros((8, g.H_csr.shape[0]), np.uint8),
        channel_llr=llr,
        shot_ids=np.arange(8),
        wire_active=wa,
    )
    stub = _Stub()
    want, merges = PriorXorMerge.of(g, g.twin_pairs).apply(llr)
    merge = SoftMerge.merge_of(g, "gauge", 1.0)
    assert merge is not None
    out = GpuStage("t1", "T1", SoftMerge(stub, merge), 3).run(batch)
    assert np.array_equal(np.concatenate(stub.seen), want)
    assert out.work is not None
    assert out.work["gpu"]["t1"]["merges"] == int(merges.sum()) > 0
    assert np.array_equal(batch.channel_llr, llr)  # the batch's own: untouched
    plain = GpuStage("t1", "T1", _Stub(), 3).run(batch)
    assert plain.work is not None
    assert "merges" not in plain.work["gpu"]["t1"]


def test_a_full_merge_freezes_before_the_jitter_moves_the_live_paulis() -> None:
    """
    The soft merge freezes its Paulis, then the jitter scales only the live ones,
    so a frozen Pauli reaches the tier still frozen.
    """
    from alg_decoder.gpu.stage import PauliJitter, SoftMerge

    g = _graph()
    llr = _shots(g, 8, seed=3)[0]
    n_P = int(g.num_mech_pauli)
    merge = SoftMerge.merge_of(g, "full", 1.0)
    assert merge is not None
    stub = _Stub()
    det_values = np.zeros((8, g.H_csr.shape[0]), np.uint8)
    SoftMerge(PauliJitter(stub, n_P, 0.1, 20261001), merge).run(det_values, llr)
    merged = merge.apply(llr)[0]
    want = _Stub()
    PauliJitter(want, n_P, 0.1, 20261001).run(det_values, merged)
    assert np.array_equal(stub.seen[0], want.seen[0])
    frozen = merged[:, :n_P] >= FROZEN_THR
    assert frozen.any() and (stub.seen[0][:, :n_P][frozen] >= FROZEN_THR).all()
    assert not np.array_equal(stub.seen[0], merged)  # the live Paulis moved


def _t1(g: FactorGraph, level: str, jitter: float = 0.0) -> GpuStage:
    from legacy_specs import stage_of

    from alg_decoder.stages.gpu import _build

    knobs = {
        "iters": 30,
        "k": 16,
        "soft_merge": level,
        "prior_scale": 1.0,
        "chunk_size": 512,
    }
    if jitter:
        knobs["pauli_jitter"] = jitter
    spec = {"kind": "gpu_bp", "name": "T1", "knobs": knobs}
    config, execution = stage_of(spec, blend_alpha=1.0)
    stage: GpuStage = _build(g, config, execution, 1.0, None)
    return stage


@pytest.mark.gpu
def test_a_built_bp_stage_merges_outside_its_jitter(cupy: Any) -> None:
    """
    `_build` wraps the jitter inside the merge, so the order above is the
    one a stage runs.
    """
    from alg_decoder.gpu.stage import PauliJitter, SoftMerge

    stage = _t1(_graph(), "full", jitter=0.1)
    assert isinstance(stage.decoder, SoftMerge)
    assert isinstance(stage.decoder.inner, PauliJitter)


# T1 under the merge (cupy).


@pytest.mark.gpu
@pytest.mark.parametrize("level", ["gauge", "full"])
def test_bp_never_corrects_a_merged_pauli(cupy: Any, level: str) -> None:
    """
    Detector values made FROM merged Paulis (plus a few live ones), so check
    evidence pushes on the mechanisms the merge froze.
    """
    g = _graph()
    n_shots = 16
    llr, wa, _all_live, rng = _shots(g, n_shots, seed=11)
    merge = PriorXorMerge.of(g, g.twin_pairs) if level == "gauge" else FullMerge.of(g)
    merged = merge.apply(llr)[0] >= FROZEN_THR
    merged[:, g.num_mech_pauli :] = False
    err = np.zeros((n_shots, g.num_mech), dtype=np.uint8)
    for b in range(n_shots):
        err[b, rng.choice(np.flatnonzero(merged[b]), size=2, replace=False)] = 1
        err[b, rng.choice(g.num_mech_pauli, size=2, replace=False)] = 1
    det_values = (g.H_csr @ err.T % 2).T.astype(np.uint8)
    out = _t1(g, level).decoder.run(det_values, llr, wire_active=wa)
    assert not np.asarray(out["correction"], dtype=bool)[merged].any()
    assert np.asarray(out["converged"]).any()  # the twins carry the losses


@pytest.mark.gpu
@pytest.mark.parametrize("level", ["gauge", "full"])
def test_bp_under_the_merge_decodes_a_shot_alike_in_any_batch(
    cupy: Any, level: str
) -> None:
    g = _graph()
    n_shots = 24
    llr, wa, _all_live, rng = _shots(g, n_shots, seed=5)
    err = (rng.random((n_shots, g.num_mech_pauli)) < 2e-3).astype(np.uint8)
    det_values = (g.H_csr[:, : g.num_mech_pauli] @ err.T % 2).T.astype(np.uint8)
    t1 = _t1(g, level).decoder
    full = t1.run(det_values, llr, wire_active=wa)
    order = rng.permutation(n_shots)[: n_shots // 2]
    part = t1.run(det_values[order], llr[order], wire_active=wa[:, order])
    for k in ("converged", "correction"):
        assert np.array_equal(np.asarray(full[k])[order], np.asarray(part[k])), k


def _plain_merges(merge: FullMerge, priors: npt.NDArray[Any]) -> int:
    """Count the (shot, Pauli) merges whose first live twin is plain."""
    from alg_decoder.loss.soft_merge import GAUGE

    plan = merge.plan
    first = plan.first_live(priors[:, plan.n_P :] < FROZEN_THR)
    b, c = np.nonzero(first < plan.twin.shape[1])
    return int((plan.kind[c, first[b, c].astype(np.int64)] == GAUGE).sum())


@pytest.mark.gpu
def test_the_full_merge_on_the_card_is_the_host_s(
    cupy: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Priors on the card are merged there, bit for bit as `FullMerge.apply`.

    `SoftMerge._apply_on_device` never runs the host's twin search, and the
    stage decodes the device priors as it decodes the host array.
    """
    from alg_decoder.gpu.stage import SoftMerge, device_priors
    from alg_decoder.loss.soft_merge import SoftPlan

    g = _graph()
    tier = _t1(g, "full").decoder
    assert isinstance(tier, SoftMerge) and device_priors(tier)
    llr, wa, _, rng = _shots(g, 9, seed=5)
    n_P = int(g.num_mech_pauli)
    quiet = np.tile(g.channel_llr_base, (3, 1)).astype(np.float32)
    every = quiet.copy()
    every[:, n_P:] = rng.uniform(-2.0, 9.0, every[:, n_P:].shape).astype(np.float32)
    every[1, n_P:] = np.float32(0.0)  # a fair coin: the XOR of 0 is 0
    assert _plain_merges(tier.merge, llr) > 0
    assert _plain_merges(tier.merge, every) > 0

    def no_host_search(*_args: Any, **_kw: Any) -> Any:
        raise AssertionError("the card's merge searched the twins on the host")

    monkeypatch.setattr(SoftPlan, "first_entries", no_host_search)
    for priors in (llr, quiet, every, llr[:0]):
        want, merges = tier.merge.apply(priors)
        got, got_merges = tier._apply_on_device(cupy.asarray(priors))
        assert isinstance(got, cupy.ndarray) and got.flags.c_contiguous
        assert cupy.asnumpy(got).tobytes() == want.tobytes()
        assert got_merges.dtype == np.int64
        assert got_merges.tolist() == merges.tolist()
    assert tier.merge.apply(llr)[1].sum() > 0
    assert tier.merge.apply(quiet)[1].sum() == 0
    assert tier.merge.apply(every)[1].tolist() == [tier.merge.plan.pauli.size] * 3
    # a few Pauli errors a shot, so that some shots converge
    n_P = int(g.num_mech_pauli)
    err = np.zeros((9, g.H_csr.shape[1]), dtype=np.int64)
    for b in range(9):
        err[b, rng.choice(n_P, size=3, replace=False)] = 1
    det = (np.asarray(g.H_csr @ err.T).T % 2).astype(np.uint8)
    host = tier.run(det, llr, wire_active=wa)
    card = tier.run(det, cupy.asarray(llr), wire_active=wa)
    assert set(host) == set(card)
    for key, value in host.items():
        assert np.array_equal(np.asarray(value), np.asarray(card[key])), key
    assert np.asarray(host["converged"]).any()
