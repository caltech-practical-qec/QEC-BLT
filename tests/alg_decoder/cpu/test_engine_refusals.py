"""What the CPU engine and its stages refuse rather than decode wrongly."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from legacy_specs import config_of, engine, stack_of

if TYPE_CHECKING:
    from alg_decoder.config import StageConfig
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.loss.graph import FactorGraph


def _graph(n_det: int = 6, n_mech: int = 10) -> tuple[Any, npt.NDArray[np.float64]]:
    """A random DEM check matrix (CSR) of density 0.4, and its flat priors."""
    rng = np.random.default_rng(1)
    H = (rng.random((n_det, n_mech)) < 0.4).astype(np.uint8)
    return sp.csr_matrix(H), np.full(n_mech, 0.01)


@pytest.mark.parametrize(
    "kind, n, match",
    [
        ("cpu_sweep", 99, "P0Sweep consensus=99"),
        ("cpu_prior_relay", 99, "P1PriorRelay consensus=99"),
        ("cpu_single_sweep", 999, "P3SingleSweep consensus=999"),
    ],
)
def test_a_consensus_of_more_legs_than_a_block_runs_is_refused(
    kind: str, n: int, match: str
) -> None:
    """Such a block could never agree; the runner and the config refuse it."""
    phase = {"cpu_sweep": 0, "cpu_prior_relay": 1, "cpu_single_sweep": 3}[kind]
    with pytest.raises(ValueError, match=match):
        stack_of({f"phase{phase}_consensus": n})
    with pytest.raises(ValueError, match=match):
        config_of([{"kind": kind, "name": "p", "knobs": {"consensus": n}}])


def test_a_vote_without_l_is_refused() -> None:
    """Consensus groups candidates by logical coset, which needs L."""
    H, p = _graph()
    with pytest.raises(ValueError, match="quorum or consensus"):
        engine(H, p, {"phase0_consensus": 2})


def test_a_check_over_the_kernels_degree_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Over MAX_DEG the C kernels zero every decode: every engine refuses, not
    only those built through a context.
    """
    from alg_decoder import contract

    monkeypatch.setattr(contract, "MAX_CHECK_DEG", 3)
    H, p = _graph()
    with pytest.raises(ValueError, match="MAX_DEG"):
        engine(H, p)


def test_a_graph_past_int32_edges_is_refused() -> None:
    """The kernels index edges in int32; checked on a stub graph."""
    from types import SimpleNamespace

    from alg_decoder.cpu.bp import check_kernel_graph

    def graph(nnz: int) -> SimpleNamespace:
        return SimpleNamespace(indptr=np.array([0, 2, 4]), nnz=nnz)

    check_kernel_graph(graph(2**31 - 1))
    with pytest.raises(ValueError, match="int32"):
        check_kernel_graph(graph(2**31))


def test_the_kernel_call_head_checks_its_arrays() -> None:
    """
    A read-only operand in the wrong dtype is converted; a short alpha schedule
    or a wrong-dtype output buffer (a copy would lose the output) is refused.
    """
    from alg_decoder.cpu.kernels.checkserial_bp import head_args

    H, p = _graph()
    dec = engine(H, p)
    legs = dec._new_buffers()
    det_values = np.zeros(dec.num_detectors, dtype=np.uint8)
    prior = dec.test_channel_llr
    alpha = dec._alpha_for(5, 0.9, 5.0)

    def head(**kw: Any) -> tuple[object, ...]:
        a = {"det_values": det_values, "prior": prior, "alpha": alpha, "llr": legs.llr}
        a.update(kw)
        return head_args(
            dec._graph_args(None),
            dec.num_detectors,
            a["det_values"],
            a["prior"],
            5,
            a["alpha"],
            7,
            a["llr"],
            legs.c2v,
            legs.check_order,
        )

    head()
    head(prior=prior.astype(np.float64), det_values=det_values.astype(bool))
    with pytest.raises(ValueError, match="reads 5 entries of alpha_schedule"):
        head(alpha=alpha[:4])
    with pytest.raises(ValueError, match="llr buffer"):
        head(llr=legs.llr.astype(np.float64))
    # and a real leg still decodes through it
    conv, res, llr = dec._call_bp(det_values, prior, 5, alpha, 7, legs)
    assert conv and res == 0


@pytest.mark.parametrize("blend", [0.0, -0.5])
def test_the_ladder_at_blend_zero_is_refused(blend: float) -> None:
    """
    At blend <= 0 the ladder kernel resets the loss block to the unscaled
    static prior, so the policy refuses it; a decoder at blend 0 takes the mask.
    """
    from alg_decoder.cpu.engine import CpuEngine, LossPolicy

    with pytest.raises(ValueError, match="mask policy"):
        LossPolicy("ladder", blend, 1, 1.0)
    H, p = _graph()
    with pytest.raises(ValueError, match="mask policy"):
        CpuEngine(H, policy=LossPolicy("ladder", blend, 1, 1.0), stack=stack_of())
    assert LossPolicy.of(0.0, None, None) == LossPolicy("mask", None, None, None)
    assert LossPolicy.of(0.5, 1, 1.0) == LossPolicy("ladder", 0.5, 1, 1.0)
    with pytest.raises(ValueError, match="reads no ladder setting"):
        LossPolicy("mask", 1.0, 1, 1.0)
    with pytest.raises(TypeError, match="LossPolicy"):
        CpuEngine(
            H,
            # deliberately not a LossPolicy: the refusal under test
            policy={"loss_mode": "mask"},  # type: ignore[arg-type]
            stack=stack_of(),
        )


def test_a_quorum_relay_runs_the_ladder_only_with_remix_or_mem_ladder() -> None:
    """A mem relay without mem_ladder masks, so it is not a ladder stage."""
    from alg_decoder.stages.registry import runs_ladder

    def p2(**k: Any) -> StageConfig:
        knobs = {"loss_mode": "ladder", "blend_alpha": 1.0, "relay_kind": "mem", **k}
        cfg = config_of(
            [{"kind": "cpu_quorum_relay", "name": "P2", "knobs": knobs}],
            blend_alpha=1.0,
        )
        stage: StageConfig = cfg.decoder.stages[0]
        return stage

    assert not runs_ladder(p2(), 1.0)
    assert runs_ladder(p2(mem_ladder=True), 1.0)
    assert runs_ladder(p2(relay_kind="remix"), 1.0)


def test_a_cpu_only_decoder_takes_one_loss_policy() -> None:
    """
    The decoder's blend fixes every CPU stage's loss policy, so the cascade's
    CPU stages share one engine.
    """
    from alg_decoder.dem_tools.map_to_context import lossless_context
    from alg_decoder.stages.build import build_stages

    H, p = _graph()
    L = sp.csr_matrix(np.ones((1, H.shape[1]), dtype=np.uint8))
    ctx = lossless_context(H, L, p)
    cascade = [
        {"kind": "cpu_prior_relay", "name": "A"},
        {"kind": "cpu_sweep", "name": "B"},
    ]
    stages = build_stages(ctx, config_of(cascade))
    assert cast("CpuStage", stages[0]).engine is cast("CpuStage", stages[1]).engine
    assert cast("CpuStage", stages[0]).engine.policy.loss_mode == "mask"


def test_a_context_without_all_round_columns_masks_no_pauli_column() -> None:
    """
    The masking writes loss mechanisms only: with an empty all-round group, at
    every blend and every measurement lost, the Pauli block keeps its base prior.
    """
    import dataclasses

    from decode_contexts import steane_graph

    from alg_decoder.loss.masking import loss_masks

    ctx: FactorGraph = steane_graph()
    assert len(ctx.all_mech)
    empty = dataclasses.replace(
        ctx,
        all_mech=np.zeros(0, np.int32),
        all_meas=np.zeros(0, np.int64),
        all_llr=np.zeros(0, np.float32),
    )
    n_P = ctx.num_mech_pauli
    meas_lost = np.ones((1, ctx.num_measurements), dtype=bool)
    for blend in (0.0, 0.5, 1.0):
        for c in (ctx, empty):
            llr, _ = loss_masks(c, meas_lost, blend_alpha=blend)
            assert np.array_equal(llr[0, :n_P], ctx.channel_llr_base[:n_P]), blend
