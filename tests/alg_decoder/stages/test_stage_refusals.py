"""
What a config's stages refuse at validation, before any context exists, and
what the CPU engine refuses of a block it is asked to run.

Each refused setting would otherwise decode as something else with no error.
The shipped configs pass every check with their digests unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import local_configs
import numpy as np
import pytest
import scipy.sparse as sp
from legacy_specs import config_of

from alg_decoder import config

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

#: each shipped config's digest, the identity its runs are recorded under;
#: a change of a config's loss model or knobs changes it
SHIPPED_DIGESTS = {
    "loss_reliable_first_2026_11": (
        "a396ed4a7a577bbabe105afa9443cbe4eaf160e7d34109d62090acbe655eb158"
    ),
    "lossfree_items_2026_10_q3": (
        "9971baebfe1c26418c9ae17db43319c9cb734b4823fcaae32ed3da57b577d266"
    ),
    "sandbox_joint_t1d": (
        "572a7ce362ef469b29492c4fe01430fec6cb1b87d44bf0f4fa8489ff87c3d151"
    ),
    "loss_staircase_passes_2026_11": (
        "8bf8d0f807fd58c5c177c2b2ac1338454d77018895abaad9df87388295410eb5"
    ),
    "loss_fallback_cpu_ip_2026_11": (
        "22bb77863130c0b57968dc6c518b118dbf1c412f055f36a57bd9038744b167e9"
    ),
    "loss_budget_stack_2026_11": (
        "c19a8242e453b62c79390002bee78215c4b68a3fb67d56bc86a0824a667270f1"
    ),
    "loss_budget_stack_24_layers_2026_11": (
        "32fac8a4ab94f220663426fdbc1aa8bc5c89db7a37c3da45651a06120bb69a09"
    ),
    "loss_relay_vote_1ms_2026_11": (
        "788fd475920c71b1acaf7d82c7d1da6da540313f82b8b2f653f44ad5c68e25d0"
    ),
    "loss_relay_vote_2ms_2026_11": (
        "8d26538470e0768bce91ab043e45ac17a19ad3c683dbe102e4490ccb2a2fe633"
    ),
    "loss_relay_vote_4ms_2026_11": (
        "072ea26e5746466ba5ee2bd27e408c0d3374c74890da3c2ea55bb8c8f8f4c6be"
    ),
    "loss_relay_vote_8ms_2026_11": (
        "05e95e8ae239ad858ab547934ab79286ef7b762b5c788a6a9ccbc3b4a24214ce"
    ),
}


def _stage(kind: str, blend: float = 0.0, **knobs: Any) -> config.Config:
    policy = {"loss_mode": "ladder", "blend_alpha": blend} if blend else {}
    return config_of(
        [{"kind": kind, "name": "S", "knobs": {**policy, **knobs}}],
        blend_alpha=blend,
    )


def test_the_shipped_configs_pass_every_refusal_with_their_digests() -> None:
    assert set(SHIPPED_DIGESTS) == {*config.names(), *local_configs.names()}
    for name, digest in SHIPPED_DIGESTS.items():
        cfg = local_configs.named(name)  # validates every stage at its blend
        assert config.digest(cfg) == digest, name
        assert config.loads(config.dumps(cfg)) == cfg


@pytest.mark.parametrize(
    "knobs, match",
    [
        ({"ladder_every": 0}, "ladder_every"),
        ({"ladder_every": -3}, "ladder_every"),
        ({"loss_damping": 0.0}, "loss_damping"),
        ({"loss_damping": 1.5}, "loss_damping"),
    ],
)
def test_a_ladder_setting_the_kernel_cannot_use_is_refused(
    knobs: dict[str, Any], match: str
) -> None:
    """`ladder_every` must be at least 1; a damping outside (0, 1] is no blend."""
    with pytest.raises(ValueError, match=match):
        _stage("cpu_sweep", blend=1.0, **knobs)


@pytest.mark.parametrize(
    "kind, knobs, match",
    [
        ("cpu_sweep", {"variants": []}, "no variants"),
        ("cpu_prior_relay", {"priors": []}, "no variants"),
        ("cpu_quorum_relay", {"variants": []}, "no variants"),
        ("cpu_single_sweep", {"variants": []}, "no variants"),
        ("cpu_sweep", {"iters": 0}, "iters"),
        ("cpu_prior_relay", {"runs": 0}, "runs"),
        ("cpu_quorum_relay", {"iters": 0}, "iters"),
        ("cpu_single_sweep", {"n_seeds": 0}, "n_seeds"),
        ("cpu_sweep", {"consensus": 0}, "consensus"),
        ("cpu_quorum_relay", {"quorum": 0}, "quorum"),
        ("cpu_relay_table", {"quorum": 0}, "quorum"),
        ("cpu_quorum_relay", {"quorum": 999}, "never accept"),
        # the runner would cap at the quorum, not at what the config says
        ("cpu_quorum_relay", {"quorum": 3, "stop_nconv": 2}, "stop_nconv 2 is below"),
        (
            "cpu_relay_table",
            {"variants": [("a", 1.0, 0.1, 2, 10, 0.9)], "quorum": 3},
            "never accept",
        ),
        (
            "cpu_relay_table",
            {"variants": [("a", 1.0, 0.1, 0, 10, 0.9)]},
            "variant runs",
        ),
    ],
)
def test_a_cpu_stage_that_would_run_nothing_is_refused(
    kind: str, knobs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _stage(kind, **knobs)


def test_a_pauli_jitter_below_zero_is_refused() -> None:
    """A negative jitter would validate and never apply: it runs only above 0."""
    with pytest.raises(ValueError, match="pauli_jitter"):
        _stage("gpu_bp", pauli_jitter=-0.1, jitter_seed=1)


def test_the_relay_ramp_has_no_time_constant_to_set() -> None:
    with pytest.raises(ValueError, match="alpha_const"):
        _stage("gpu_relay", alpha_const=False)


@pytest.mark.parametrize(
    "kind, knobs, match",
    [
        ("gpu_bp", {"algorithm": "bogus"}, "algorithm"),
        ("gpu_bp", {"check_order": -2}, "check_order"),
        ("gpu_relay", {"check_order": -2}, "set reshuffle"),
        ("gpu_relay", {"check_order": 7, "reshuffle": 5}, "colored cut"),
        ("gpu_bp", {"iters": 0}, "iters"),
        ("gpu_bp", {"k": 0}, "k 0"),
        ("gpu_bp", {"latch_every": -1}, "latch_every"),
        ("gpu_bp", {"graph_segment": -1}, "graph_segment"),
        ("gpu_bp", {"exit_every": 5, "latch_every": 0}, "exit_every"),
        ("gpu_bp", {"exit_every": 5, "latch_every": 2}, "exit_every"),
        ("gpu_relay", {"quorum": 0}, "quorum"),
        ("gpu_relay", {"quorum": 7, "num_sets": 5}, "never accept"),
        # refused at the build (`SoftMerge.merge_of`), so also before it
        ("gpu_bp", {"soft_merge": "gauge"}, "soft_merge needs blend_alpha 1"),
        ("gpu_relay", {"soft_merge": "full"}, "soft_merge needs blend_alpha 1"),
        ("gpu_relay", {"leg_max_iter": 0}, "leg_max_iter"),
        ("gpu_relay", {"gamma0_iters": 0}, "gamma0_iters"),
        ("gpu_relay", {"latch_every": -1}, "latch_every"),
        ("gpu_relay", {"k": 0}, "k 0"),
        ("gpu_bp", {"ladder_every": 0}, "ladder_every 0"),
        ("gpu_relay", {"ladder_every": -1}, "ladder_every -1"),
    ],
)
def test_the_gpu_constructors_context_free_refusals_hold_at_validation(
    kind: str, knobs: dict[str, Any], match: str
) -> None:
    """The kinds' checks refuse these before any context builds a tier."""
    with pytest.raises(ValueError, match=match):
        _stage(kind, **knobs)


def _engine(policy_blend: float, stack: list[Any], **kw: Any) -> CpuEngine:
    from alg_decoder.cpu.engine import CpuEngine, LossPolicy

    rng = np.random.default_rng(1)
    H = sp.csr_matrix((rng.random((6, 10)) < 0.4).astype(np.uint8))
    return CpuEngine(H, policy=LossPolicy.of(policy_blend, 1, 1.0), stack=stack, **kw)


def test_an_engine_admits_every_block_not_only_the_first() -> None:
    """
    The shared engine is built with the first stage's block; `admit` refuses a
    later block that needs more (an L to vote with, the ladder policy).
    """
    from alg_decoder.cpu.strategies import (
        MemRelay,
        P0Sweep,
        P1PriorRelay,
        P2QuorumRelay,
    )

    first = P0Sweep([("a", 1.0, 0.0, 0)], 5, 0.9, 5.0, 1)
    voting = P1PriorRelay([1.0, 1.1], 2, 5, 0.9, 5.0, 2)
    mem = MemRelay(0.1, 5, 0.15, 0.3, True)
    mem_ladder = P2QuorumRelay([(1.0, 0.0)], 2, 5, 0.9, 5.0, 1, 1, "mem", mem)
    eng = _engine(0.0, [first])
    eng.admit(first)
    with pytest.raises(ValueError, match="needs the logical"):
        eng.admit(voting)
    with pytest.raises(ValueError, match="needs the ladder policy"):
        eng.admit(mem_ladder)


def test_building_a_cascade_admits_each_cpu_stage_on_the_shared_engine() -> None:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.dem_tools.map_to_context import lossless_context
    from alg_decoder.stages.build import build_stages

    rng = np.random.default_rng(1)
    H = sp.csr_matrix((rng.random((6, 10)) < 0.4).astype(np.uint8))
    L = sp.csr_matrix(np.ones((1, 10), dtype=np.uint8))
    ctx = lossless_context(H, L, np.full(10, 0.01))
    seen: list[object] = []
    admit = CpuEngine.admit

    def spy(self: CpuEngine, block: Any) -> None:
        seen.append(block)
        admit(self, block)

    cfg = config_of(
        [
            {"kind": "cpu_sweep", "name": "A"},
            {"kind": "cpu_prior_relay", "name": "B"},
            {"kind": "cpu_single_sweep", "name": "C"},
        ]
    )
    CpuEngine.admit = spy  # type: ignore[method-assign]
    try:
        stages = build_stages(ctx, cfg)
    finally:
        CpuEngine.admit = admit  # type: ignore[method-assign]
    # the constructor admits the first block, the build the other two
    assert [type(b).__name__ for b in seen] == [
        "P0Sweep",
        "P1PriorRelay",
        "P3SingleSweep",
    ]
    assert len(stages) == 3


def test_the_mask_policy_takes_a_graph_with_more_rounds_than_a_sweep_holds() -> None:
    """
    The factor graph is packed only under the ladder policy.

    The mask policy reads nothing of the ladder, whatever its width.
    """
    from alg_decoder.cpu.strategies import P0Sweep

    ctx = SimpleNamespace(cond_llr=np.zeros(2), max_rounds=100)
    block = P0Sweep([("a", 1.0, 0.0, 0)], 5, 0.9, 5.0, 1)
    eng = _engine(0.0, [block], ladder_ctx=cast("Any", ctx))
    assert eng._ladder is None and eng._n_P == 8  # the Pauli block the trim keeps
