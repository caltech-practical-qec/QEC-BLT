"""
The CPU stack is composable, and a config's CPU stages build the same stack.

Drop, reorder and duplicate tiers, run a single one, and drive the stack from a
config's stages, each checked on real BP decodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import FLAT_DEFAULTS, config_of, cpu_specs, engine

from alg_decoder.cpu.engine import CpuEngine
from alg_decoder.cpu.strategies import P0Sweep, P2QuorumRelay

#: Starved tiers, so shots spread across them (flat CPU keys over the
#: strategies' class defaults, `FLAT_DEFAULTS`).
TIERS: dict[str, Any] = {
    "phase0_variants": [("std", 1.0, 0.0, 0), ("hot", 1.3, 0.1, 1000)],
    "phase0_iters": 4,
    "phase1_priors": [1.0, 0.7],
    "phase1_runs": 2,
    "phase1_iters": 5,
    "phase2_variants": [(1.0, 0.0), (0.8, 0.3)],
    "phase2_runs": 2,
    "phase2_iters": 5,
    "phase3_single_variants": [("a", 0.9, 8, 0.3, 0.99), ("b", 1.1, 8, 0.0, 0.9)],
    "phase3_n_seeds": 2,
    "phase3_relay": [("r", 1.0, 0.2, 8, 60, 0.99)],
}


def _problem(
    n_shots: int = 30,
) -> tuple[Any, npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """
    A random 3-regular DEM of 60 mechanisms on 30 detectors: `(H, priors,
    det_values)`, H CSR, on `n_shots` shots of 1 to 6 random mechanisms.
    """
    rng = np.random.default_rng(4242)
    cols = np.zeros((30, 60), dtype=np.uint8)
    for v in range(60):
        cols[rng.choice(30, size=3, replace=False), v] = 1
    errs = np.zeros((n_shots, 60), dtype=np.uint8)
    for i in range(n_shots):
        errs[i, rng.choice(60, size=1 + (i % 6), replace=False)] = 1
    return (
        sp.csr_matrix(cols),
        np.full(60, 0.01),
        ((errs @ cols.T) % 2).astype(np.uint8),
    )


def _decode(
    dec: CpuEngine, det_values: npt.NDArray[np.uint8]
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], list[str]]:
    r = decode_batch(dec, det_values, n_threads=1)
    return np.asarray(r.preds), np.asarray(r.converged), [str(m) for m in r.methods]


def test_a_configs_stages_decode_bit_identically_to_the_stack_they_describe() -> None:
    """
    The runners a config's CPU stages build (`stages.cpu.strategy`) decode
    byte-identically to the same stack written as flat CPU keys
    (`legacy_specs.engine`).
    """
    from alg_decoder.stages.cpu import loss_policy, strategy

    H, priors, det_values = _problem()
    flat_dec = engine(H, priors, TIERS)
    cfg = config_of(cpu_specs({**FLAT_DEFAULTS, **TIERS}))
    stages = cfg.decoder.stages
    (policy,) = {loss_policy(s.knobs, 0.0) for s in stages}
    spec_dec = CpuEngine(H, policy=policy, stack=[strategy(s.knobs) for s in stages])
    spec_dec.test_channel_llr = flat_dec.test_channel_llr  # type: ignore[attr-defined]
    pf, cf, mf = _decode(flat_dec, det_values)
    ps, cs, ms = _decode(spec_dec, det_values)
    np.testing.assert_array_equal(pf, ps)
    np.testing.assert_array_equal(cf, cs)
    assert mf == ms


def test_drop_a_tier() -> None:
    """
    Remove P2 from the stack: nothing may end at bp_p2, everything still
    decodes, and the shots P2 catches in the full stack escalate deeper
    instead of vanishing.
    """
    H, priors, det_values = _problem()
    base = engine(H, priors, TIERS)
    _, _, m_base = _decode(base, det_values)
    assert "bp_p2" in m_base, "toy problem stopped exercising p2; rebuild it"

    no_p2 = [r for r in list(base._stack) if not isinstance(r, P2QuorumRelay)]
    dec = engine(H, priors, TIERS, stack=no_p2)
    _, _, m = _decode(dec, det_values)
    assert "bp_p2" not in m
    assert len(m) == len(m_base)


def test_reorder_tiers() -> None:
    """
    With P3 first, it claims shots the cheap tiers take in the base order: the
    stack honors the given order (first hit wins).
    """
    H, priors, det_values = _problem()
    base = engine(H, priors, TIERS)
    _, _, m_base = _decode(base, det_values)

    stack = list(base._stack)
    reordered = [stack[3], *stack[:3], stack[4]]  # P3 first
    dec = engine(H, priors, TIERS, stack=reordered)
    _, conv, m = _decode(dec, det_values)
    assert m.count("bp_p3") > m_base.count("bp_p3"), (
        "P3 first must claim shots the cheap tiers take in the base order"
    )
    # Reordering changes WHO answers, not WHETHER someone answers.
    assert conv.sum() >= sum(1 for x in m_base if x != "fail") - 2


def test_duplicate_a_tier_with_its_own_seed_block() -> None:
    """
    A P2 twin on its own seed_block, placed after P2, accepts a shot P2 failed;
    on P2's seed block it repeats P2's legs and changes nothing.
    """
    H, priors, det_values = _problem()
    base = engine(H, priors, TIERS)
    p_base, conv_base, m_base = _decode(base, det_values)

    def with_twin(
        seed_block: int,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], list[str]]:
        stack = list(base._stack)
        twin = P2QuorumRelay(
            variants=TIERS["phase2_variants"],
            runs=2,
            iters=5,
            alpha_max=0.99,
            tau=5.0,
            quorum=1,
            stop_nconv=5,
            relay_kind="remix",
            mem=None,
            seed_block=seed_block,
            method="bp_p2_twin",
        )
        stack.insert(3, twin)
        return _decode(engine(H, priors, TIERS, stack=stack), det_values)

    _, conv, m = with_twin(777_000)  # its OWN stream
    assert "bp_p2_twin" in m, "a twin on its own stream must rescue a shot P2 failed"
    assert conv.sum() >= conv_base.sum(), "an added tier can only rescue shots"
    p_same, conv_same, m_same = with_twin(P2QuorumRelay.seed_block)  # P2's stream
    assert "bp_p2_twin" not in m_same
    np.testing.assert_array_equal(p_same, p_base)
    assert m_same == m_base


def test_a_one_tier_decoder_is_a_valid_decoder() -> None:
    """A single-tier stack sends the shots it cannot solve to 'fail'."""
    H, priors, det_values = _problem()
    only_p0 = P0Sweep(
        variants=TIERS["phase0_variants"], iters=4, alpha_max=0.99, tau=5.0, consensus=1
    )
    dec = engine(H, priors, TIERS, stack=[only_p0])
    _, conv, m = _decode(dec, det_values)
    assert set(m) <= {"bp_p0", "fail"}
    assert 0 < conv.sum() < len(m), "expected a mix of solved and failed"
