"""
A GPU decoder is a flat stage list, end to end on a real DEM.

A GPU BP, GPU relay and CPU stack (`legacy_specs.production`) decode the gross r12
one-bit (period 4) DEM: the stages carry the ladder masks and column spaces, and
the result carries what reached the CPU stages.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest


@pytest.mark.slow
def test_real_decoder_decodes_through_the_flat_pipeline(cupy: ModuleType) -> None:
    """
    The `legacy_specs.production` cascade (GPU T1 -> GPU T2 -> CPU stack) on the real
    gross r12 one-bit DEM: masks, column spaces and tier accounting all the way
    through.
    """
    from decode_contexts import memory_dem
    from legacy_specs import config_of, production

    from alg_decoder import config
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.decoder import Decoder, cpu_entry
    from alg_decoder.gpu.stage import GpuStage
    from alg_decoder.protocol import shot_labels

    # GPU tiers at 1 iteration each, so shots escalate to the CPU stack; starved
    # CPU tiers keep each escalated shot cheap.
    gpu_knobs = {
        "n_iters": 1,
        "t2_leg_max_iter": 1,
        # three legs: the relay's quorum of 3 is one it can reach (config
        # validation refuses one it cannot), though no leg converges in 1 iteration
        "t2_num_sets": 2,
        "t2_gamma0_iters": 1,
    }
    cpu_knobs = {
        "phase0_iters": 30,
        "phase1_runs": 1,
        "phase1_iters": 4,
        "phase2_runs": 1,
        "phase2_iters": 4,
        "phase2_variants": [(1.0, 0.0)],
        # one variant of a mem relay at one run is two voting legs: a quorum
        # it can reach (config validation refuses one it cannot)
        "phase2_quorum": 2,
        "phase3_single_variants": [("a", 1.0, 4, 0.0, 0.9)],
        "phase3_n_seeds": 1,
        "phase3_relay": [("r", 1.0, 0.2, 1, 4, 0.9)],
    }
    cfg = config_of(production(gpu_knobs, cpu_knobs, blend_alpha=1.0), blend_alpha=1.0)
    # The gross r12 DEM under the zeroed lost-readout model: this asserts the
    # decoder's contract, not the circuit (whose context QEC-Atom builds).
    dem = memory_dem(12, lost_readout="zeroed")
    dec = Decoder(config.with_execution(cfg, cpu_threads=8), dem)
    stages = dec.stages
    assert [type(s).__name__ for s in stages] == ["GpuStage"] * 2 + ["CpuStage"] * 5
    assert isinstance(stages[-1], CpuStage)
    assert all(isinstance(s, GpuStage) for s in stages[:2])

    rng = np.random.default_rng(7)
    n_shots = 16
    # Valid detector values: H @ e for sparse random errors, so T1 solves most shots
    # and only a plausible tail escalates.
    n_det, n_aug = dec.ctx.H_csr.shape
    errs = np.zeros((n_shots, n_aug), dtype=np.int64)
    for i in range(n_shots):
        errs[i, rng.choice(n_aug, size=1 + (i % 3), replace=False)] = 1
    det = np.asarray((dec.ctx.H_csr @ errs.T) % 2, dtype=np.uint8).T
    meas_lost = np.zeros((n_shots, dec.ctx.num_measurements), dtype=bool)
    g = dec.graph
    meas_lost[:, np.unique(g.wire_meas[g.chain_wires])[:2]] = True

    out = dec.decode(det, meas_lost)
    res, timing = out.result, out.result.timing()
    assert out.obs.shape == (n_shots, dec.ctx.num_observables)
    assert timing["t1_shots"] == n_shots

    # The result carries the shots that reached the CPU stack, the escalation
    # count beside the labels, and no hint for a shot that did not fail.
    n_cpu = timing["p0_shots"]  # the first CPU stage's
    assert n_cpu > 0, "the crippled GPU stages should leave shots to the CPU"
    entry = cpu_entry(dec.config)
    assert entry is not None
    _, counts = shot_labels(res.reached[entry], res.failed, has_gpu=True)
    assert counts["t3_ours"] == n_cpu
    assert set(res.hints) <= set(np.flatnonzero(res.failed))
