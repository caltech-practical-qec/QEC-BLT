"""
The windowed decoder on the T1/T2 + CPU cascade of `legacy_specs.production`
against the batch one: one window over the whole circuit must equal the batch
decoder. Inputs are stim's lossless samples with random loss masks, which
suffices for a decoder-vs-decoder comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from window_layouts import dem_dir, dem_of, loss_point

if TYPE_CHECKING:
    from problems import PlanDecoder

    from alg_decoder.decoder import Decoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

#: The committed gross144 r12 DEM, Knill teleportation every 4 rounds.
POINT = loss_point(12, gadget="knill")
D = dem_dir(POINT)


def _inputs(
    n: int, n_meas: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], npt.NDArray[Any]]:
    import stim

    c = stim.Circuit.from_file(f"{D}/noisy_circuit.stim")
    det, obs = c.compile_detector_sampler(seed=11).sample(n, separate_observables=True)
    meas_lost = np.random.default_rng(5).random((n, n_meas)) < 3e-4
    return det.astype(np.uint8), meas_lost, obs


def _decoder(
    windows: tuple[tuple[int, int, int], ...] | None = None,
    *,
    commit: int = 1,
    buffer: int = 1,
) -> Decoder | PlanDecoder:
    """
    The production cascade at blend 1 on the r12 Knill DEM, windowed by `windows`.

    None gives a `Decoder` on the whole circuit. Windows are given by hand
    because QEC-Atom cannot parse a circuit this short.
    """
    from legacy_specs import config_of, production
    from problems import PlanDecoder
    from window_layouts import dem_plan

    from alg_decoder import config
    from alg_decoder.decoder import Decoder

    cfg = config_of(production(blend_alpha=1.0), blend_alpha=1.0)
    cfg = config.with_execution(cfg, cpu_threads=8)
    if windows is None:
        return Decoder(cfg, dem_of(D))
    plan = dem_plan(
        D,
        commit=commit,
        buffer=buffer,
        windows=windows,
        loss_model=cfg.decoder.loss_model,
        lost_readout=POINT.lost_readout,
    )
    return PlanDecoder(plan, cfg)


@pytest.mark.gpu
@pytest.mark.slow
def test_one_window_is_the_batch_decoder(cupy: Any) -> None:
    from problems import PlanDecoder, decode_plan

    from alg_decoder.decoder import Decoder

    batch = _decoder()
    n_seams = 4  # r12: teleports at rounds 4, 8 and 12, plus the final readout
    win = _decoder(((0, n_seams, n_seams),), commit=n_seams, buffer=0)
    assert isinstance(batch, Decoder) and isinstance(win, PlanDecoder)
    assert len(win.plan.windows) == 1
    det, meas_lost, _ = _inputs(256, batch.ctx.num_measurements)
    whole = batch.decode(det, meas_lost).obs
    assert np.array_equal(whole, decode_plan(win, det, meas_lost).obs)


@pytest.mark.gpu
@pytest.mark.slow
def test_windowed_runs_and_rolls_up_per_shot(cupy: Any) -> None:
    """
    c1/b1 (QEC-Atom's layout of r12): two windows, two kinds (the second
    commits through the end); counters are PER SHOT.
    """
    from collections import Counter

    from problems import PlanDecoder, decode_plan

    from alg_decoder.decoder import cpu_entry
    from alg_decoder.protocol import shot_labels

    win = _decoder(((0, 1, 2), (1, 4, 4)))
    assert isinstance(win, PlanDecoder)
    assert len(win.plan.windows) == 2 and len(win.plan.kind_reps) == 2
    n_shots = 128
    det, meas_lost, _ = _inputs(n_shots, win.plan.ctx.num_measurements)
    run = decode_plan(win, det, meas_lost)
    assert run.obs.shape == (n_shots, win.plan.ctx.L_csr.shape[0])
    tiers = np.stack([np.asarray(w.accept_tier) for w in run.windows], axis=1)
    assert tiers.shape == (n_shots, 2)
    entry = cpu_entry(win.config)
    assert entry is not None
    # a shot escalated if it reached the CPU stages in any window
    none = np.zeros(n_shots, dtype=bool)
    escalated = np.logical_or.reduce([w.reached.get(entry, none) for w in run.windows])
    methods, counts = shot_labels(escalated, run.failed, has_gpu=True)
    mc = Counter(methods)
    assert mc["gpu_t1t2"] + mc["t3_ours_ok"] + mc["t3_ours_fail"] == n_shots
    assert counts["t3_ours"] <= n_shots
