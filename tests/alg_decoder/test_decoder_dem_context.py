"""
A `Decoder` built on a `DemContext`: its CPU and GPU stages and its masking use
the factor graph built from it (`loss.graph.factor_graph`).

Also a general DEM (decoded in the graph's columns, answered in its own
mechanisms), the linear model, the static-prior path at blend 0, a wide
exclusion group, and a lossless DEM.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from decode_contexts import steane_dem

# the small circuits of the DEM tools' tests
sys.path.append(str(Path(__file__).resolve().parent / "dem_tools"))

#: the ladder at blend 1, starved so shots land in several stages
CPU_KNOBS: dict[str, Any] = {
    "loss_mode": "ladder",
    "phase0_iters": 4,
    "phase1_iters": 5,
    "phase2_iters": 5,
}


def _shots(dem: Any, n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Lossy shots: every shot loses three wires, errors drawn at its priors."""
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks

    g = factor_graph(dem)
    rng = np.random.default_rng(7)
    meas_lost = np.zeros((n, dem.num_measurements), bool)
    for b in range(n):
        meas_lost[b, rng.choice(g.wire_meas, size=3, replace=False)] = True
    llr, _ = loss_masks(g, meas_lost, blend_alpha=1.0)
    p = np.clip(2.0 / (1.0 + np.exp(llr.astype(np.float64))), 0, 0.5)
    err = (rng.random(p.shape) < p).astype(np.uint8)
    det = ((dem.H_csr @ err.T).T % 2).astype(np.uint8)
    return det, meas_lost


def test_a_dem_context_builds_its_gpu_stages_on_its_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GPU stages read the factor graph too."""
    from legacy_specs import config_of, production

    from alg_decoder.decoder import Decoder, has_gpu
    from alg_decoder.stages import build

    monkeypatch.setattr(build, "build_stage", lambda ctx, *a, **k: ctx)
    gpu = config_of(production(blend_alpha=1.0), blend_alpha=1.0)
    assert has_gpu(gpu)
    dec = Decoder(gpu, steane_dem())
    assert dec.graph is not None
    assert dec.stages and all(on is dec.graph for on in dec.stages)


def _general_dem() -> Any:
    """
    A small general DEM: a dummy, two commons on one t node, and a mechanism
    on two nodes of one wire, so the decoder runs one degenerate copy;
    each mechanism on two of eight detectors, the observable on a few.
    """
    from ladder_dems import Round, general_dem, plain

    wires = [
        [
            Round(0.4, [plain(0.4, "a"), (0.3, [("b", 0.6), ("c", 0.5)])]),
            Round(0.3, [plain(0.5, "a")], [("d", 0.5), ("e", 0.3)]),
            Round(0.3, [plain(0.6, "f")], [("g", 0.5)]),
        ],
        [Round(1.0, [plain(0.5, "h"), plain(0.3, "i")])],
    ]
    probe = general_dem(wires, n_P=6)
    rng = np.random.default_rng(5)
    H = np.zeros((8, probe.num_mech), np.uint8)
    for j in range(probe.num_mech):
        H[rng.choice(8, size=2, replace=False), j] = 1
    L = (rng.random((1, probe.num_mech)) < 0.3).astype(np.uint8)
    return general_dem(wires, n_P=6, H=H, L=L)


def test_a_general_dem_decodes_in_its_own_mechanisms() -> None:
    """
    The stages decode the factor graph's columns (one extra for the copy); the
    decoder answers, and takes per-shot priors, in the DEM's mechanisms.
    """
    from legacy_specs import config_of, cpu

    from alg_decoder.decoder import Decoder

    dem = _general_dem()
    dec = Decoder(config_of(cpu(CPU_KNOBS), blend_alpha=1.0), dem)
    assert dec.graph is not None and dec.graph.num_mech == dem.num_mech + 1
    rng = np.random.default_rng(1)
    n = 24
    meas_lost = rng.random((n, dem.num_measurements)) < 0.7
    p = np.concatenate(
        [
            np.full((n, dem.num_mech_pauli), 0.02),
            np.where(meas_lost[:, dem.mech_meas], 0.3, 0.0),
        ],
        axis=1,
    )
    err = (rng.random(p.shape) < p).astype(np.uint8)
    det = ((dem.H_csr @ err.T).T % 2).astype(np.uint8)
    out = dec.decode(det, meas_lost)
    corr = out.result.corrections
    assert corr.shape == (n, dem.num_mech)
    ok = ~out.result.failed
    assert ok.sum() >= n // 2
    assert np.array_equal((dem.H_csr @ corr[ok].T).T % 2, det[ok])
    assert np.array_equal(out.obs[ok], (dem.L_csr @ corr[ok].T).T % 2)

    masked = dec._batch(det, meas_lost).channel_llr
    again = dec.decode(det, meas_lost, channel_llr=masked[:, : dem.num_mech])
    assert np.array_equal(again.result.corrections, corr)


def test_an_engine_on_the_dems_own_columns_refuses_its_copies() -> None:
    """
    A CPU engine built on a DEM with a copy must run the factor graph's H: on
    the DEM's own, the sweep would write a column H does not have.
    """
    from legacy_specs import engine

    from alg_decoder.loss.graph import factor_graph

    dem = _general_dem()
    priors = np.full(dem.num_mech, 0.01)
    with pytest.raises(ValueError, match="columns"):
        engine(dem.H_csr, priors, CPU_KNOBS, ladder_ctx=dem)
    g = factor_graph(dem)
    engine(g.H_csr, np.full(g.num_mech, 0.01), CPU_KNOBS, ladder_ctx=g)


def test_the_linear_model_decodes() -> None:
    """
    A linear DemContext (no wire) decodes on the CPU under the ladder and mask
    configs alike.
    """
    from decode_contexts import steane_circuit
    from legacy_specs import config_of, cpu

    from alg_decoder.decoder import Decoder
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map
    from alg_decoder.dem_tools.map_to_context import map_to_context

    circuit = steane_circuit()
    dem = map_to_context(circuit_to_map(circuit, n_workers=1), circuit, model="linear")
    det, meas_lost = _shots(steane_dem())  # the ladder's shots: same circuit
    for knobs, blend in ((CPU_KNOBS, 1.0), ({"loss_mode": "mask"}, 0.0)):
        dec = Decoder(config_of(cpu(knobs), blend_alpha=blend), dem)
        assert dec.graph is not None and dec.graph.num_wires == 0
        out = dec.decode(det, meas_lost)
        ok = ~out.result.failed
        assert ok.sum() >= det.shape[0] // 2
        corr = out.result.corrections[ok]
        assert np.array_equal((dem.H_csr @ corr.T).T % 2, det[ok])


def test_the_static_prior_path_never_reads_the_ladder() -> None:
    """
    At blend_alpha 0 a ladder DemContext decodes on its static priors
    (`cond_llr`) alone; its members' and commons' probabilities change nothing.
    """
    import dataclasses

    from legacy_specs import config_of, cpu

    from alg_decoder.decoder import Decoder

    dem = steane_dem()
    moved = dataclasses.replace(
        dem,
        member_p=np.asarray(dem.member_p) * 0.5,
        common_p=np.asarray(dem.common_p) * 0.5,
    )
    cfg = config_of(cpu({"loss_mode": "mask"}), blend_alpha=0.0)
    det, meas_lost = _shots(dem)
    a = Decoder(cfg, dem).decode(det, meas_lost)
    b = Decoder(cfg, moved).decode(det, meas_lost)
    assert np.array_equal(a.obs, b.obs)
    assert np.array_equal(a.result.corrections, b.result.corrections)
    assert np.array_equal(a.result.accept_tier, b.result.accept_tier)


def test_a_wide_exclusion_group_is_held_by_the_kernels() -> None:
    """
    An X check of weight 20 gives a wire of more than 16 members; the factor
    graph holds it within the GPU width ceilings (`contract.check_gpu_widths`).
    """
    from small_loss_circuits import css_memory

    from alg_decoder.contract import GPU_MAX_MEMBERS, check_gpu_widths
    from alg_decoder.dem_tools import build_map
    from alg_decoder.loss.graph import factor_graph

    weight = 20
    chain = [
        [1 if j in (i, i + 1) else 0 for j in range(weight)] for i in range(weight - 1)
    ]
    m = build_map(css_memory([[1] * weight], rounds=2, Hz=chain), n_workers=1)
    g = factor_graph(m.context())
    assert 16 < g.max_members <= GPU_MAX_MEMBERS
    check_gpu_widths(g.max_rounds, g.max_members, g.max_dummy)


def test_a_lossless_dem_has_no_loss_flags_axis() -> None:
    """
    A lossless circuit's `DemContext` counts its measurements, but its factor
    graph's `num_measurements` is 0, which the decoder reads as lossless.
    """
    import stim
    from small_loss_circuits import steane_memory

    from alg_decoder.dem_tools import build_map
    from alg_decoder.loss.graph import factor_graph

    lossless = stim.Circuit()
    for ins in steane_memory(rounds=3).flattened():
        if ins.name not in ("I_ERROR", "II_ERROR"):
            lossless.append(ins)
    dem = build_map(lossless, n_workers=1).context()
    assert dem.num_mech_loss == 0 and dem.num_measurements > 0
    g = factor_graph(dem)
    assert g.num_measurements == 0 and g.num_mech == g.num_mech_pauli


def test_a_mechanism_both_all_round_and_on_a_node_is_refused() -> None:
    """
    A loss mechanism that is both a wire's all-round mechanism and a member (or
    a common) is refused as a construction bug when the factor graph is built.
    """
    from ladder_dems import Round, general_dem, plain

    from alg_decoder.loss.graph import factor_graph

    ok = general_dem([[Round(1.0, [plain(0.4, "a")])]])
    factor_graph(ok)
    for rounds in (
        [Round(1.0, [plain(0.4, "all0")])],
        [Round(0.5, [plain(0.4, "a")]), Round(0.5, commons=[("all0", 0.3)])],
    ):
        with pytest.raises(ValueError, match="both all-round and on a ladder node"):
            factor_graph(general_dem([rounds]))
