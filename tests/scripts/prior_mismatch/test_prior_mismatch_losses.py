"""
A circuit's loss sites and a shot's forced losses
(`scripts.prior_mismatch.losses`), and the divergences of a comparison.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import divergence, gauge, losses


def test_sites_and_forced_circuit(surface_point):
    circuit, point, _ = surface_point
    sites = point.sites
    flat = circuit.flattened()
    n_slot = sum(len(i.targets_copy()) for i in flat if i.name == "I_ERROR")
    n_pair = sum(len(i.targets_copy()) // 2 for i in flat if i.name == "II_ERROR")
    assert len(sites.slot_p) == n_slot == len(point.model.target_loc)
    assert sites.pair_slots.shape == (n_pair, 2)
    # no event: the circuit without its loss instructions; every other line kept
    bare = sites.forced(losses.LossEvents.none())
    assert not any(i.name in ("I_ERROR", "II_ERROR") for i in bare)
    assert bare.num_detectors == circuit.num_detectors
    # one slot and one pair forced at probability 1, on the right atoms
    events = losses.LossEvents(np.array([3]), np.array([2]))
    forced = [i for i in sites.forced(events) if i.name in ("I_ERROR", "II_ERROR")]
    assert [(i.name, i.gate_args_copy()) for i in forced] == [
        ("I_ERROR", [1.0]),
        ("II_ERROR", [1.0]),
    ]
    assert sites.lost_slots(events).tolist() == sorted(
        {3, *sites.pair_slots[2].tolist()}
    )
    _, meas_lost = sites.write(events)
    assert meas_lost.sum() >= 1


def test_draw_scales_the_loss_rates_only(surface_point):
    _, point, _ = surface_point
    sites = point.sites
    rng = np.random.default_rng(0)
    counts = {
        s: np.mean([len(sites.lost_slots(sites.draw(rng, s))) for _ in range(400)])
        for s in (0.5, 2.0)
    }
    expected = sites.slot_p.sum() + 2 * sites.pair_p.sum()
    assert counts[0.5] == pytest.approx(0.5 * expected, rel=0.15)
    assert counts[2.0] == pytest.approx(2.0 * expected, rel=0.15)
    assert len(sites.draw(rng, 0.0).slots) == 0
    with pytest.raises(ValueError, match="outside"):
        sites.draw(rng, 1e3)


def test_pair_without_its_single_site_is_refused():
    with pytest.raises(ValueError, match="does not follow"):
        losses.LossSites.of(stim.Circuit("R 0 1\nCX 0 1\nII_ERROR(0.1) 0 1\nM 0 1"))


def test_divergence_of_one_class_is_exact():
    rng = np.random.default_rng(0)
    one = gauge.Shift(0, 1, 1, {}, {}, {1: (0.2, 0.3)}, (0.0, 0.0))
    rec = divergence.of(one, rng, n_mc=200_000)
    assert rec["tv"] == pytest.approx(0.1, abs=0.005)
    assert rec["kl"] == pytest.approx(0.3 * np.log(0.3 / 0.2) + 0.7 * np.log(0.7 / 0.8))
    assert rec["delta"][0] == pytest.approx(np.log(0.3 / 0.7) - np.log(0.2 / 0.8))
    phantom = gauge.Shift(0, 0, 2, {}, {1: 0.1, 2: 0.2}, {}, (0.0, 0.0))
    rec = divergence.of(phantom, rng)
    assert rec["tv"] == pytest.approx(1 - 0.9 * 0.8)
    assert rec["tv_phantom"] == pytest.approx(1 - 0.9 * 0.8)
    assert rec["kl"] == pytest.approx(-np.log(0.9 * 0.8)) and rec["tv_shift"] == 0
    new = gauge.Shift(0, 1, 0, {4: 0.1}, {}, {}, (0.0, 0.0))
    rec = divergence.of(new, rng)
    assert rec["kl"] == float("inf") and rec["tv"] == pytest.approx(0.1)
    assert rec["tv_lo"] <= rec["tv"] <= rec["tv_hi"]
