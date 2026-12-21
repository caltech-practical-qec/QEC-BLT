"""
Both models of a shot's losses (`scripts.prior_mismatch.census`): the
identity case, the per-shot checks, and the exact model against QEC-Atom's
samples of the same losses.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import gauge, losses, oracle


def test_no_loss_models_agree(surface_point):
    _, point, _ = surface_point
    point.anchor()
    rec = point.record(point.models(losses.LossEvents.none()), np.random.default_rng(0))
    assert rec["tv"] == 0 and rec["kl"] == 0 and rec["n_lost"] == 0


def test_support_and_coverage_hold_on_drawn_shots(surface_point):
    """
    On a code whose lost atoms randomize their checks: no class of the
    exact model is missing from ours, and its gauge lies inside ours.
    """
    _, point, _ = surface_point
    rng = np.random.default_rng(1)
    lost = 0
    for _ in range(60):
        rec = point.record(point.models(point.sites.draw(rng, 2.0)), rng)
        assert rec["n_new"] == 0 and rec["gauge_inside"]
        assert rec["tv_lo"] - 4 * rec["tv_se"] <= rec["tv"] <= rec["tv_hi"] + 1e-9
        assert rec["kl"] == pytest.approx(rec["kl_shift"] + rec["kl_phantom"])
        lost += rec["n_lost"]
    assert lost > 60  # the draws do lose atoms


def test_locations_keep_the_first_loss_of_a_wire(surface_point):
    _, point, _ = surface_point
    m = point.model
    wire = np.flatnonzero(m.loc_meas == m.loc_meas[np.argmax(np.bincount(m.loc_meas))])
    slots = [int(np.flatnonzero(m.target_loc == k)[0]) for k in wire[:3]]
    assert m.locations_of(slots[::-1]).tolist() == [int(wire[0])]
    assert m.lost_readouts([wire[0]]).tolist() == [int(m.loc_meas[wire[0]])]


def test_exact_model_matches_the_sampler(surface_point):
    """
    The exact model's detector and observable rates are those of
    QEC-Atom's tableau sampler on the circuit with the same losses forced.
    """
    from qec_atom.simulation.full_shot_sampler.tableau_sampler import TableauSampler

    _, point, _ = surface_point
    rng = np.random.default_rng(5)
    events = point.sites.draw(rng, 3.0)
    shot = point.models(events)
    assert shot.meas_lost.sum() >= 2
    n = 6000
    data = TableauSampler(
        point.sites.forced(events), seed=11, convention="flip"
    ).sample_batch(n)
    assert np.array_equal(np.asarray(data.meas_lost[0], bool), shot.meas_lost)
    sampled = np.concatenate([data.det_values, data.obs], axis=1).mean(axis=0)
    text, meas_lost = point.sites.write(events)
    dem = point.detectors.circuit(text, meas_lost).detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    dets, _, _ = dem.compile_sampler(seed=3).sample(n)
    exact = dets.mean(axis=0)
    sigma = np.sqrt(0.25 / n) * np.sqrt(2)
    assert np.abs(sampled - exact).max() < 5 * sigma


def test_lost_data_atom_of_a_classical_code_is_caught(repetition_point):
    """
    A lost data atom of a repetition code randomizes nothing, so the exact
    model has classes ours lacks: the record counts them and the oracle
    entries refuse the shot.
    """
    _, point, _ = repetition_point
    point.anchor()
    m = point.model
    data = np.flatnonzero(m.loc_meas[m.target_loc] >= m.loc_meas.max() - 2)
    caught = None
    for slot in data.tolist():  # the slots heralded by a final data readout
        shot = point.models(losses.LossEvents(np.array([slot]), np.zeros(0, np.int64)))
        rec = point.record(shot, np.random.default_rng(0))
        if rec["n_new"]:
            caught, rec_caught = shot, rec
            assert rec["kl"] == float("inf") and rec["new_mass"] > 0
    assert caught is not None
    shot, rec = caught, rec_caught
    with pytest.raises(AssertionError, match="not ours"):
        oracle.entries(point, shot)
    assert oracle.entries(point, shot, allow_new=True).num_new == rec["n_new"] > 0


def test_gauge_span_reduces_to_one_representative():
    span = gauge.GaugeSpan([0b0110, 0b1100])
    assert span.rank == 2 and 0b1010 in span and 0b0001 not in span
    assert span.reduce(0b0111) == span.reduce(0b0001) == 0b0001
    assert not span.add(0b1010) and span == gauge.GaugeSpan([0b1010, 0b0110])
    merged, in_span = gauge.merge([(0b0111, 0.1), (0b0001, 0.2), (0b0110, 0.3)], span)
    assert merged == {0b0001: pytest.approx(0.1 + 0.2 - 2 * 0.1 * 0.2)}
    assert in_span == pytest.approx(0.3)
    shift = gauge.compare(
        [(1, 0.1), (2, 0.2)], [(1, 0.1), (2, 0.25), (4, 0.3)], gauge.GaugeSpan()
    )
    assert (
        shift.changed == {2: (0.25, 0.2)}
        and shift.vanished == {4: 0.3}
        and not shift.new
    )
