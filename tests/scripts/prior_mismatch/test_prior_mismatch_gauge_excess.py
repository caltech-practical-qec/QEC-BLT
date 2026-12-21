"""Our gauge against the exact one (`scripts.prior_mismatch.gauge_excess`)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import gauge, gauge_excess


def _shots(point, n=6, seed=4):
    rng = np.random.default_rng(seed)
    return [point.models(point.sites.draw(rng, 2.0)) for _ in range(n)]


def test_an_excess_is_counted_and_found_free_on_the_surface_code(surface_point):
    _, point, ctx = surface_point
    for shot in _shots(point):
        e = gauge_excess.excess(shot, ctx.num_detectors)
        exact = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
        assert e.extra == shot.span.rank - exact.rank
        assert 0 <= e.costly <= e.extra


def test_a_direction_the_faults_make_is_costly(surface_point):
    # plant, as one more gauge direction of ours, a fault of the truth: the
    # decoder would then confuse that fault with nothing
    _, point, ctx = surface_point
    shot = next(s for s in _shots(point) if any(p < 0.5 for _, p in s.exact))
    mask = (1 << ctx.num_detectors) - 1
    exact = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
    fault = next(
        sig for sig, p in shot.exact
        if p < gauge.GAUGE_P and sig & mask
        and sig not in shot.span and sig not in exact
    )  # fmt: skip
    span = gauge.GaugeSpan([*shot.span.basis.values(), fault])
    planted = dataclasses.replace(shot, span=span)
    base = gauge_excess.excess(shot, ctx.num_detectors)
    e = gauge_excess.excess(planted, ctx.num_detectors)
    assert e.extra == base.extra + 1 and e.costly == base.costly + 1


def test_a_pure_logical_direction_is_counted():
    n_det = 4
    assert (
        gauge_excess.pure_logical([0b0011, 0b10011], n_det) == 1
    )  # their sum: obs only
    assert gauge_excess.pure_logical([0b0011, 0b0110], n_det) == 0
