"""The weight statistic, the design's bins, rounds and stopping rule."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import stim

pytest.importorskip("numba")

from scripts.shot_weight import weight


def test_bins_and_rates() -> None:
    assert weight.bins() == list(range(20, 100, 5))
    # a bin's rate is the fit's value at the bin's center
    assert weight.rate(50) == pytest.approx(0.003231172386997527, rel=1e-12)
    assert weight.rate(20) < weight.rate(95)
    assert weight.tag("Z", 60) == "gross144_z_r12_standard_dep0.00386383"


def test_intervals() -> None:
    low, high = weight.binomial_interval(0, 100)
    assert low == 0.0 and 0.03 < high < 0.04
    assert weight.binomial_interval(100, 100)[1] == 1.0
    low, high = weight.negative_binomial_interval(5, 1000)
    assert 0 < low < 5 / 1000 < high
    # a bin stopped by its failures takes the negative-binomial interval
    assert weight.interval(5, 1000, "failures") == (low, high)
    assert weight.interval(5, 1000, "shots") == weight.binomial_interval(5, 1000)
    assert weight.interval(0, 1000, "failures") == weight.binomial_interval(0, 1000)


def _move_set(class_of: list[int], generators: list[list[int]]) -> SimpleNamespace:
    return SimpleNamespace(
        class_of=np.array(class_of),
        num_classes=max(class_of) + 1,
        generators=np.array(generators, dtype=np.int64).reshape(-1, 3),
    )


def test_guard_passes_moves_that_keep_the_observables() -> None:
    # mechanisms 0 and 1 share their detectors and their observable (one class);
    # classes {0, 1, 2}: detectors cancel and so do the observables (L0 twice)
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 L0
        error(0.1) D0 L0
        error(0.1) D1 L0
        error(0.1) D0 D1
    """)
    weight.check_moves_keep_observables(dem, _move_set([0, 0, 1, 2], [[0, 1, 2]]))


def test_guard_refuses_a_generator_that_flips_an_observable() -> None:
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.1) D1
        error(0.1) D0 D1 L0
    """)
    with pytest.raises(ValueError, match="1 of 1 generators flip an observable"):
        weight.check_moves_keep_observables(dem, _move_set([0, 1, 2], [[0, 1, 2]]))


def test_guard_refuses_a_class_that_mixes_observables() -> None:
    dem = stim.DetectorErrorModel("""
        error(0.1) D0
        error(0.1) D0 L0
    """)
    with pytest.raises(ValueError, match="1 of 1 classes mix observable flips"):
        weight.check_moves_keep_observables(dem, _move_set([0, 0], []))


def test_guard_refuses_another_dems_move_set() -> None:
    dem = stim.DetectorErrorModel("error(0.1) D0")
    with pytest.raises(ValueError, match="2 mechanisms, the DEM 1"):
        weight.check_moves_keep_observables(dem, _move_set([0, 1], []))


def _surface_dem() -> stim.DetectorErrorModel:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
    )
    return weight.noisy_dem(circuit)


def test_greedy_weight_explains_the_detectors_with_no_more_mechanisms() -> None:
    dem = _surface_dem()
    check = weight.dem_check_matrix(dem)
    assert check.shape == (dem.num_detectors, dem.num_errors)
    assert len(weight.dem_probabilities(dem)) == dem.num_errors
    move_set = weight.build_move_set(check)
    weight.check_moves_keep_observables(dem, move_set)
    det, _, err = dem.compile_sampler(seed=3).sample(400, return_errors=True)
    w, moves, sweeps = weight.greedy_weight(move_set, err, det)
    drawn = np.asarray(err, bool).sum(1)
    # the search starts from the drawn mechanisms and only ever lowers the count
    assert (w <= drawn).all() and (w < drawn).any()
    assert (w[drawn == 0] == 0).all()
    assert (moves[w < drawn] > 0).all()
    assert (sweeps >= 1).all()
    # a shot with one mechanism is already minimal
    assert (w[drawn == 1] == 1).all()
    # detectors that are not the drawn mechanisms' are refused
    with pytest.raises(RuntimeError, match="changed the detector values"):
        weight.greedy_weight(move_set, err, ~np.asarray(det, bool))


def test_round_order() -> None:
    # 3 rounds of 2 weights, stacked weight by weight: rows 0-2 and 3-5
    assert weight.round_order(3, 2).tolist() == [0, 3, 1, 4, 2, 5]


def test_round_ranges() -> None:
    assert weight.round_ranges(400, 2000, None) == [(400, 2000)]
    assert weight.round_ranges(0, 5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert weight.round_ranges(2, 4, 8) == [(2, 4)]
    for bad in ((3, 3, None), (-1, 3, None), (0, 3, 0)):
        with pytest.raises(ValueError):
            weight.round_ranges(*bad)


class _Sampler:
    """Chunks of shots whose weight is their number of fired mechanisms."""

    def __init__(self, chunks: list[list[int]]) -> None:
        self.chunks = list(chunks)
        self.next_id = 0

    def sample(self, shots: int, return_errors: bool):
        ws = self.chunks.pop(0)
        assert shots == len(ws) and return_errors
        err = np.zeros((shots, 32), dtype=bool)
        det = np.zeros((shots, 8), dtype=bool)
        for i, w in enumerate(ws):
            err[i, :w] = True
            # the shot's draw number, in binary: tells shots of one weight apart
            det[i] = [(self.next_id >> b) & 1 for b in range(8)]
            self.next_id += 1
        return det, det[:, :2].copy(), err


class _Dem:
    def __init__(self, chunks: list[list[int]]) -> None:
        self.chunks = chunks

    def compile_sampler(self, seed: int) -> _Sampler:
        return _Sampler(self.chunks)


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """A small design: bins of 2, chunks of 6, two draws; weight = fired count."""
    monkeypatch.setattr(weight, "BIN", 2)
    monkeypatch.setattr(weight, "CHUNK_SHOTS", 6)
    monkeypatch.setattr(weight, "MAX_DRAWS", 2)
    monkeypatch.setattr(weight, "MIN_SHOTS", 8)
    monkeypatch.setattr(weight, "MIN_FAILURES", 3)
    monkeypatch.setattr(
        weight, "greedy_weight", lambda move_set, err, det: (err.sum(1), None, None)
    )


def _ids(det: np.ndarray) -> list[int]:
    return (det.astype(int) @ (1 << np.arange(8))).tolist()


def test_draw_rounds_takes_each_weights_shots_in_draw_order(small: None) -> None:
    # bin 12: weights 12 and 13; other weights are skipped
    chunks = [[12, 13, 11, 13, 12, 12], [13, 12, 14, 13, 12, 13]]
    r = weight.draw_rounds(_Dem(chunks), None, 12, seed=1, rounds=3)
    assert r.weight.tolist() == [12, 13, 12, 13, 12, 13]
    # draw numbers of weight 12: 0, 4, 5; of weight 13: 1, 3, 6
    assert _ids(r.det) == [0, 1, 4, 3, 5, 6]
    assert r.draws == 2
    assert r.drawn.tolist() == r.weight.tolist()
    assert np.asarray(r.pauli.sum(1)).ravel().tolist() == r.weight.tolist()
    assert (r.obs == r.det[:, :2]).all()
    # fewer rounds are a prefix: a round does not depend on how many are drawn
    r2 = weight.draw_rounds(_Dem(chunks), None, 12, seed=1, rounds=2)
    assert r2.draws == 1
    assert _ids(r2.det) == _ids(r.det)[:4]


def test_draw_rounds_stops_at_the_draw_limit(small: None) -> None:
    chunks = [[12, 13, 11, 11, 11, 11], [12, 11, 11, 11, 11, 11]]
    with pytest.raises(RuntimeError, match="1 of 2 rounds after 2 draws"):
        weight.draw_rounds(_Dem(chunks), None, 12, seed=1, rounds=2)


def test_stop_rounds(small: None) -> None:
    # the rule here: at least 4 rounds of 2 (8 shots) and at least 3 failures
    f = np.zeros(8, dtype=bool)
    assert weight.stop_rounds(f[:6]) == (3, None)  # under the shots
    assert weight.stop_rounds(f) == (4, None)  # the shots, no failure yet
    f[[0, 3, 4, 5]] = True  # the 3rd failure in round 3: still runs to 8 shots
    assert weight.stop_rounds(f[:6]) == (3, None)
    assert weight.stop_rounds(f) == (4, "shots")
    g = np.zeros(12, dtype=bool)
    g[[5, 9, 10]] = True  # 1 failure at 8 shots: on to the round of the 3rd
    assert weight.stop_rounds(g) == (6, "failures")
    assert weight.stop_rounds(g[:10]) == (5, None)
    # rows after the stop are not counted
    h = np.concatenate([g, np.ones(4, dtype=bool)])
    assert weight.stop_rounds(h) == (6, "failures")
