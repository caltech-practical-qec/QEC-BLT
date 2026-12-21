"""Readout gauge fixing: loading a file, the rule, the crossing, the RAW baseline."""

from __future__ import annotations

import numpy as np
import pytest
from ml_fixtures import multi_level_fixing, save_fixing, walk_fixing

torch = pytest.importorskip("torch")

from ml_decoder.gauge_fixing import (  # noqa: E402
    DeviceGaugeFixing,
    ReadoutGaugeFixing,
)


def _unit_fixing(tmp_path, **changes):
    # A unit of 4 detectors and 2 measurements. Measurement 0's direction is
    # {0, 2 | next unit's 1}; measurement 1's is {2, 3}, flipped at its pivot by the
    # first, so it sits one level later.
    arrays = {
        "kind": "window",
        "num_detectors": 4,
        "num_measurements": 2,
        "span": 1,
        "measurement": [0, 1],
        "pivot": [0, 2],
        "other_indptr": [0, 2, 3],
        "other_unit": [0, 1, 0],
        "other_flat": [2, 1, 3],
        "level_indptr": [0, 1, 2],
        "det_baseline": [False, False, True, False],
        **changes,
    }
    return ReadoutGaugeFixing.load(save_fixing(tmp_path / "fixing.npz", arrays))


def _chain_fixing(path, n_checks, n_rounds):
    # The shape of the shipped window fixings: every detector is the pivot of one
    # direction, whose one other detector is the same check a round later, in the
    # next unit from the last round. One level per round.
    n_det = n_checks * n_rounds
    pivot = np.arange(n_det)
    arrays = {
        "kind": "window",
        "num_detectors": n_det,
        "num_measurements": n_det + 3,
        "span": 1,
        "measurement": np.random.default_rng(0).permutation(n_det + 3)[:n_det],
        "pivot": pivot,
        "other_indptr": np.arange(n_det + 1),
        "other_unit": (pivot + n_checks) // n_det,
        "other_flat": (pivot + n_checks) % n_det,
        "level_indptr": np.arange(0, n_det + 1, n_checks),
        "det_baseline": np.arange(n_det) % 3 == 0,
    }
    return ReadoutGaugeFixing.load(save_fixing(path, arrays))


def _fix(fixing, det, lost, commit_units=1, raw=False):
    det, lost = np.asarray(det, dtype=bool), np.asarray(lost, dtype=bool)
    units = det.shape[1] // fixing.num_detectors
    gauge = DeviceGaugeFixing(fixing, units, commit_units)
    fixed, crossing = gauge(torch.from_numpy(det), torch.from_numpy(lost), raw)
    return fixed.numpy(), crossing.numpy()


def test_a_lost_measurement_zeroes_its_pivot_and_carries_its_direction(tmp_path):
    fixing = _unit_fixing(tmp_path)

    fixed, _ = _fix(fixing, [[1, 0, 0, 0, 0, 0, 0, 0]], [[1, 0, 0, 0]])

    assert fixed.astype(int).tolist() == [[0, 0, 1, 0, 0, 1, 0, 0]]


def test_a_later_level_reads_the_pivot_an_earlier_level_wrote(tmp_path):
    fixing = _unit_fixing(tmp_path)

    fixed, _ = _fix(fixing, [[1, 0, 0, 0, 0, 0, 0, 0]], [[1, 1, 0, 0]])

    assert fixed.astype(int).tolist() == [[0, 0, 0, 1, 0, 1, 0, 0]]


def test_the_result_does_not_depend_on_the_coin(tmp_path):
    fixing = _unit_fixing(tmp_path)
    rng = np.random.default_rng(0)
    det = rng.random((64, 8)) < 0.5
    lost = rng.random((64, 4)) < 0.5
    coin = np.zeros(8, dtype=bool)
    coin[[0, 2, 5]] = True

    flipped = det ^ (lost[:, [0]] & coin)

    assert np.array_equal(_fix(fixing, det, lost)[0], _fix(fixing, flipped, lost)[0])


def test_a_raw_pivot_fires_against_its_baseline(tmp_path):
    fixing = _unit_fixing(tmp_path)
    rng = np.random.default_rng(1)
    flip = rng.random((32, 8)) < 0.5
    lost = rng.random((32, 4)) < 0.5
    baseline = np.tile(fixing.det_baseline, 2)

    raw, _ = _fix(fixing, flip ^ baseline, lost, raw=True)

    assert np.array_equal(raw ^ baseline, _fix(fixing, flip, lost)[0])


def test_the_crossing_is_what_the_commit_region_puts_past_it(tmp_path):
    fixing = _unit_fixing(tmp_path)

    _, crossing = _fix(fixing, [[1, 0, 0, 0, 0, 0, 0, 0]], [[1, 0, 1, 0]])

    assert crossing.dtype == np.bool_
    assert crossing.astype(int).tolist() == [[0, 1, 0, 0]]


def test_a_shot_without_loss_is_returned_unchanged(tmp_path):
    fixing = _chain_fixing(tmp_path / "fixing.npz", n_checks=3, n_rounds=4)
    det = np.random.default_rng(0).random((8, 2 * fixing.num_detectors)) < 0.5
    lost = np.zeros((8, 2 * fixing.num_measurements), dtype=bool)

    fixed, crossing = _fix(fixing, det, lost, raw=True)

    assert np.array_equal(fixed, det)
    assert crossing.shape == (8, fixing.num_detectors) and not crossing.any()


@pytest.mark.parametrize("raw", [False, True], ids=["flip", "raw"])
@pytest.mark.parametrize("span", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_the_fixing_and_the_crossing_are_those_of_the_walk(tmp_path, seed, span, raw):
    rng = np.random.default_rng([seed, span, int(raw)])
    fixing = multi_level_fixing(tmp_path / "fixing.npz", rng, span)
    n_det, n_meas = fixing.num_detectors, fixing.num_measurements

    for units in (1, 2, 3, 5, 7):
        for commit in range(1, units + 1):
            det = rng.random((48, units * n_det)) < 0.5
            lost = rng.random((48, units * n_meas)) < 0.6

            fixed, crossing = _fix(fixing, det, lost, commit, raw)

            expected = walk_fixing(fixing, det, lost, commit, raw)
            assert np.array_equal(fixed, expected[0])
            assert np.array_equal(crossing, expected[1])


@pytest.mark.parametrize("raw", [False, True], ids=["flip", "raw"])
@pytest.mark.parametrize("loss_rate", [0.05, 0.5, 1.0])
def test_a_chain_through_every_round_of_the_window_is_followed(
    tmp_path, loss_rate, raw
):
    fixing = _chain_fixing(tmp_path / "fixing.npz", n_checks=3, n_rounds=4)
    rng = np.random.default_rng(int(loss_rate * 100))
    det = rng.random((64, 6 * fixing.num_detectors)) < 0.5
    lost = rng.random((64, 6 * fixing.num_measurements)) < loss_rate

    fixed, crossing = _fix(fixing, det, lost, 3, raw)

    expected = walk_fixing(fixing, det, lost, 3, raw)
    assert expected[1].any()
    assert np.array_equal(fixed, expected[0])
    assert np.array_equal(crossing, expected[1])


def test_chains_are_followed_in_doubling_rounds(tmp_path):
    chain = _chain_fixing(tmp_path / "chain.npz", n_checks=3, n_rounds=4)

    # 6 units of 4 rounds chain 24 directions, which 5 doublings span.
    assert DeviceGaugeFixing(chain, 6, 3).rounds == 5
    assert DeviceGaugeFixing(chain, 1, 1).rounds == 2


def test_a_full_shot_fixing_takes_exactly_one_unit(tmp_path):
    fixing = _unit_fixing(
        tmp_path, kind="full_shot", span=0, other_unit=[0, 0, 0], other_flat=[2, 1, 3]
    )

    fixed, crossing = _fix(fixing, [[1, 0, 0, 0]], [[1, 0]])

    assert fixed.astype(int).tolist() == [[0, 1, 1, 0]]
    assert crossing.shape == (1, 0)
    with pytest.raises(ValueError, match="full-shot"):
        DeviceGaugeFixing(fixing, 2, 1)


def test_more_commit_units_than_the_window_are_refused(tmp_path):
    fixing = _unit_fixing(tmp_path)

    with pytest.raises(ValueError, match="fewer"):
        DeviceGaugeFixing(fixing, 2, 3)


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "stream"},
        {"pivot": [0, 4]},
        {"level_indptr": [0, 1]},
        {"det_baseline": [False]},
        {"kind": "full_shot"},
        {"other_unit": [0, -1, 0]},
        {"other_flat": [2, 4, 3]},
        {"other_flat": [2, -1, 3]},
    ],
)
def test_inconsistent_files_are_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        _unit_fixing(tmp_path, **changes)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReadoutGaugeFixing.load(tmp_path / "absent.npz")
