"""Residency of a cascade's decoders under a byte budget (`decoder_eval.pool`)."""

from __future__ import annotations

import pytest
from eval_fakes import FakeDevice, FakeFullShotDecoder, FakeOOM

from decoder_eval.pool import DeviceBudget, Pool


def _fakes(
    device: FakeDevice, footprints: dict[str, int], capacity: int | None = None
) -> dict[str, FakeFullShotDecoder]:
    return {
        name: FakeFullShotDecoder(
            0, 1.0, device=device, footprint=fp, capacity=capacity
        )
        for name, fp in footprints.items()
    }


def _budget(device: FakeDevice, limit: int) -> DeviceBudget:
    return DeviceBudget(device.used_bytes, limit, out_of_memory=(FakeOOM,))


def test_without_a_budget_entries_load_on_first_use_and_stay() -> None:
    # Arrange
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10, "c": 10})
    # Act
    with Pool(fakes, None) as pool:
        colds = [pool.run(name, lambda: name)[1] for name in "abcab"]
        loaded = pool.loaded
    # Assert
    assert colds == [True, True, True, False, False]
    assert loaded == ("c", "a", "b")
    assert all(f.unloads == 1 and not f.loaded for f in fakes.values())


def test_run_returns_the_call_result_and_times_the_load() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 1})
    with Pool(fakes, None) as pool:
        out, cold, seconds = pool.run("a", lambda: 42)
        again = pool.run("a", lambda: 43)
    assert (out, cold) == (42, True) and seconds >= 0.0
    assert again == (43, False, 0.0)


def test_the_least_recently_used_entry_is_unloaded_first() -> None:
    # Arrange: room for two entries of 10
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10, "c": 10})
    # Act
    with Pool(fakes, _budget(device, 25)) as pool:
        for name in "aba":
            pool.run(name, lambda: None)
        pool.run("c", lambda: None)
        after_c = pool.loaded
        pool.run("b", lambda: None)
        after_b = pool.loaded
    # Assert: c's footprint was unknown, so the sweep after its cold launch unloaded
    # b; b's footprint is known, so a was unloaded before b loaded again
    assert after_c == ("a", "c")
    assert after_b == ("c", "b")
    assert device.used == 0


def test_the_pool_learns_each_footprint_from_its_cold_launch() -> None:
    device = FakeDevice(used=3)
    fakes = _fakes(device, {"a": 10, "b": 7})
    with Pool(fakes, _budget(device, 100)) as pool:
        pool.run("a", lambda: None)
        pool.run("b", lambda: None)
        footprints = (pool.footprint("a"), pool.footprint("b"))
    assert footprints == (10, 7)


def test_the_entry_in_use_is_never_unloaded() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10})
    with Pool(fakes, _budget(device, 5)) as pool:
        pool.run("a", lambda: None)
        alone = pool.loaded
        pool.run("b", lambda: None)
        then = pool.loaded
    assert alone == ("a",)
    assert then == ("b",)


def test_an_out_of_memory_load_unloads_another_entry_and_retries() -> None:
    # Arrange: the budget allows everything, the device holds two
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10, "c": 10}, capacity=20)
    # Act
    with Pool(fakes, _budget(device, 1000)) as pool:
        for name in "abc":
            pool.run(name, lambda: None)
        loaded = pool.loaded
    # Assert
    assert loaded == ("b", "c")
    assert fakes["c"].loads == 2


def test_an_out_of_memory_predict_unloads_another_entry_and_retries() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10})
    fakes["b"].oom_on_predict = 1
    with Pool(fakes, _budget(device, 1000)) as pool:
        pool.run("a", lambda: None)
        out, cold, _ = pool.run("b", lambda: fakes["b"].predict(_one_shot()))
        loaded = pool.loaded
    assert loaded == ("b",) and cold
    assert out[0].shape == (1, 3)


def test_out_of_memory_is_raised_again_when_nothing_is_left_to_unload() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10})
    fakes["a"].oom_on_predict = 5
    with pytest.raises(FakeOOM), Pool(fakes, _budget(device, 1000)) as pool:
        pool.run("a", lambda: fakes["a"].predict(_one_shot()))
    assert not fakes["a"].loaded


def test_other_errors_propagate_and_every_entry_is_unloaded() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10, "b": 10})

    def boom() -> None:
        raise KeyError("decoder bug")

    with pytest.raises(KeyError), Pool(fakes, _budget(device, 1000)) as pool:
        pool.run("a", lambda: None)
        pool.run("b", boom)
    assert fakes["a"].unloads == 1 and fakes["b"].unloads == 1
    assert device.used == 0


def test_close_is_idempotent() -> None:
    device = FakeDevice()
    fakes = _fakes(device, {"a": 10})
    pool = Pool(fakes, None)
    pool.run("a", lambda: None)
    pool.close()
    pool.close()
    assert fakes["a"].unloads == 1 and pool.loaded == ()


def _one_shot():  # type: ignore[no-untyped-def]
    from eval_fakes import FakeShots

    return FakeShots(1)[0][0]
