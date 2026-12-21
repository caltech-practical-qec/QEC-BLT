"""
`ip_rescue`: concurrent solves return what sequential ones do, and license
sessions are opened, waited for and clamped as the Gurobi license allows.

The objective value, not the correction, is compared: a degenerate minimum may
return different optima of equal weight. Tests that solve take the box's Gurobi
turn (`gurobi_lock`) as every other caller does.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

gurobipy = pytest.importorskip("gurobipy")

from alg_decoder.ip import ip_rescue  # noqa: E402


def _problem(
    F: int = 8, n_c: int = 40, n_v: int = 70, seed: int = 0
) -> tuple[Any, npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """
    A random DEM check matrix (CSR, `n_c` checks on `n_v` mechanisms), the
    detector values of `F` random errors on it, and their flat priors.
    """
    rng = np.random.default_rng(seed)
    H = (rng.random((n_c, n_v)) < 0.06).astype(np.uint8)
    H[H.sum(axis=1) == 0, 0] = 1
    H = sp.csr_matrix(H)
    err = (rng.random((F, n_v)) < 0.04).astype(np.uint8)
    det_values = ((err @ H.toarray().T) % 2).astype(np.uint8)
    pri = np.full((F, n_v), 5e-3)
    return H, det_values, pri


def _weights(pri: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.log((1.0 - pri) / pri)


def test_concurrent_matches_sequential() -> None:
    """Scheduling does not move the optimum."""
    H, det_values, pri = _problem()
    seq, ok_s = ip_rescue(
        H,
        det_values,
        pri,
        sessions=1,
        threads=4,
        concurrency=1,
        time_limit=60,
        progress_every=10**9,
    )
    par, ok_p = ip_rescue(H, det_values, pri, time_limit=60, progress_every=10**9)
    assert ok_s.all() and ok_p.all()
    w = _weights(pri)
    np.testing.assert_allclose((seq * w).sum(1), (par * w).sum(1), rtol=1e-9)


def test_result_satisfies_the_detector_values() -> None:
    """An IP answer that does not reproduce the detector values is not a decode."""
    H, det_values, pri = _problem(seed=2)
    corr, ok = ip_rescue(H, det_values, pri, time_limit=60, progress_every=10**9)
    assert ok.all()
    np.testing.assert_array_equal((corr @ H.toarray().T) % 2, det_values)


def test_the_objective_is_the_priors_llr_weight() -> None:
    """
    The solve minimises the sum of `log((1 - p) / p)` over the mechanisms it
    takes, with `p` the stage's priors (`ip_priors` of the channel LLRs): one
    unlikely mechanism loses to two likely ones, and the other way round.
    """
    from alg_decoder.loss.masking import ip_priors

    H = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8))
    det_values = np.ones((2, 2), dtype=np.uint8)
    p = np.array([[0.1, 0.4, 0.4], [0.4, 0.1, 0.1]])
    pri = ip_priors(np.log((1.0 - p) / p))
    corr, ok = ip_rescue(H, det_values, pri, time_limit=30, progress_every=10**9)
    assert ok.all()
    np.testing.assert_array_equal(corr, [[0, 1, 1], [1, 0, 0]])


def test_a_warm_start_is_the_incumbent_of_a_solve_stopped_at_once() -> None:
    """
    A hint is the solve's MIP start: under a work limit too small to search,
    a solve with no start finds nothing, and one started from a correction
    consistent with the detector values returns that correction.
    """
    rng = np.random.default_rng(0)
    H = (rng.random((40, 70)) < 0.06).astype(np.uint8)
    H[H.sum(axis=1) == 0, 0] = 1
    err = (rng.random((4, 70)) < 0.2).astype(np.uint8)
    det_values = ((err @ H.T) % 2).astype(np.uint8)
    pri = np.full(err.shape, 5e-3)
    kw: dict[str, Any] = dict(
        time_limit=30,
        threads=1,
        sessions=1,
        concurrency=1,
        work_limit=1e-6,
        progress_every=10**9,
    )
    _, ok_cold = ip_rescue(sp.csr_matrix(H), det_values, pri, **kw)
    warm, ok_warm = ip_rescue(sp.csr_matrix(H), det_values, pri, hints=list(err), **kw)
    assert not ok_cold.any() and ok_warm.all()
    np.testing.assert_array_equal(warm, err)


@pytest.mark.parametrize(
    "ncpu,F,threads,sessions,concurrency,want",
    [
        (4096, 1000, 1, 2, None, 200),  # the license ceiling, 2 x (100 // 1)
        (4096, 1000, 2, 2, None, 100),
        (4096, 1000, 4, 2, None, 50),
        (4096, 1000, 4, 1, None, 25),
        (4096, 1000, 1, 2, 500, 200),  # an explicit concurrency is clamped too
        (16, 1000, 4, 1, None, 3),  # the default: (cores - 4) // threads
        (4, 1000, 4, 2, None, 2),  # never fewer solves than sessions
        (4096, 3, 1, 2, None, 3),  # never more solves than shots
    ],
)
def test_concurrency_respects_the_license_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    ncpu: int,
    F: int,
    threads: int,
    sessions: int,
    concurrency: int | None,
    want: int,
) -> None:
    """
    Concurrency is clamped to the WLS license (2 sessions x 100 threads each);
    the default leaves 4 cores free, and the count stays between the sessions
    and the shots.
    """
    import concurrent.futures
    import os

    import alg_decoder.ip as ip

    class _Env:
        def dispose(self) -> None:
            pass

    workers: list[int] = []

    class _Pool:
        def __init__(self, max_workers: int) -> None:
            workers.append(max_workers)

        def __enter__(self) -> _Pool:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def map(self, fn: Any, it: Any) -> list[Any]:
            return []

    monkeypatch.setattr(os, "cpu_count", lambda: ncpu)
    monkeypatch.setattr(ip, "_make_env", lambda t: _Env())
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _Pool)
    H, det_values, pri = _problem(F=F)
    ip_rescue(
        H,
        det_values,
        pri,
        threads=threads,
        sessions=sessions,
        concurrency=concurrency,
        progress_every=10**9,
    )
    assert workers == [want]


def test_never_fewer_solvers_than_sessions() -> None:
    """A concurrency below `sessions` would leave a licensed session idle."""
    H, det_values, pri = _problem(F=4)
    corr, ok = ip_rescue(
        H, det_values, pri, sessions=2, threads=64, time_limit=30, progress_every=10**9
    )
    assert ok.all()


def test_single_shot_still_works() -> None:
    """F=1 exercises the clamps (sessions, concurrency both bounded by F)."""
    H, det_values, pri = _problem(F=1)
    corr, ok = ip_rescue(H, det_values, pri, time_limit=30, progress_every=10**9)
    assert ok.all()
    np.testing.assert_array_equal((corr @ H.toarray().T) % 2, det_values)


class _Clock:
    """A clock that only `sleep` moves, in place of `alg_decoder.ip`'s `time`."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _envs(monkeypatch: pytest.MonkeyPatch, errors: list[str]) -> dict[str, int]:
    """
    Make `gurobipy.Env` start with `errors` in turn, the last one for ever (an
    empty string starts), on a clock only `sleep` moves; returns the start count.
    """
    import gurobipy as gp

    import alg_decoder.ip as ip

    calls = {"n": 0}

    class _Env:
        def setParam(self, *a: object) -> None:
            pass

        def start(self) -> None:
            message = errors[min(calls["n"], len(errors) - 1)]
            calls["n"] += 1
            if message:
                raise gp.GurobiError(10030, message)

    monkeypatch.setattr(gp, "Env", lambda empty=True: _Env())
    monkeypatch.setattr(ip, "time", _Clock())
    return calls


BUSY = "Too many sessions, 2 active sessions for a baseline of 2"


def test_a_held_session_is_waited_for_until_it_frees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Every session held by other containers is transient: the call waits with a
    jittered pause between attempts and takes the session once one frees, however
    many attempts that takes.
    """
    import alg_decoder.ip as ip

    # Arrange
    calls = _envs(monkeypatch, [BUSY] * 40 + [""])
    # Act
    ip._make_env(threads=1, retry_s=(10.0, 30.0))
    # Assert
    assert calls["n"] == 41
    sleeps = ip.time.sleeps  # type: ignore[attr-defined]
    assert len(sleeps) == 40 and all(10.0 <= s <= 30.0 for s in sleeps)
    assert len(set(sleeps)) > 1, "the pauses carry jitter"


def test_a_session_never_freed_raises_at_the_bound_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import alg_decoder.ip as ip

    # Arrange
    _envs(monkeypatch, [BUSY])
    # Act, Assert
    with pytest.raises(RuntimeError, match="7200 s.*Too many sessions"):
        ip._make_env(threads=1)
    assert ip.time.now >= ip.SESSION_WAIT_S  # type: ignore[attr-defined]


def test_another_start_failure_is_retried_for_minutes_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A failure that names no held session (the license server unreachable, a bad
    license) is not waited out for hours with a GPU idle.
    """
    import alg_decoder.ip as ip

    # Arrange
    _envs(monkeypatch, ["Failed to connect to the license server"])
    # Act, Assert
    with pytest.raises(RuntimeError, match="300 s.*Failed to connect"):
        ip._make_env(threads=1)
    assert ip.START_WAIT_S <= ip.time.now < ip.SESSION_WAIT_S  # type: ignore[attr-defined]


def test_an_expired_license_raises_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expiry is not transient: retrying would only delay the error."""
    import gurobipy as gp

    import alg_decoder.ip as ip

    # Arrange
    calls = _envs(monkeypatch, ["License 1234567 has expired"])
    # Act, Assert
    with pytest.raises(gp.GurobiError, match="expired"):
        ip._make_env(threads=1)
    assert calls["n"] == 1, "expiry must not be retried"


@pytest.mark.parametrize("sessions", [1, 2])
def test_a_rescue_opens_as_many_sessions_as_asked(
    monkeypatch: pytest.MonkeyPatch, sessions: int
) -> None:
    """
    One session a call is what lets a container wait for the license without
    holding a part of it (`_make_env`).
    """
    import alg_decoder.ip as ip

    # Arrange
    H, det_values, pri = _problem(F=4)
    opened: list[int] = []
    real = ip._make_env

    def spy(threads: int) -> Any:
        opened.append(threads)
        return real(threads)

    monkeypatch.setattr(ip, "_make_env", spy)
    # Act
    _, ok = ip_rescue(
        H, det_values, pri, sessions=sessions, time_limit=30, progress_every=10**9
    )
    # Assert
    assert ok.all() and len(opened) == sessions
