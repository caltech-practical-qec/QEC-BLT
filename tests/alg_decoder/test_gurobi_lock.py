"""`alg_decoder.gurobi_lock`: the box's Gurobi turn, and `ip_rescue` holding it."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

#: this checkout's packages
SRC = Path(__file__).resolve().parents[2] / "src"
_PROBE = (
    "import fcntl, sys\n"
    "fh = open(sys.argv[1], 'w')\n"
    "try:\n"
    "    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB); print('free')\n"
    "except BlockingIOError:\n"
    "    print('held')\n"
)


def _other(lock: Path) -> str:
    """What another process sees of the lock file."""
    return subprocess.run(
        [sys.executable, "-c", _PROBE, str(lock)], capture_output=True, text=True
    ).stdout.strip()


def test_the_turn_is_one_process_at_a_time_and_reentrant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from alg_decoder.gurobi_lock import gurobi_turn

    lock = tmp_path / "g.lock"
    monkeypatch.setenv("QEC_GUROBI_LOCK", str(lock))
    with gurobi_turn():
        assert _other(lock) == "held"
        with gurobi_turn():  # the same thread again: no self-deadlock
            assert _other(lock) == "held"
        assert _other(lock) == "held"  # the outer turn still holds it
    assert _other(lock) == "free"
    with gurobi_turn():  # re-taken after release
        assert _other(lock) == "held"


def test_two_threads_of_one_process_take_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two threads solving at once would open four sessions."""
    from alg_decoder.gurobi_lock import gurobi_turn

    monkeypatch.setenv("QEC_GUROBI_LOCK", str(tmp_path / "g.lock"))
    inside, overlap = [0], [False]

    def work() -> None:
        with gurobi_turn():
            inside[0] += 1
            overlap[0] |= inside[0] > 1
            time.sleep(0.05)
            inside[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not overlap[0]


_HOLDER = (
    "import sys\n"
    "from alg_decoder.gurobi_lock import gurobi_turn\n"
    "with gurobi_turn():\n"
    "    print('held', flush=True)\n"
    "    sys.stdin.readline()\n"
)


def test_a_waiting_process_names_the_holder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    The holder's PID is in the lock file, and a process queueing behind it
    says whom it waits for (a warning of the module's logger): a silent wait
    on another process's IP reads as a hang.
    """
    import os

    from alg_decoder.gurobi_lock import gurobi_turn

    caplog.set_level(logging.WARNING, logger="alg_decoder.gurobi_lock")
    lock = tmp_path / "g.lock"
    monkeypatch.setenv("QEC_GUROBI_LOCK", str(lock))
    # the holder imports this checkout's package, installed or not (pytest's
    # `pythonpath` reaches this process only)
    path = os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "QEC_GUROBI_LOCK": str(lock), "PYTHONPATH": path},
    )
    assert holder.stdout is not None and holder.stdin is not None
    try:
        assert holder.stdout.readline().strip() == "held"
        assert lock.read_text().strip() == str(holder.pid)
        inside: list[str] = []

        def take() -> None:
            with gurobi_turn():
                inside.append(lock.read_text().strip())

        t = threading.Thread(target=take)
        t.start()
        said = ""
        for _ in range(250):
            said = caplog.text
            if "waiting" in said:
                break
            time.sleep(0.02)
        assert f"held by PID {holder.pid}" in said and not inside
        holder.stdin.write("\n")
        holder.stdin.flush()
        t.join(10)
    finally:
        holder.kill()
        holder.wait()
    assert inside == [str(os.getpid())]
    assert lock.read_text() == ""  # released: no holder named


def test_ip_rescue_solves_inside_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Every caller (an `ip` stage, or any other process that calls `ip_rescue`)
    queues for the license because `ip_rescue` takes the turn itself.
    """
    from alg_decoder import gurobi_lock, ip

    events: list[str] = []

    class Turn:
        def __enter__(self) -> None:
            events.append("in")

        def __exit__(self, *a: object) -> None:
            events.append("out")

    class Env:
        def dispose(self) -> None:
            events.append("dispose")

    def solve_one(
        env: Env,
        H: npt.NDArray[np.uint8],
        k_ub: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        det_values: npt.NDArray[np.uint8],
        time_limit: float,
        **kw: Any,
    ) -> tuple[npt.NDArray[np.uint8], bool, bool]:
        events.append("solve")
        return np.zeros(H.shape[1], np.uint8), True, False

    monkeypatch.setattr(gurobi_lock, "gurobi_turn", Turn)

    def make_env(threads: int) -> Env:
        events.append("env")
        return Env()

    monkeypatch.setattr(ip, "_make_env", make_env)
    monkeypatch.setattr(ip, "_solve_one", solve_one)
    H = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    corr, ok, opt = ip.ip_rescue(
        H,
        np.zeros((2, 2), np.uint8),
        np.full((2, 3), 0.01),
        sessions=1,
        concurrency=1,
        return_optimal=True,
    )
    assert events == ["in", "env", "solve", "solve", "dispose", "out"]
    assert ok.all() and not opt.any()


def test_a_failed_take_closes_the_lock_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from alg_decoder import gurobi_lock

    monkeypatch.setenv("QEC_GUROBI_LOCK", str(tmp_path / "g.lock"))
    opened: list[Any] = []

    def failing_take(fh: Any, path: Path) -> None:
        opened.append(fh)
        raise OSError("no lock")

    monkeypatch.setattr(gurobi_lock, "_take", failing_take)
    with pytest.raises(OSError, match="no lock"), gurobi_lock.gurobi_turn():
        pass
    assert opened and opened[0].closed
    assert gurobi_lock._held == {"depth": 0, "fh": None}
