"""
The machine's Gurobi turn: one process at a time solves its IPs.

A Gurobi license allows a limited number of concurrent sessions, so processes
of one machine that solve at once would wait on each other inside
`ip._make_env`. `ip.ip_rescue` takes this turn itself.

A file lock (`QEC_GUROBI_LOCK`, default `~/.qec/gurobi.lock`) queues the
processes; the holder writes its PID into the file, and a waiting process logs a
WARNING naming it. Within one process the turn is re-entrant for its thread and
exclusive between threads.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)

_THREADS = threading.RLock()
_held: dict[str, Any] = {"depth": 0, "fh": None}


def lock_path() -> Path:
    """
    Return the Gurobi lock file: `QEC_GUROBI_LOCK`, default
    `~/.qec/gurobi.lock`.
    """
    return Path(os.environ.get("QEC_GUROBI_LOCK", Path.home() / ".qec" / "gurobi.lock"))


def _take(fh: IO[str], path: Path) -> None:
    """
    Lock `fh` exclusively, saying whom we wait for if another process
    holds it, then write our PID for the next one to name.
    """
    import fcntl

    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        holder = fh.read().strip() or "unknown"
        logger.warning(
            f"[gurobi] waiting for the box's Gurobi turn: {path} is held by "
            f"PID {holder}"
        )
        fcntl.flock(fh, fcntl.LOCK_EX)
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()


@contextlib.contextmanager
def gurobi_turn() -> Iterator[None]:
    """
    Wait for the Gurobi turn and hold it for the `with` block.

    Re-entrant within a thread.

    Yields:
        None, while the turn is held.

    """
    import fcntl

    with _THREADS:
        if _held["depth"] == 0:
            path = lock_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            # "a+", not "w": do not erase the holder's PID before locking
            fh = open(path, "a+", encoding="utf-8")  # noqa: SIM115 # open across yield
            try:
                _take(fh, path)
            except BaseException:
                fh.close()
                raise
            _held["fh"] = fh
        _held["depth"] += 1
        try:
            yield
        finally:
            _held["depth"] -= 1
            if _held["depth"] == 0:
                fh, _held["fh"] = _held["fh"], None
                fh.truncate(0)  # no PID once nobody holds the turn
                fh.flush()
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()


__all__ = ["gurobi_turn", "lock_path"]
