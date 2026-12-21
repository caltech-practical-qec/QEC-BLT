"""
Resource profile of a job: a sampler thread beside it, one JSON file when it ends.

A probe is a callable that returns `{column: value}`; column names carry their unit
(`gpu_util_pct`, `proc_rss_mib`). A probe that raises is logged and dropped, and the
file records it: profiling never fails the job. The torch and cupy counters come
from `deploy.build.framework_memory_probe`. `merge` writes `resources_summary.json`
over the ranks' files.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import psutil

__all__ = [
    "CPU_COLUMNS",
    "SUMMARY",
    "Probe",
    "ResourceSampler",
    "cpu_probe",
    "default_probes",
    "gpu_names",
    "merge",
    "parse_apps_query",
    "parse_gpu_query",
    "resources_name",
]

log = logging.getLogger(__name__)

Probe = Callable[[], Mapping[str, float]]
#: one row of samples: column -> value
Row = dict[str, float]

SUMMARY = "resources_summary.json"
THREAD_NAME = "resource-sampler"
NVIDIA_SMI = "nvidia-smi"
NA = "[N/A]"
MIB = 2**20
PERCENTILE = 95
DIGITS = 4
SMI_TIMEOUT_S = 10.0
#: the `--query-gpu` fields after `index`, and their columns' suffixes
GPU_FIELDS = (
    ("utilization.gpu", "util_pct"),
    ("memory.used", "mem_used_mib"),
    ("memory.total", "mem_total_mib"),
    ("power.draw", "power_w"),
    ("temperature.gpu", "temp_c"),
)
CPU_COLUMNS = (
    "proc_cpu_pct",
    "host_cpu_pct",
    "proc_rss_mib",
    "proc_threads",
    "host_load_1m",
)


def resources_name(rank: int, world: int) -> str:
    """The file name of a rank's resource profile."""
    return f"resources_{rank:04d}_of_{world:04d}.json"


def _write_atomic(path: Path, record: Mapping[str, object]) -> None:
    """Write `record` as JSON via a temporary file and a rename; log a failure."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as error:
        tmp.unlink(missing_ok=True)
        log.error("resource profile %s not written: %s", path, error)


def _number(text: str) -> float | None:
    text = text.strip()
    if not text or text == NA:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_gpu_query(text: str) -> Row:
    """
    Parse `nvidia-smi --query-gpu=index,<GPU_FIELDS>` CSV output into columns.

    Columns are `gpu_<suffix>` for one device, `gpu<index>_<suffix>` for several. An
    `[N/A]` field gives no column.
    """
    lines = [line.split(",") for line in text.splitlines() if line.strip()]
    row: Row = {}
    for parts in lines:
        prefix = "gpu" if len(lines) == 1 else f"gpu{parts[0].strip()}"
        for (_, suffix), field in zip(GPU_FIELDS, parts[1:], strict=False):
            value = _number(field)
            if value is not None:
                row[f"{prefix}_{suffix}"] = value
    return row


def parse_apps_query(text: str, pid: int) -> Row:
    """
    Parse `proc_gpu_mem_mib` of `pid` from `nvidia-smi --query-compute-apps` output.

    Summed over devices; no column when the pid is absent (a container that hides
    host pids).
    """
    used = [
        _number(mem)
        for line in text.splitlines()
        if line.count(",") == 1
        for owner, mem in [line.split(",")]
        if _number(owner) == pid
    ]
    known = [u for u in used if u is not None]
    return {"proc_gpu_mem_mib": float(sum(known))} if known else {}


def _visible() -> str | None:
    """`CUDA_VISIBLE_DEVICES` as given, or None when unset."""
    return os.environ.get("CUDA_VISIBLE_DEVICES")


def _smi(query: str) -> str:
    """`nvidia-smi --<query> --format=csv,noheader,nounits` on the visible devices."""
    command = [NVIDIA_SMI, f"--{query}", "--format=csv,noheader,nounits"]
    visible = _visible()
    if visible is not None:
        command += ["-i", visible]
    done = subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=SMI_TIMEOUT_S
    )
    return done.stdout


def _has_gpus() -> bool:
    """Whether `nvidia-smi` exists and a device is visible; logs when it does not."""
    if shutil.which(NVIDIA_SMI) is None:
        log.warning("no %s on this host: no GPU columns", NVIDIA_SMI)
        return False
    return _visible() not in ("", "-1")


def gpu_names() -> list[str]:
    """The visible GPUs' names, or [] without `nvidia-smi` or when the query fails."""
    if shutil.which(NVIDIA_SMI) is None or _visible() in ("", "-1"):
        return []
    try:
        return [n.strip() for n in _smi("query-gpu=name").splitlines() if n.strip()]
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("no GPU names: %s", error)
        return []


def cpu_probe() -> Probe:
    """A probe of the CPU and memory of this process and the host (`CPU_COLUMNS`)."""
    proc = psutil.Process()
    proc.cpu_percent(None)
    psutil.cpu_percent(None)

    def cpu() -> Row:
        return {
            "proc_cpu_pct": float(proc.cpu_percent(None)),
            "host_cpu_pct": float(psutil.cpu_percent(None)),
            "proc_rss_mib": proc.memory_info().rss / MIB,
            "proc_threads": float(proc.num_threads()),
            "host_load_1m": float(os.getloadavg()[0]),
        }

    return cpu


def default_probes() -> dict[str, Probe]:
    """The shipped probes: `gpu` and `proc_gpu` when a GPU is visible, and `cpu`."""
    probes: dict[str, Probe] = {}
    if _has_gpus():
        fields = ",".join(["index", *(f for f, _ in GPU_FIELDS)])
        pid = os.getpid()
        probes["gpu"] = lambda: parse_gpu_query(_smi(f"query-gpu={fields}"))
        probes["proc_gpu"] = lambda: parse_apps_query(
            _smi("query-compute-apps=pid,used_memory"), pid
        )
    probes["cpu"] = cpu_probe()
    return probes


def _stats(values: list[float | None]) -> dict[str, float] | None:
    known = np.array([v for v in values if v is not None], dtype=float)
    if known.size == 0:
        return None
    return {
        "min": float(known.min()),
        "mean": float(known.mean()),
        "max": float(known.max()),
        "p95": float(np.percentile(known, PERCENTILE)),
    }


class ResourceSampler:
    """
    Sample `probes` every `interval_s` seconds on a daemon thread; write `path` at exit.

    The file is written also when the block raises. It holds `meta`, `samples`
    (column -> list, `t` in seconds since the start; a missing value is null),
    `summary` (per column min, mean, max, p95) and `dropped_probes`.

    Attributes:
        thread: The sampling thread while the block runs, else None.

    """

    def __init__(
        self,
        probes: Mapping[str, Probe],
        interval_s: float,
        path: str | Path,
        meta: Mapping[str, object] | None = None,
    ) -> None:
        self._probes = dict(probes)
        self._interval = float(interval_s)
        self._path = Path(path)
        self._meta = dict(meta or {})
        self._rows: list[tuple[float, Row]] = []
        self._dropped: list[dict[str, str]] = []
        self._stop = threading.Event()
        self._start = 0.0
        self._start_utc = ""
        self.thread: threading.Thread | None = None

    def _sample(self) -> None:
        row: Row = {}
        for name, probe in list(self._probes.items()):
            try:
                row.update(probe())
            except Exception as error:  # noqa: BLE001 a probe must never fail the job
                log.warning("resource probe %s dropped: %s", name, error)
                self._dropped.append({"probe": name, "error": str(error)})
                del self._probes[name]
        self._rows.append((time.perf_counter() - self._start, row))

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> ResourceSampler:
        """Take the first sample and start the thread."""
        self._start = time.perf_counter()
        self._start_utc = datetime.datetime.now(datetime.UTC).isoformat()
        self._sample()
        self.thread = threading.Thread(target=self._loop, name=THREAD_NAME, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the thread, take the last sample and write the file."""
        self._stop.set()
        if self.thread is not None:
            self.thread.join()
        self._sample()
        _write_atomic(self._path, self.record())

    def record(self) -> dict[str, object]:
        """The file's content from the samples taken so far."""
        columns = sorted({c for _, row in self._rows for c in row})
        samples: dict[str, list[float | None]] = {
            "t": [round(t, DIGITS) for t, _ in self._rows]
        }
        for column in columns:
            samples[column] = [
                None if column not in row else round(row[column], DIGITS)
                for _, row in self._rows
            ]
        summary = {c: _stats(samples[c]) for c in columns}
        meta = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "cpus": os.cpu_count() or 1,
            "interval_s": self._interval,
            "start_utc": self._start_utc,
            "duration_s": time.perf_counter() - self._start,
            **self._meta,
        }
        return {
            "meta": meta,
            "samples": samples,
            "summary": {c: s for c, s in summary.items() if s is not None},
            "dropped_probes": list(self._dropped),
        }


def merge(run_dir: str | Path) -> dict[str, object] | None:
    """
    Write `resources_summary.json` over the ranks' `resources_*_of_*.json`.

    Per column: the max of the maxima, the mean of the means, and the rank count.

    Returns:
        The merged summary, or None (and no file) when no rank wrote one.

    """
    run_dir = Path(run_dir)
    paths = sorted(run_dir.glob("resources_*_of_*.json"))
    if not paths:
        return None
    summaries = [json.loads(p.read_text())["summary"] for p in paths]
    columns: dict[str, object] = {}
    for column in sorted({c for s in summaries for c in s}):
        stats = [s[column] for s in summaries if column in s]
        columns[column] = {
            "max": max(s["max"] for s in stats),
            "mean": float(np.mean([s["mean"] for s in stats])),
            "ranks": len(stats),
        }
    merged: dict[str, object] = {"ranks": len(paths), "columns": columns}
    _write_atomic(run_dir / SUMMARY, merged)
    return merged
