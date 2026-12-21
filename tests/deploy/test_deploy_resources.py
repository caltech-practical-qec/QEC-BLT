"""
`deploy.resources`: the sampler with fake probes, the `nvidia-smi` parsers on
canned text, the `psutil` probe and the merge of the ranks' files. No GPU, no
network.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from deploy import resources

INTERVAL = 0.01
META = {"job": "eval", "rank": 0, "world": 1, "gpus": ["fake"]}
ONE_GPU = "0, 37, 1200, 32607, 120.50, 55\n"
TWO_GPUS = "0, 37, 1200, 32607, 120.50, 55\n1, 99, 30000, 32607, [N/A], 70\n"


def _counter() -> resources.Probe:
    count = iter(range(10**6))
    return lambda: {"fake_count": float(next(count)), "fake_const_mib": 2.0}


def _sample(path: Path, probes: Mapping[str, resources.Probe]) -> dict:
    with resources.ResourceSampler(probes, INTERVAL, path, META):
        time.sleep(INTERVAL * 8)
    return json.loads(path.read_text())


def test_the_sampler_collects_equal_columns_with_increasing_time(
    tmp_path: Path,
) -> None:
    # Act
    record = _sample(tmp_path / "r.json", {"count": _counter()})
    # Assert
    samples = record["samples"]
    lengths = {len(v) for v in samples.values()}
    assert set(samples) == {"t", "fake_count", "fake_const_mib"}
    assert len(lengths) == 1 and lengths.pop() >= 3
    assert np.all(np.diff(samples["t"]) > 0)
    assert record["meta"]["rank"] == 0 and record["meta"]["interval_s"] == INTERVAL
    assert record["meta"]["pid"] == os.getpid()
    assert record["meta"]["duration_s"] > 0 and "T" in record["meta"]["start_utc"]
    assert record["dropped_probes"] == []


def test_the_sampler_thread_stops_after_exit(tmp_path: Path) -> None:
    # Arrange
    sampler = resources.ResourceSampler({"c": _counter()}, INTERVAL, tmp_path / "r")
    # Act
    with sampler:
        assert sampler.thread is not None and sampler.thread.is_alive()
    # Assert
    assert not sampler.thread.is_alive()
    assert not any(t.name == resources.THREAD_NAME for t in threading.enumerate())


def test_the_file_is_written_when_the_block_raises(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "r.json"
    # Act
    with (
        pytest.raises(RuntimeError, match="job failed"),
        resources.ResourceSampler({"c": _counter()}, INTERVAL, path, META),
    ):
        raise RuntimeError("job failed")
    # Assert
    assert len(json.loads(path.read_text())["samples"]["fake_count"]) >= 2


def test_a_raising_probe_is_dropped_and_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    calls: list[int] = []

    def broken() -> Mapping[str, float]:
        calls.append(1)
        raise OSError("no device")

    # Act
    record = _sample(tmp_path / "r.json", {"count": _counter(), "broken": broken})
    # Assert
    assert calls == [1]
    assert record["dropped_probes"] == [{"probe": "broken", "error": "no device"}]
    assert caplog.text.count("dropped") == 1
    assert len(record["samples"]["fake_count"]) >= 2


def test_a_column_that_comes_and_goes_is_padded_with_null(tmp_path: Path) -> None:
    # Arrange
    count = iter(range(10**6))

    def flaky() -> Mapping[str, float]:
        n = next(count)
        return {"a": 1.0} if n % 2 else {"a": 1.0, "b": float(n)}

    # Act
    record = _sample(tmp_path / "r.json", {"flaky": flaky})
    # Assert
    a, b = record["samples"]["a"], record["samples"]["b"]
    assert len(a) == len(b)
    assert None in b and b[0] == 0.0
    assert record["summary"]["b"]["min"] == 0.0


def test_the_summary_matches_numpy(tmp_path: Path) -> None:
    # Act
    record = _sample(tmp_path / "r.json", {"count": _counter()})
    # Assert
    values = np.array(record["samples"]["fake_count"])
    stats = record["summary"]["fake_count"]
    assert stats["min"] == pytest.approx(values.min())
    assert stats["mean"] == pytest.approx(values.mean())
    assert stats["max"] == pytest.approx(values.max())
    assert stats["p95"] == pytest.approx(np.percentile(values, 95))
    assert "t" not in record["summary"]


def test_a_failing_dump_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    def bad_dumps(*args: object, **kwargs: object) -> str:
        raise TypeError("not serializable")

    monkeypatch.setattr(resources.json, "dumps", bad_dumps)
    # Act
    with resources.ResourceSampler({"c": _counter()}, INTERVAL, tmp_path / "r.json"):
        pass
    # Assert
    assert list(tmp_path.iterdir()) == []
    assert "not written" in caplog.text


def test_the_gpu_parser_reads_one_device_without_an_index_suffix() -> None:
    row = resources.parse_gpu_query(ONE_GPU)
    assert row == {
        "gpu_util_pct": 37.0,
        "gpu_mem_used_mib": 1200.0,
        "gpu_mem_total_mib": 32607.0,
        "gpu_power_w": 120.5,
        "gpu_temp_c": 55.0,
    }


def test_the_gpu_parser_suffixes_several_devices_and_skips_na() -> None:
    row = resources.parse_gpu_query(TWO_GPUS)
    assert row["gpu0_util_pct"] == 37.0 and row["gpu1_util_pct"] == 99.0
    assert row["gpu0_power_w"] == 120.5
    assert "gpu1_power_w" not in row
    assert len(row) == 9


def test_the_gpu_parser_reads_empty_output_as_no_columns() -> None:
    assert resources.parse_gpu_query("") == {}
    assert resources.parse_gpu_query("\n") == {}


def test_the_apps_parser_sums_this_pid_and_omits_an_absent_one() -> None:
    text = "123, 500\n456, 700\n123, 250\n"
    assert resources.parse_apps_query(text, 123) == {"proc_gpu_mem_mib": 750.0}
    assert resources.parse_apps_query(text, 999) == {}
    assert resources.parse_apps_query("", 123) == {}
    assert resources.parse_apps_query("123, [N/A]\n", 123) == {}


def test_without_nvidia_smi_there_are_no_gpu_probes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    monkeypatch.setattr(resources.shutil, "which", lambda name: None)
    # Act
    probes = resources.default_probes()
    # Assert
    assert set(probes) == {"cpu"}
    assert resources.gpu_names() == []
    assert caplog.text.count("nvidia-smi") == 1


def _fake_run(outputs: dict[str, str], seen: list[list[str]]) -> object:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        key = next(k for k in outputs if any(k in part for part in command))
        return subprocess.CompletedProcess(command, 0, outputs[key], "")

    return run


def test_the_gpu_probes_query_the_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    seen: list[list[str]] = []
    outputs = {
        "query-gpu=name": "NVIDIA Fake\n",
        "query-gpu=index": ONE_GPU,
        "query-compute-apps": f"{os.getpid()}, 640\n",
    }
    monkeypatch.setattr(resources.shutil, "which", lambda name: "/bin/nvidia-smi")
    monkeypatch.setattr(resources.subprocess, "run", _fake_run(outputs, seen))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    # Act
    probes = resources.default_probes()
    gpu, proc = probes["gpu"](), probes["proc_gpu"]()
    # Assert
    assert gpu["gpu_util_pct"] == 37.0
    assert proc == {"proc_gpu_mem_mib": 640.0}
    assert resources.gpu_names() == ["NVIDIA Fake"]
    assert all(c[c.index("-i") + 1] == "3" for c in seen)


def test_a_failing_name_query_gives_no_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(command: list[str], **kwargs: object) -> object:
        raise subprocess.CalledProcessError(9, command)

    monkeypatch.setattr(resources.shutil, "which", lambda name: "/bin/nvidia-smi")
    monkeypatch.setattr(resources.subprocess, "run", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resources.gpu_names() == []


def test_no_visible_device_means_no_gpu_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resources.shutil, "which", lambda name: "/bin/nvidia-smi")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert set(resources.default_probes()) == {"cpu"}


def test_the_cpu_probe_returns_the_documented_columns() -> None:
    # Arrange
    probe = resources.cpu_probe()
    # Act
    row = probe()
    # Assert
    assert set(row) == set(resources.CPU_COLUMNS)
    assert row["proc_rss_mib"] > 0 and row["proc_threads"] >= 1
    assert all(isinstance(v, float) for v in row.values())


def _rank_file(run_dir: Path, rank: int, world: int, values: list[float]) -> None:
    record = {
        "meta": {"rank": rank, "world": world},
        "summary": {
            "gpu_util_pct": {
                "min": min(values),
                "mean": float(np.mean(values)),
                "max": max(values),
                "p95": max(values),
            }
        },
    }
    (run_dir / resources.resources_name(rank, world)).write_text(json.dumps(record))


def test_the_merge_takes_the_max_of_maxima_and_the_mean_of_means(
    tmp_path: Path,
) -> None:
    # Arrange
    _rank_file(tmp_path, 0, 2, [10.0, 30.0])
    _rank_file(tmp_path, 1, 2, [50.0, 90.0])
    # Act
    merged = resources.merge(tmp_path)
    # Assert
    assert merged == json.loads((tmp_path / resources.SUMMARY).read_text())
    assert merged["ranks"] == 2
    assert merged["columns"]["gpu_util_pct"] == {"max": 90.0, "mean": 45.0, "ranks": 2}


def test_the_merge_of_no_files_writes_nothing(tmp_path: Path) -> None:
    assert resources.merge(tmp_path) is None
    assert not (tmp_path / resources.SUMMARY).exists()
