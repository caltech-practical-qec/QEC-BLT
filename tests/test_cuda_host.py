"""
`cuda_host.compile_source`'s build cache: a folder of the user's own, and a
library built again when the compiler or its flags change.
"""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cuda_host
import pytest

SRC = 'extern "C" __global__ void k(float* x) { x[threadIdx.x] += 1.0f; }\n'


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    """
    Every build `compile_source` runs, under a fresh temp dir.

    Args:
        monkeypatch: Points the temp dir at `tmp_path` and records the builds.
        tmp_path: The test's own temp dir.

    Returns:
        The command lines, appended to as they run.

    """
    if cuda_host.compiler() is None:
        pytest.skip("no C++ compiler")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    calls: list[list[str]] = []
    run = subprocess.run

    def record(cmd: list[str], **kw: Any) -> Any:
        if "-o" in cmd:
            calls.append(cmd)
        return run(cmd, **kw)

    monkeypatch.setattr(cuda_host.subprocess, "run", record)
    return calls


def test_the_build_folder_is_the_users_own(builds: list[list[str]]) -> None:
    lib = cuda_host.compile_source(SRC)
    folder = Path(lib._name).parent
    assert folder.parent == Path(tempfile.gettempdir())
    assert str(os.getuid()) in folder.name
    st = folder.stat()
    assert st.st_uid == os.getuid()
    assert stat.S_IMODE(st.st_mode) == 0o700


def test_another_compiler_builds_again(
    builds: list[list[str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cxx = cuda_host.compiler()
    assert cxx is not None
    cuda_host.compile_source(SRC)
    cuda_host.compile_source(SRC)
    assert len(builds) == 1
    other = tmp_path / "bin" / "c++"
    other.parent.mkdir()
    other.symlink_to(cxx)
    monkeypatch.setattr(cuda_host, "compiler", lambda: str(other))
    cuda_host.compile_source(SRC)
    assert len(builds) == 2


def test_other_flags_build_again(
    builds: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_host.compile_source(SRC)
    monkeypatch.setattr(cuda_host, "FLAGS", (*cuda_host.FLAGS, "-O0"))
    cuda_host.compile_source(SRC)
    assert len(builds) == 2
    assert "-O0" in builds[1]
