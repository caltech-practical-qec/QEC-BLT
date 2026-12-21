"""
`load_lib`'s errors for a missing and for a stale `libcheckserial_bp.so` give
the full build command, flags included (`-ffast-math` affects the CPU decodes).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from alg_decoder.cpu.kernels import checkserial_bp

_BUILD = (
    "gcc -O3 -ffast-math -march=native -shared -fPIC -o libcheckserial_bp.so ./*.c -lm"
)


def _message(err: pytest.ExceptionInfo[BaseException]) -> str:
    return " ".join(str(err.value).split())


def test_a_missing_library_names_the_build_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkserial_bp, "_SO_PATH", tmp_path / "libcheckserial_bp.so")
    with pytest.raises(FileNotFoundError) as err:
        checkserial_bp.load_lib.__wrapped__()
    assert _BUILD in _message(err)
    assert "setup.sh" not in _message(err)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_a_stale_library_names_the_build_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A library without `ladder_graph_abi`: a build older than the ABI stamp.
    (tmp_path / "stale.c").write_text("int stale(void) { return 0; }\n")
    so = tmp_path / "libcheckserial_bp.so"
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-o", str(so), str(tmp_path / "stale.c")],
        check=True,
    )
    monkeypatch.setattr(checkserial_bp, "_SO_PATH", so)
    with pytest.raises(ImportError) as err:
        checkserial_bp.load_lib.__wrapped__()
    assert _BUILD in _message(err)
    assert "setup.sh" not in _message(err)
