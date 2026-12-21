"""
The cupy gate guard (`gpu_gate.require_cupy`) fails on a GPU host without cupy.

It skips only on a host without a GPU. Both branches are forced with monkeypatch,
so the tests run alike on any host.
"""

from __future__ import annotations

import builtins
import sys
from typing import Any

import pytest
from gpu_gate import require_cupy


def _fake_nvidia_smi(monkeypatch: pytest.MonkeyPatch, *, present: bool) -> None:
    """Force the GPU probe's answer, so both branches run on any host."""

    class _R:
        returncode = 0 if present else 1
        stdout = "GPU 0: NVIDIA GeForce GTX 1080 Ti\n" if present else ""

    monkeypatch.setattr("gpu_gate.subprocess.run", lambda *a, **kw: _R())


@pytest.fixture
def no_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import cupy` raise ImportError, through a None entry in sys.modules."""
    monkeypatch.setitem(sys.modules, "cupy", None)


def test_fails_loudly_when_gpu_present_but_cupy_missing(
    no_cupy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_nvidia_smi(monkeypatch, present=True)
    # Failed derives from BaseException: `pytest.raises(Exception)` would miss it
    with pytest.raises(pytest.fail.Exception) as exc:
        require_cupy()
    msg = str(exc.value)
    assert "cupy is NOT installed" in msg
    # the message names the fix, not only the diagnosis
    assert 'pip install -e ".[cupy]"' in msg
    assert "cu12" in msg, (
        "must say which build, or someone installs cu13 and breaks torch"
    )


def test_skips_when_host_has_no_gpu(
    no_cupy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CPU-only box is a legitimate skip, not a setup error."""
    _fake_nvidia_smi(monkeypatch, present=False)
    with pytest.raises(pytest.skip.Exception) as exc:
        require_cupy()
    assert "no NVIDIA GPU" in str(exc.value)


def test_returns_the_module_when_cupy_is_available() -> None:
    """Where cupy is installed, the gate returns it rather than skip."""
    cupy = pytest.importorskip("cupy")
    assert require_cupy() is cupy


def test_torch_is_imported_before_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Beside torch's CUDA 13 wheels, cupy's CUDA 12 cuBLAS is in the process only
    once torch has loaded it: the gate imports torch first, so that a GPU test
    run on its own decodes as a run through deploy does.
    """
    order: list[str] = []
    real = builtins.__import__

    def record(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("torch", "cupy"):
            order.append(name)
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", record)
    _fake_nvidia_smi(monkeypatch, present=False)
    with pytest.raises(pytest.skip.Exception):
        require_cupy()
    assert order == ["torch", "cupy"]
