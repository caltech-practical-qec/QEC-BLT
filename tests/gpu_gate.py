"""
The cupy gate: skip without a GPU, fail when a GPU is present but cupy is not.

Kept out of `conftest.py` under a unique module name, since several directories
may have a `conftest` and a bare `from conftest import` can resolve to the wrong
one. Tests use the `cupy` fixture; import from here only to test the gate.
"""

from __future__ import annotations

import subprocess
from types import ModuleType

import pytest


def require_cupy() -> ModuleType:
    """
    Import and return cupy; skip only if this host has no GPU.

    A GPU without cupy is a setup error and fails the test.

    Returns:
        The cupy module.

    Raises:
        pytest.skip.Exception: When cupy is missing and the host has no GPU.
        pytest.fail.Exception: When cupy is missing on a host with a GPU.

    """
    try:
        # torch first: beside torch's CUDA 13 wheels, cupy's CUDA 12 cuBLAS is
        # loaded only once torch has loaded it, as in every run through deploy
        import torch  # noqa: F401
    except ImportError:
        pass
    try:
        import cupy

        module: ModuleType = cupy
        return module
    except ImportError:
        pass

    # CPU-only containers built from a CUDA base image ship `nvidia-smi`, so ask
    # it to list devices rather than test that it exists
    try:
        listed = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15
        )
        has_gpu = listed.returncode == 0 and "GPU 0" in listed.stdout
    except (OSError, subprocess.SubprocessError):
        has_gpu = False
    if not has_gpu:
        pytest.skip("no NVIDIA GPU on this host; the GPU equivalence gate cannot run")

    pytest.fail(
        "cupy is NOT installed, but this host HAS an NVIDIA GPU. The GPU "
        "equivalence gate would silently skip and pytest would report green "
        "with CPU-vs-CUDA agreement unverified, the failure this "
        'check exists to prevent. Fix the env: pip install -e ".[cupy]". '
        "It must be the cu12 build, cupy-cuda12x, with CUDA 12's libraries (a CUDA "
        "12 toolkit, or its [ctk] extra): they (nvidia-*-cu12) install beside "
        "torch's CUDA 13 ones (nvidia-*)."
    )
