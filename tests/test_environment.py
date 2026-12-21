"""
The installed environment: torch and cupy each run a GPU kernel in one process
(their CUDA 13 and CUDA 12 wheels install side by side), `qec_atom` is imported
from the QEC-Atom submodule, and the submodule is at the pinned commit.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUBMODULE = ROOT / "QEC-Atom"
PINNED_COMMIT = "369d62a3d1a6a9385647e72290b632615a59db3b"
N_ELEMENTS = 8


@pytest.mark.gpu
def test_cupy_and_torch_each_run_a_kernel_in_one_process(cupy: ModuleType) -> None:
    # Arrange
    import torch

    expected = N_ELEMENTS * (N_ELEMENTS - 1) // 2
    # Act
    cupy_sum = int(cupy.arange(N_ELEMENTS).sum())
    torch_sum = int(torch.arange(N_ELEMENTS, device="cuda").sum().item())
    # Assert
    assert cupy_sum == expected
    assert torch_sum == expected


def test_qec_atom_is_imported_from_the_submodule() -> None:
    # Arrange
    import qec_atom

    # Act
    source = Path(qec_atom.__file__).resolve()
    # Assert
    assert source.is_relative_to(SUBMODULE.resolve()), (
        f"qec_atom is imported from {source}, not from {SUBMODULE}: "
        "run `pip install -e QEC-Atom` in this environment"
    )


def test_the_submodule_is_checked_out_at_the_pinned_commit() -> None:
    # Arrange
    cmd = ["git", "submodule", "status", "QEC-Atom"]
    # Act
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    status = run.stdout
    # Assert
    assert run.returncode == 0, (
        f"`git submodule status` failed in {ROOT}: {run.stderr.strip()!r}; "
        "the pin is checked only in a git clone"
    )
    assert status.startswith(f" {PINNED_COMMIT} QEC-Atom"), (
        f"QEC-Atom is not checked out at {PINNED_COMMIT} "
        f"(`git submodule status`: {status.strip()!r}); "
        "run `git submodule update --init`"
    )
