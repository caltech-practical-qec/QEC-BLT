"""
The static checks: ruff and strict mypy, with `pyproject.toml`'s configuration.

ruff covers the whole repository; mypy covers the packages and scripts listed in
`[tool.mypy] files`. The dev extra must pin ruff at the pre-commit hook's
version. A tool that is not installed skips its test.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    """
    Run a tool's module in this interpreter from the repository root.

    Args:
        *args: The module and its arguments.

    Returns:
        The finished process, its output captured.

    """
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _require(module: str) -> None:
    """
    Skip the calling test when `module` is not installed.

    Args:
        module: The tool's importable name.

    """
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")


def test_ruff_finds_nothing() -> None:
    _require("ruff")
    lint = _run("ruff", "check", ".")
    assert lint.returncode == 0, lint.stdout + lint.stderr
    fmt = _run("ruff", "format", "--check", ".")
    assert fmt.returncode == 0, fmt.stdout + fmt.stderr


def test_dev_extra_pins_the_pre_commit_ruff() -> None:
    dev = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]["dev"]
    pins = [d.split("==", 1)[1] for d in dev if d.startswith("ruff==")]
    hook = re.search(
        r"ruff-pre-commit\s+rev: v(\S+)", (ROOT / ".pre-commit-config.yaml").read_text()
    )
    assert hook is not None
    assert pins == [hook.group(1)]


@pytest.mark.slow
def test_mypy_strict_finds_nothing() -> None:
    _require("mypy")
    out = _run("mypy", "--no-pretty")
    assert out.returncode == 0, out.stdout[-20000:] + out.stderr
