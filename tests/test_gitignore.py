"""
`.gitignore` ignores no tracked file.

`git add -A` silently skips ignored files, so a tracked file that `.gitignore`
matches would be missing from a re-added copy of the tree (for example the
checkpoints or the DEM fixtures in `tests/data/dems/`). Skips outside a git
checkout.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_tracked_file_is_ignored() -> None:
    # Arrange
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    cmd = ["git", "ls-files", "--cached", "--ignored", "--exclude-standard"]
    # Act
    ignored = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    # Assert
    assert ignored == [], (
        "tracked files that .gitignore matches; un-ignore them in .gitignore: "
        + ", ".join(ignored)
    )
