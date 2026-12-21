"""
`pyproject.toml`'s lower bounds are no lower than the pinned QEC-Atom's: the
packages import `qec_atom`, so a range below its own cannot install.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def _floors(pyproject: Path) -> dict[str, Version]:
    """
    The `>=` bound of each base dependency that has one.

    Args:
        pyproject: A `pyproject.toml`.

    Returns:
        The lower bound of each dependency, by its lower-cased name.

    """
    deps = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    out: dict[str, Version] = {}
    for dep in deps:
        req = Requirement(dep)
        for spec in req.specifier:
            if spec.operator == ">=":
                out[req.name.lower()] = Version(spec.version)
    return out


def test_no_floor_is_below_qec_atoms() -> None:
    ours = _floors(ROOT / "pyproject.toml")
    core = _floors(ROOT / "QEC-Atom" / "pyproject.toml")
    shared = sorted(set(ours) & set(core))
    assert shared, "no dependency declared by both"
    low = {n: (str(ours[n]), str(core[n])) for n in shared if ours[n] < core[n]}
    assert not low, f"(ours, QEC-Atom's): {low}"
