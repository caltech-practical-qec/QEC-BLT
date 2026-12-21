"""
A wheel holds every file the installed packages read, and `setup.py` compiles the
CPU kernel with the documented command.

The wheel is built as `python -m build` builds it, from an sdist of the tracked
files, with the environment's setuptools and no build isolation. It must hold
every tracked file of the packages except their READMEs, and the compiled CPU
kernel (`checkserial_bp._SO_PATH`).
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

from alg_decoder.cpu.kernels import checkserial_bp

ROOT = Path(__file__).resolve().parents[1]
#: tracked, large and in no package: left out of the tree the sdist is built from
UNPACKAGED = ("checkpoints/", "data/")
#: `python -c HOOK <hook> <directory>` runs a PEP 517 hook of setuptools' backend
#: on the project in the current directory
HOOK = (
    "import sys; from setuptools import build_meta; "
    "getattr(build_meta, sys.argv[1])(sys.argv[2])"
)


#: the build line of the CPU kernel, as the documents give it
DOCUMENTED_BUILD = (
    "gcc -O3 -ffast-math -march=native -shared -fPIC -o libcheckserial_bp.so ./*.c -lm"
)
#: the documents that give it
BUILD_DOCUMENTS = (
    "README.md",
    "src/alg_decoder/cpu/kernels/README.md",
)


def test_setup_compiles_the_kernel_with_the_documented_command() -> None:
    # Arrange: `COMPILE` of setup.py, read without running it
    module = ast.parse((ROOT / "setup.py").read_text())
    (flags,) = [
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets] == ["COMPILE"]
    ]
    # Act: setup.py appends the output, every `.c` file in sorted order and `-lm`
    command = " ".join([*flags, "-o", "libcheckserial_bp.so", "./*.c", "-lm"])
    # Assert
    assert command == DOCUMENTED_BUILD
    for name in BUILD_DOCUMENTS:
        text = " ".join((ROOT / name).read_text().split())
        assert DOCUMENTED_BUILD in text, name


def _tracked() -> list[str]:
    """The repository's tracked paths and new ones git does not ignore."""
    cmd = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True).stdout
    return [name for name in out.decode().split("\0") if name]


def _package_files(tracked: list[str]) -> set[str]:
    """The tracked files of the packages but their READMEs, as wheel paths."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    find = project["tool"]["setuptools"]["packages"]["find"]
    names = [pattern.rstrip("*") for pattern in find["include"]]
    files: set[str] = set()
    for where in find["where"]:
        for name in names:
            package = Path(where, name)
            if not (ROOT / package / "__init__.py").is_file():
                continue
            files |= {
                Path(f).relative_to(where).as_posix()
                for f in tracked
                if Path(f).is_relative_to(package) and Path(f).name != "README.md"
            }
    return files


def _run_hook(hook: str, project: Path, out: Path) -> Path:
    """Run `hook` on `project` into the new directory `out`; the one file built."""
    out.mkdir()
    cmd = [sys.executable, "-c", HOOK, hook, str(out)]
    done = subprocess.run(cmd, cwd=project, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    (built,) = out.iterdir()
    return built


@pytest.mark.slow
def test_the_wheel_holds_every_file_the_packages_read(tmp_path: Path) -> None:
    # Arrange
    tracked = _tracked()
    tree = tmp_path / "tree"
    for name in tracked:
        if name.startswith(UNPACKAGED) or not (ROOT / name).is_file():
            continue
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tree / name)
    # the kernel is loaded from beside its module: the module's package, as a path
    assert checkserial_bp._SO_PATH.parent == Path(checkserial_bp.__file__).parent
    package = checkserial_bp.__name__.split(".")[:-1]
    kernel = Path(*package, checkserial_bp._SO_PATH.name)
    expected = _package_files(tracked) | {kernel.as_posix()}
    # Act
    sdist = _run_hook("build_sdist", tree, tmp_path / "sdist")
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path / "unpacked", filter="data")
    (project,) = (tmp_path / "unpacked").iterdir()
    wheel = _run_hook("build_wheel", project, tmp_path / "wheel")
    with zipfile.ZipFile(wheel) as archive:
        held = set(archive.namelist())
    # Assert
    missing = sorted(expected - held)
    assert not missing, f"{wheel.name} lacks {missing}"
