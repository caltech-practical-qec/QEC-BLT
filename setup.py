"""
The CPU kernel in a regular install; the rest of the build is `pyproject.toml`.

A regular install (`pip install .`, a wheel) compiles `libcheckserial_bp.so` into
the kernel's package from every `.c` file of its directory, with the build command
that README.md documents. `-march=native` fits the library to the CPU of the machine
that builds it, so a wheel holding it is for that machine. An editable install
compiles nothing: build the kernel in place with the same command.
"""

import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

#: the kernel's directory, and its package as a path below the build directory
KERNEL_SOURCES = Path("src/alg_decoder/cpu/kernels")
KERNEL_PACKAGE = KERNEL_SOURCES.relative_to("src")
KERNEL = "libcheckserial_bp.so"
#: the documented build command, before the output and the sources
COMPILE = ["gcc", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC"]


class BuildPyWithKernel(build_py):
    """`build_py`, then the kernel compiled into the build directory."""

    def run(self) -> None:
        """Copy the packages and their data; outside an editable install, compile."""
        super().run()
        if self.editable_mode:
            return
        out = (Path(self.build_lib) / KERNEL_PACKAGE / KERNEL).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        sources = [f"./{c.name}" for c in sorted(KERNEL_SOURCES.glob("*.c"))]
        command = [*COMPILE, "-o", str(out), *sources, "-lm"]
        subprocess.run(command, cwd=KERNEL_SOURCES, check=True)


class PlatformDistribution(Distribution):
    """Its wheel holds a compiled library, so it is tagged for the platform."""

    def has_ext_modules(self) -> bool:
        """Whether the wheel holds compiled code: it does."""
        return True


setup(cmdclass={"build_py": BuildPyWithKernel}, distclass=PlatformDistribution)
