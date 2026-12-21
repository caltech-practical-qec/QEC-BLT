"""
Compile CUDA source to PTX with NVRTC, with no device.

Used to check that a change to the kernels' source text leaves the compiled
kernels unchanged: without `-lineinfo` NVRTC writes no source positions into
the PTX, so sources that differ only in comments or whitespace give equal PTX.
"""

from __future__ import annotations

import re

import pytest

_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_ENTRY = re.compile(r"\.entry\s+(\w+)\s*\(")


def ptx(src: str, arch: str = "compute_89") -> str:
    """
    Compile `src` to PTX with NVRTC; skips the test when cupy is absent.

    Args:
        src: CUDA source, a whole translation unit.
        arch: Virtual architecture compiled for.

    Returns:
        The PTX text.

    Raises:
        AssertionError: When NVRTC refuses the source; the message is its
            program log.

    """
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    prog = nvrtc.createProgram(src, "kernel.cu", [], [])
    try:
        try:
            nvrtc.compileProgram(prog, [f"-arch={arch}"])
        except nvrtc.NVRTCError as e:
            raise AssertionError(nvrtc.getProgramLog(prog)) from e
        text: str = nvrtc.getPTX(prog).decode()
        return text
    finally:
        nvrtc.destroyProgram(prog)


def entries(ptx_text: str) -> set[str]:
    """
    List the kernels a PTX module defines.

    Args:
        ptx_text: PTX text (`ptx`).

    Returns:
        The `.entry` names.

    """
    return set(_ENTRY.findall(ptx_text))


def code(src: str) -> str:
    """
    Strip a source text's comments and blank lines.

    For a source text that is not a whole translation unit, such as a template
    before its sizes are filled.

    Args:
        src: CUDA source text.

    Returns:
        `src` without its comments, its blank lines and trailing spaces.

    """
    lines = _COMMENT.sub("", src).split("\n")
    return "\n".join(ln.rstrip() for ln in lines if ln.strip())
