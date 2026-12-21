"""
Run the GPU sweep's CUDA source on the host, with no device and no NVRTC.

The source (`gpu.kernels.sources.sweep_source`) is compiled as C++ behind a
prelude that defines the CUDA qualifiers and thread indices; each kernel is
called through ctypes once per (block, thread). `fake_cupy()` is a `cupy`
stand-in with numpy arrays and this `RawModule`, so the real
`gpu.kernels.sweep.LadderSweepGpu` runs on it unchanged. This checks the kernel
text and the engine's plumbing, not device behavior (threads run sequentially,
with the host's libm and no fused multiply-add).
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np

#: What the CUDA front end provides that host C++ does not.
PRELUDE = r"""
#include <math.h>
struct emu_dim3 { unsigned int x, y, z; };
static emu_dim3 blockIdx, threadIdx, blockDim;
extern "C" void emu_set(int bx, int by, int tx, int bdx) {
    blockIdx.x = bx; blockIdx.y = by; threadIdx.x = tx; blockDim.x = bdx;
}
#define __global__
#define __device__
#define __forceinline__ inline
"""

#: The host compiler's flags, part of a library's cache key.
FLAGS = ("-x", "c++", "-std=c++17", "-O2", "-shared", "-fPIC")


def compiler() -> str | None:
    """The host C++ compiler, or None when this machine has none."""
    return shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")


@functools.cache
def _version(cxx: str) -> str:
    """What `cxx --version` prints: a compiler upgraded in place changes it."""
    return subprocess.run(
        [cxx, "--version"], capture_output=True, text=True, check=True
    ).stdout


def _build_dir() -> Path:
    """The user's own build folder under the temp dir, readable by no one else."""
    path = Path(tempfile.gettempdir()) / f"qec_blt_cuda_host_{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    assert path.stat().st_uid == os.getuid(), f"{path} belongs to another user"
    return path


def compile_source(src: str) -> ctypes.CDLL:
    """
    Compile a CUDA module's source as host C++, cached by text, compiler and flags.

    Args:
        src: the module's source.

    Returns:
        The loaded library: each kernel an `extern "C"` function.

    """
    cxx = compiler()
    assert cxx is not None, "no C++ compiler (the tests skip before this)"
    text = PRELUDE + src
    stamp = "\0".join([cxx, _version(cxx), *FLAGS, text])
    key = hashlib.sha1(stamp.encode()).hexdigest()[:16]
    build = _build_dir()
    so = build / f"sweep_{key}.so"
    if not so.exists():
        cpp = build / f"sweep_{key}.cpp"
        cpp.write_text(text)
        tmp = so.with_suffix(f".{np.random.randint(1 << 30)}.so")
        subprocess.run([cxx, *FLAGS, "-o", str(tmp), str(cpp)], check=True)
        tmp.replace(so)  # atomic, should two runs build it at once
    return ctypes.CDLL(str(so))


def _arg(a: Any) -> Any:
    """A kernel argument as ctypes passes it."""
    if isinstance(a, np.ndarray):
        assert a.flags.c_contiguous, "a kernel reads a contiguous buffer"
        return ctypes.c_void_p(a.ctypes.data)
    if isinstance(a, (float, np.floating)):
        return ctypes.c_float(float(a))
    return ctypes.c_int(int(a))


class _RawModule:
    """`cupy.RawModule(code=...)`, compiled for the host."""

    def __init__(self, code: str) -> None:
        self.lib = compile_source(code)

    def get_function(self, name: str) -> Any:
        fn = getattr(self.lib, name)
        fn.restype = None

        def launch(grid: tuple[int, ...], block: tuple[int, ...], args: tuple) -> None:
            gx, gy = (*grid, 1)[:2]
            cargs = [_arg(a) for a in args]
            for bx in range(gx):
                for by in range(gy):
                    for tx in range(block[0]):
                        self.lib.emu_set(bx, by, tx, block[0])
                        fn(*cargs)

        return launch


def fake_cupy() -> types.ModuleType:
    """A `cupy` stand-in: numpy arrays, a host-compiled `RawModule`."""
    cp = types.ModuleType("cupy")
    cp.asarray = lambda a, dtype=None: np.ascontiguousarray(np.asarray(a, dtype=dtype))
    cp.asnumpy = np.asarray
    cp.zeros = np.zeros
    cp.int32, cp.float32, cp.uint8 = np.int32, np.float32, np.uint8
    cp.RawModule = _RawModule
    return cp


__all__ = ["compile_source", "compiler", "fake_cupy"]
