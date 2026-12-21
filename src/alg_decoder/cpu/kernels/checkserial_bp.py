"""
ctypes binding for the C kernels: `load_lib`, the pointer types, `head_args`,
`alpha_schedule` and the sweeps' test entries.

Build the library from all `.c` files of this directory (one alone links a
library that loads and then fails with `undefined symbol`):

    gcc -O3 -ffast-math -march=native -shared -fPIC -o libcheckserial_bp.so ./*.c -lm

The kernel decodes one shot per call and releases the GIL.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ctypes import _CDataType, _Pointer

    from .ladder_graph import LadderGraph
    from .patch_graph import PatchGraph

    #: The ctypes types of a C signature's parameters, in order.
    _ArgTypes = list[type[_CDataType]]
    #: A C `int *`, as `ndarray.ctypes.data_as(INT_PTR)` makes it.
    IntPointer = _Pointer[ctypes.c_int]
    #: A graph as the kernels take it: `(indptr, indices, n_mech, nnz)`.
    KernelGraph = tuple[IntPointer, IntPointer, int, int]

_SO_PATH = Path(__file__).parent / "libcheckserial_bp.so"
#: The C pointer types of the kernels' arguments: `int *`, `float *`, `uint8_t *`.
INT_PTR = ctypes.POINTER(ctypes.c_int)
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
UINT8_PTR = ctypes.POINTER(ctypes.c_uint8)
#: The version of the `LadderGraph` and `PatchGraph` layouts and the ladder
#: entries' arguments; must equal `LADDER_GRAPH_ABI` in `ladder_graph.h`.
LADDER_GRAPH_ABI = 3


# The four entry points' signatures are composed from these segments (comments
# name the C parameters): an argtypes list that drifts from the C signature
# corrupts memory instead of raising, so each segment is written once.
_HEAD: _ArgTypes = [
    INT_PTR,
    INT_PTR,  # indptr, indices
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,  # n_checks, n_vars, nnz
    UINT8_PTR,
    FLOAT_PTR,  # syndrome, channel_llr
    ctypes.c_int,
    FLOAT_PTR,  # max_iter, alpha_schedule
    ctypes.c_float,
    ctypes.c_int,
    ctypes.c_uint,  # beta, random_order, rng_seed
    FLOAT_PTR,
    FLOAT_PTR,
    INT_PTR,  # llr, c2v, check_order (buffers)
]
_RELAY: _ArgTypes = [
    FLOAT_PTR,
    FLOAT_PTR,
    FLOAT_PTR,
    FLOAT_PTR,  # gamma, m_init, m_prev, lambda_prev
]
#: The ladder segment: the factor graph and the sweep's scratch, the all-round
#: columns, the blend knobs, the correlation patches on the graph (a
#: `PatchGraph *`, or None), then the caller's scratch.
_LADDER: _ArgTypes = [
    ctypes.c_int,  # n_P
    ctypes.c_void_p,  # const LadderGraph *graph (ladder_graph.py)
    FLOAT_PTR,  # sweep_scratch (ladder_graph.sweep_scratch)
    ctypes.c_int,
    INT_PTR,
    FLOAT_PTR,  # n_all, all_cols, all_llr
    FLOAT_PTR,
    ctypes.c_float,
    ctypes.c_int,  # static_loss_prior, blend_alpha, ladder_every
    ctypes.c_float,  # loss_damping
    ctypes.c_void_p,  # const PatchGraph *patch (patch_graph.py; None = no patches)
    FLOAT_PTR,
    FLOAT_PTR,
    FLOAT_PTR,
    FLOAT_PTR,  # prior, lam_lad, lam_new, lam_chk (caller scratch)
]
#: `ladder_sweep_all`'s parameters: the graph, `lam_chk`, `lam_lad`, the scratch.
_SWEEP: _ArgTypes = [ctypes.c_void_p, FLOAT_PTR, FLOAT_PTR, FLOAT_PTR]
#: `ladder_patch_sweep`'s: the same, then the patch graph (a `PatchGraph *`, or
#: None).
_PATCH_SWEEP: _ArgTypes = [*_SWEEP, ctypes.c_void_p]
_OUT: _ArgTypes = [
    UINT8_PTR,
    INT_PTR,
    INT_PTR,
    INT_PTR,  # decoding, out_iters, out_converged, out_residual
]


def _scratch(
    name: str, buf: npt.NDArray[Any], dtype: npt.DTypeLike, size: int
) -> npt.NDArray[Any]:
    """
    Check, without converting, an array the kernel writes: a converted copy
    would receive the output and leave the caller's buffer stale.
    """
    if not (
        isinstance(buf, np.ndarray)
        and buf.dtype == dtype
        and buf.flags.c_contiguous
        and buf.size >= size
    ):
        raise ValueError(
            f"the kernel's {name} buffer must be a C-contiguous {np.dtype(dtype)} "
            f"array of at least {size} entries; got "
            f"{getattr(buf, 'dtype', type(buf))} {getattr(buf, 'shape', '')}"
        )
    return buf


def _operand(
    name: str, a: npt.ArrayLike, dtype: npt.DTypeLike, size: int
) -> npt.NDArray[Any]:
    """
    Return an array the kernel reads, C-contiguous in its dtype and long
    enough: ctypes passes a bare pointer.
    """
    a = np.ascontiguousarray(a, dtype=dtype)
    if a.size < size:
        raise ValueError(f"the kernel reads {size} entries of {name}; it has {a.size}")
    return a


def head_args(
    graph: KernelGraph,
    n_det: int,
    det_values: npt.ArrayLike,
    prior: npt.ArrayLike,
    iter_count: int,
    alpha: npt.ArrayLike,
    seed: int,
    llr: npt.NDArray[np.float32],
    c2v: npt.NDArray[np.float32],
    order: npt.NDArray[np.int32],
) -> tuple[object, ...]:
    """
    Build the arguments every entry point opens with.

    Pure min-sum (beta 0), random check order seeded by `seed`. Inputs are
    converted to the kernel's dtype; the output buffers must already match.

    Args:
        graph: `(indptr_p, indices_p, n_mech, nnz)`, the graph the leg runs on.
        n_det: number of detectors (checks).
        det_values: uint8 `[n_det]` the detector values (the C `syndrome`).
        prior: float32 `[n_mech]` the leg's channel LLRs.
        iter_count: number of iterations to run at most.
        alpha: float32 `[iter_count]` the normalization schedule.
        seed: the random check order's seed; its low 32 bits are passed.
        llr: float32 `[n_mech]` the posterior buffer the kernel writes.
        c2v: float32 `[nnz]` the check-to-variable message buffer.
        order: int32 `[n_det]` the check-order buffer.

    Returns:
        The segment's arguments, in the C signature's order.

    Raises:
        ValueError: If an input or buffer is too short or a buffer is not of
            the kernel's dtype and layout.

    """
    indptr_p, indices_p, n_mech, nnz = graph
    det_values = _operand("syndrome", det_values, np.uint8, n_det)
    prior = _operand("channel_llr", prior, np.float32, n_mech)
    alpha = _operand("alpha_schedule", alpha, np.float32, iter_count)
    _scratch("llr", llr, np.float32, n_mech)
    _scratch("c2v", c2v, np.float32, nnz)
    _scratch("check_order", order, np.int32, n_det)
    return (
        indptr_p,
        indices_p,
        n_det,
        n_mech,
        nnz,
        det_values.ctypes.data_as(UINT8_PTR),
        prior.ctypes.data_as(FLOAT_PTR),
        iter_count,
        alpha.ctypes.data_as(FLOAT_PTR),
        ctypes.c_float(0.0),  # beta = 0 (pure min-sum)
        1,  # random_order
        ctypes.c_uint(seed & 0xFFFFFFFF),
        llr.ctypes.data_as(FLOAT_PTR),
        c2v.ctypes.data_as(FLOAT_PTR),
        order.ctypes.data_as(INT_PTR),
    )


@functools.cache
def load_lib() -> ctypes.CDLL:
    """
    Load the kernel library once and declare its entry points' signatures.

    Returns:
        The loaded `libcheckserial_bp.so`.

    Raises:
        FileNotFoundError: If the library is not built.
        ImportError: If it predates the factor-graph ABI (a stale build).

    """
    if not _SO_PATH.exists():
        raise FileNotFoundError(
            f"{_SO_PATH} not built. Build it from its directory:\n"
            f"  gcc -O3 -ffast-math -march=native -shared -fPIC "
            f"-o libcheckserial_bp.so ./*.c -lm\n"
            f"(ALL the .c here: ladder_sweep.c defines ladder_sweep_all, and "
            f"omitting it links a .so that loads and then fails with "
            f"'undefined symbol' on first use.)"
        )
    lib = ctypes.CDLL(str(_SO_PATH))
    # A library built for another struct layout or argument list would misread
    # every later field and corrupt memory without an error; a missing or
    # different `ladder_graph_abi` marks such a stale build.
    abi = lib.ladder_graph_abi() if hasattr(lib, "ladder_graph_abi") else None
    if abi != LADDER_GRAPH_ABI:
        raise ImportError(
            f"{_SO_PATH} was built for another LadderGraph layout (ABI {abi}, "
            f"this code reads {LADDER_GRAPH_ABI}): rebuild it from its "
            f"directory:\n  gcc -O3 -ffast-math -march=native -shared -fPIC "
            f"-o libcheckserial_bp.so ./*.c -lm"
        )
    lib.checkserial_bp_decode_fast.restype = None
    lib.checkserial_bp_decode_fast.argtypes = _HEAD + _OUT
    lib.checkserial_relay_mem_decode.restype = None
    lib.checkserial_relay_mem_decode.argtypes = _HEAD + _RELAY + _OUT
    lib.checkserial_ladder_decode.restype = None
    lib.checkserial_ladder_decode.argtypes = _HEAD + _LADDER + _OUT
    # the caller zeroes gamma on the mechanisms the ladder owns
    lib.checkserial_relay_mem_ladder_decode.restype = None
    lib.checkserial_relay_mem_ladder_decode.argtypes = _HEAD + _RELAY + _LADDER + _OUT
    lib.ladder_patch_sweep.restype = None
    lib.ladder_patch_sweep.argtypes = _PATCH_SWEEP
    lib.ladder_sweep_all.restype = None
    lib.ladder_sweep_all.argtypes = _SWEEP
    lib.ladder_scratch_floats.restype = ctypes.c_int
    lib.ladder_scratch_floats.argtypes = [ctypes.c_int] * 3
    return lib


def ladder_sweep(
    graph: tuple[LadderGraph, dict[str, npt.NDArray[Any]]],
    lam_chk: npt.ArrayLike,
    lam_lad: npt.ArrayLike,
    scratch: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """
    Run one plain ladder sweep (C `ladder_sweep_all`) on a factor graph.

    Args:
        graph: `ladder_graph.ladder_graph`'s pair, in the columns of `lam_chk`.
        lam_chk: float32 `[n_mech]` the check-side extrinsics the sweep reads.
        lam_lad: float32 `[n_mech]` the ladder LLRs before the sweep.
        scratch: the sweep's scratch (`ladder_graph.sweep_scratch` of the
            struct's widths).

    Returns:
        float32 `[n_mech]` the new `lam_lad`, a copy; columns on no ladder node
        keep `lam_lad`'s value.

    """
    return _sweep("ladder_sweep_all", graph, lam_chk, lam_lad, scratch)


def ladder_patch_sweep(
    graph: tuple[LadderGraph, dict[str, npt.NDArray[Any]]],
    lam_chk: npt.ArrayLike,
    lam_lad: npt.ArrayLike,
    scratch: npt.NDArray[np.float32],
    patch: tuple[PatchGraph, dict[str, npt.NDArray[Any]]] | None = None,
) -> npt.NDArray[np.float32]:
    """
    Run one ladder step with correlation patches (C `ladder_patch_sweep`):
    the patches' messages, then one patched sweep.

    Args:
        graph: `ladder_graph.ladder_graph`'s pair, in the columns of `lam_chk`.
        lam_chk: float32 `[n_mech]` the check-side extrinsics the sweep reads.
        lam_lad: float32 `[n_mech]` the ladder LLRs before the step.
        scratch: the sweep's scratch (`ladder_graph.sweep_scratch`).
        patch: `patch_graph.shot_patch_graph`'s pair on the same graph (its
            message state carries over between calls), or None: no patches.

    Returns:
        float32 `[n_mech]` the new `lam_lad`, a copy; columns on no ladder node
        keep `lam_lad`'s value.

    """
    return _sweep("ladder_patch_sweep", graph, lam_chk, lam_lad, scratch, patch)


def _sweep(
    entry: str,
    graph: tuple[LadderGraph, dict[str, npt.NDArray[Any]]],
    lam_chk: npt.ArrayLike,
    lam_lad: npt.ArrayLike,
    scratch: npt.NDArray[np.float32],
    *patch: tuple[PatchGraph, dict[str, npt.NDArray[Any]]] | None,
) -> npt.NDArray[np.float32]:
    """Run a sweep test entry (`ladder_sweep`, `ladder_patch_sweep`)."""
    lib = load_lib()
    out = np.array(lam_lad, dtype=np.float32, copy=True)
    chk = _operand("lam_chk", lam_chk, np.float32, out.size)
    g = graph[0]
    _scratch(
        "scratch",
        scratch,
        np.float32,
        lib.ladder_scratch_floats(g.max_rounds, g.max_members, g.max_dummy),
    )
    getattr(lib, entry)(
        ctypes.addressof(g),
        chk.ctypes.data_as(FLOAT_PTR),
        out.ctypes.data_as(FLOAT_PTR),
        scratch.ctypes.data_as(FLOAT_PTR),
        *(ctypes.addressof(p[0]) if p is not None else None for p in patch),
    )
    return out


def alpha_schedule(
    max_iter: int, alpha_max: float = 0.99, tau: float = 5.0
) -> npt.NDArray[np.float32]:
    """
    Build the min-sum normalization schedule of the CPU legs.

    `alpha_t = alpha_max * (1 - exp(-(t + 1) / tau))`, approaching
    `alpha_max` after a few `tau` iterations.

    Args:
        max_iter: number of iterations, one entry each.
        alpha_max: the value the schedule saturates at.
        tau: the saturation's time constant, in iterations.

    Returns:
        float32 `[max_iter]` the schedule.

    """
    return np.array(
        [alpha_max * (1.0 - np.exp(-(t + 1) / tau)) for t in range(max_iter)],
        dtype=np.float32,
    )
