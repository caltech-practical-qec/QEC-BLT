"""
Assemble the CUDA modules the GPU decoders compile from `cuda/*.cuh`.

A module is a block of `#define`s (the graph's sizes and the decoder's switches)
followed by its `.cuh` files, in order. The check updates include the C kernel's
`ladder_rules.h`; the sweep includes it and `patch.h`. The freeze threshold is an
argument (`frozen_thr`, `loss.masking.FROZEN_THR`), so the kernels do not import
the loss masking.

`load` expands `#include "..."` lines itself: cupy's compile cache keys on the
source text, and an include resolved by NVRTC would let an edited header reuse a
stale cached binary.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from alg_decoder.gpu.kernels.common import BWARP, LLR_MAX, N_WARPS, PIN_INF

if TYPE_CHECKING:
    from alg_decoder.gpu.kernels.quant import MessageQuant, SweepQuant

CUDA_DIR = Path(__file__).resolve().parent / "cuda"
_INCLUDE = re.compile(r'^#include "([^"]+)"[ \t]*$', re.M)


@cache
def load(name: str) -> str:
    """
    Read `cuda/<name>.cuh` with its includes expanded.

    Args:
        name: file name in `cuda/`, without the `.cuh`.

    Returns:
        The text, each `#include "..."` line replaced by the file it names
        (relative to the including file), recursively.

    Raises:
        FileNotFoundError: If an included file does not exist.

    """
    return _expand(CUDA_DIR / f"{name}.cuh")


def _expand(path: Path) -> str:
    """
    Return `path`'s text, its `#include "..."` lines replaced by the files
    they name, recursively.
    """

    def include(m: re.Match[str]) -> str:
        target = (path.parent / m.group(1)).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"{path.name}: #include {m.group(1)!r} not found")
        return _expand(target).rstrip("\n")

    return _INCLUDE.sub(include, path.read_text(encoding="utf-8"))


def header(
    *,
    dc_pad: int,
    dv_pad: int,
    frozen_thr: float,
    llr_max: float,
    offset: bool,
    wide_index: bool,
    unroll: int,
    min_blocks: int,
    extra: dict[str, int | str] | None = None,
) -> str:
    """
    Write a check module's `#define`s.

    Args:
        dc_pad, dv_pad: padded check and variable degrees.
        frozen_thr: freeze threshold; a prior at or above it is a frozen
            mechanism (`BIG_LLR_THR_C`).
        llr_max: value a frozen mechanism is pinned at (`LLR_MAX_C`).
        offset: the min-sum update subtracts an offset (`CHECK_OFFSET`), as BP's.
        wide_index: 64-bit `IDX` of the `[n_mech, n_lanes]` buffers, as Relay-BP's.
        unroll: unroll factor of the edge loops (`CHECK_UNROLL`); 0 for none.
        min_blocks: launch bounds' minimum resident blocks per SM (`CHECK_MIN_BLOCKS`).
        extra: further `#define`s, name to value (`VAR_WARPS`, fixed-point
            constants).

    Returns:
        The `#define` lines, newline-terminated.

    """
    lines = [
        f"#define DC_PAD {int(dc_pad)}",
        f"#define DV_PAD {int(dv_pad)}",
        f"#define BW {BWARP}",
        f"#define N_WARPS {N_WARPS}",
        f"#define BIG_LLR_THR_C {float(frozen_thr)}f",
        f"#define LLR_MAX_C {float(llr_max)}f",
        # a frozen mechanism is pinned at LLR_MAX_C, never re-synced
        "#define FROZEN(p) ((p) >= BIG_LLR_THR_C)",
        f"#define CHECK_OFFSET {1 if offset else 0}",
        "#define IDX(i) ((long long)(i))" if wide_index else "#define IDX(i) (i)",
        f'#define CHECK_UNROLL _Pragma("unroll {int(unroll)}")'
        if unroll
        else "#define CHECK_UNROLL",
        f"#define CHECK_MIN_BLOCKS {int(min_blocks)}",
        # Relay-BP's memory term: a variable's bias at the start of an iteration
        "#define MEMORY_BIAS(g, p0, m) ((1.0f - (g)) * (p0) + (g) * (m))",
    ]
    for k, v in (extra or {}).items():
        lines.append(f"#define {k} {v}")
    return "\n".join(lines) + "\n"


def _cat(*names: str) -> str:
    """Concatenate the `cuda/` files `names`, each between blank lines."""
    return "".join("\n" + load(n).strip("\n") + "\n" for n in names)


# BP.

#: BP's base module: the residual count, buffer zeroing, the hard decision.
BP_BASE = _cat("residual", "bp")
#: BP's latch: its own module, compiled only when the latch is on.
BP_LATCH = _cat("bp_latch")


def bp_source(
    dc_pad: int, dv_pad: int, *, frozen_thr: float, remove_frozen: bool
) -> str:
    """
    Assemble BP's per-graph module: min-sum with offset, sum-product, re-sync.

    Args:
        dc_pad: padded check degree.
        dv_pad: padded variable degree.
        frozen_thr: freeze threshold (`header`).
        remove_frozen: pin a frozen mechanism at PIN_INF, which removes it from
            its checks, instead of LLR_MAX.

    Returns:
        The module's source.

    """
    defs = header(
        dc_pad=dc_pad,
        dv_pad=dv_pad,
        frozen_thr=frozen_thr,
        llr_max=PIN_INF if remove_frozen else LLR_MAX,
        offset=True,
        wide_index=False,
        unroll=0,
        min_blocks=2,
    )
    return defs + _cat("check_min_sum", "check_sum_product", "bp_resync")


# Relay BP.

#: Relay-BP's base module: the residual count, the correction weight, the leg
#: selection.
RELAY_BASE = _cat("residual", "relay")
#: Relay-BP's per-leg latch, compiled only when the latch is on.
RELAY_LATCH = _cat("relay_latch")
#: Relay-BP's check kernel's `__launch_bounds__` minimum resident blocks per SM.
RELAY_MIN_BLOCKS = 1


def relay_source(
    dc_pad: int,
    dv_pad: int,
    *,
    frozen_thr: float,
    var_warps: int,
    remove_frozen: bool,
    quant: MessageQuant | None = None,
) -> str:
    """
    Assemble Relay-BP's per-graph module: min-sum, re-sync, memory term.

    With `quant` the module also holds the fixed-point macros (`quant.cuh`),
    which turn on the kernels' `#ifdef QUANT_STEP` lines, and the priors'
    rounding (`relay_quant.cuh`).

    Args:
        dc_pad, dv_pad: padded check and variable degrees.
        frozen_thr: freeze threshold (`header`).
        var_warps: warps per block of the per-variable kernels.
        remove_frozen: pin a frozen mechanism at PIN_INF instead of LLR_MAX.
        quant: fixed-point messages; None for float.

    Returns:
        The module's source.

    """
    extra: dict[str, int | str] = {"VAR_WARPS": int(var_warps)}
    files = ["check_min_sum", "relay_var"]
    if quant is not None:
        extra.update(quant.defines(frozen_thr))
        files = ["quant", *files, "relay_quant"]
    defs = header(
        dc_pad=dc_pad,
        dv_pad=dv_pad,
        frozen_thr=frozen_thr,
        llr_max=PIN_INF if remove_frozen else LLR_MAX,
        offset=False,
        wide_index=True,
        unroll=4,
        min_blocks=RELAY_MIN_BLOCKS,
        extra=extra,
    )
    return defs + _cat(*files)


# The ladder sweep.

#: The sweep's clip on the extrinsics it reads and the messages it computes:
#: `LLR_MAX` of `cpu/kernels/ladder_rules.h`.
SWEEP_LLR_MAX = 20.0
#: The sweep's mechanisms (`sweep.cuh`'s sections), in the order their kernel
#: arguments follow the plain ones, and the suffix each adds to the kernel names.
SWEEP_MECHANISMS = {"soft": "_soft", "patch": "_patched"}


class SweepWidths(NamedTuple):
    """
    Widths a sweep module's per-thread arrays are compiled to.

    A factor graph's maxima (`sweep.sweep_widths`), each at least what a C
    array needs.

    Attributes:
        max_rounds: Most rounds of a chain wire (at least 2).
        chain_members: Most members of one round of a chain wire.
        one_members: Most members of a one-round wire.
        max_dummy: Most mechanisms of one member.

    """

    max_rounds: int
    chain_members: int
    one_members: int
    max_dummy: int


def sweep_mechanisms(mechanisms: Iterable[str]) -> tuple[str, ...]:
    """
    Put sweep mechanisms in composition order.

    Args:
        mechanisms: names of `SWEEP_MECHANISMS`, in any order.

    Returns:
        The names in `SWEEP_MECHANISMS`' order.

    Raises:
        ValueError: If a name is not a known mechanism or is named twice.

    """
    names = tuple(mechanisms)
    for n in names:
        if n not in SWEEP_MECHANISMS:
            raise ValueError(
                f"no sweep mechanism {n!r}; known: {sorted(SWEEP_MECHANISMS)}"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"a sweep mechanism named twice: {names}")
    return tuple(n for n in SWEEP_MECHANISMS if n in names)


def sweep_kernel_names(mechanisms: Iterable[str] = ()) -> tuple[str, str]:
    """
    Name the two kernels of a sweep with `mechanisms`.

    Args:
        mechanisms: names of `SWEEP_MECHANISMS`.

    Returns:
        `(chain kernel, one-round kernel)`, e.g.
        `("chain_sweep_soft_patched", "one_round_sweep_soft_patched")`.

    Raises:
        ValueError: As `sweep_mechanisms`.

    """
    suffix = "".join(SWEEP_MECHANISMS[n] for n in sweep_mechanisms(mechanisms))
    return f"chain_sweep{suffix}", f"one_round_sweep{suffix}"


def sweep_source(
    widths: SweepWidths,
    mechanisms: Iterable[str] = (),
    *,
    frozen_thr: float,
    quant: SweepQuant | None = None,
) -> str:
    """
    Assemble the ladder sweep: `sweep.cuh` with its widths, section flags
    and kernel names defined.

    Args:
        widths: the per-thread arrays' widths, a graph's maxima.
        mechanisms: names of `SWEEP_MECHANISMS` to compile in.
        frozen_thr: freeze threshold (`SOFT_THR`); a prior below it is live.
        quant: fixed-point sweep, which defines `sweep.cuh`'s `SWEEP_QUANT`
            section and the kernel `sweep_quant_probe`; None for float.

    Returns:
        The module's source.

    Raises:
        ValueError: If a width is below 2 rounds or 1 entry, or as
            `sweep_mechanisms`.

    """
    names = sweep_mechanisms(mechanisms)
    w = SweepWidths(*(int(x) for x in widths))
    if w.max_rounds < 2 or min(w.chain_members, w.one_members, w.max_dummy) < 1:
        raise ValueError(f"sweep widths {w}: 2 rounds and 1 entry at least")
    chain, one = sweep_kernel_names(names)
    defs = [
        f"#define MAX_ROUNDS      {w.max_rounds}",
        f"#define CHAIN_MEMBERS   {w.chain_members}",
        f"#define ONE_MEMBERS     {w.one_members}",
        f"#define MAX_DUMMY       {w.max_dummy}",
        f"#define SOFT_THR        {float(frozen_thr)!r}f",
        f"#define SWEEP_SOFT      {int('soft' in names)}",
        f"#define SWEEP_PATCH     {int('patch' in names)}",
        f"#define CHAIN_SWEEP     {chain}",
        f"#define ONE_ROUND_SWEEP {one}",
    ]
    if quant is not None:
        defs += [f"#define {k} {v}" for k, v in quant.defines().items()]
    return "\n".join(defs) + "\n" + _cat("sweep")


__all__ = [
    "BP_BASE",
    "BP_LATCH",
    "CUDA_DIR",
    "RELAY_BASE",
    "RELAY_LATCH",
    "RELAY_MIN_BLOCKS",
    "SWEEP_LLR_MAX",
    "SWEEP_MECHANISMS",
    "SweepWidths",
    "bp_source",
    "header",
    "load",
    "relay_source",
    "sweep_kernel_names",
    "sweep_mechanisms",
    "sweep_source",
]
