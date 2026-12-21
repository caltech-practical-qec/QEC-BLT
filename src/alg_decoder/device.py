"""The compute device, as the decode code needs it."""

from __future__ import annotations

import sys


def free_device_memory() -> None:
    """
    Collect garbage and return cupy's pooled blocks to the device.

    A no-op where cupy was never imported, so a CPU-only process opens no
    CUDA context.
    """
    import gc

    gc.collect()
    cupy = sys.modules.get("cupy")
    if cupy is None:
        return
    try:
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001 # e.g. cudaErrorNoDevice on a CPU host
        pass


__all__ = ["free_device_memory"]
