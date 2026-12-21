"""
The C kernel and its ctypes binding: check-serial BP and the ladder sweeps,
compiled into one per-machine `libcheckserial_bp.so` (rebuild after any `.c` or
`.h` edit). The BP legs that call it are in `alg_decoder.cpu.bp`.
"""

from .checkserial_bp import alpha_schedule

__all__ = ["alpha_schedule"]
