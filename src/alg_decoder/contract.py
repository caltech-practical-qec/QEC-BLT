"""
The constants the kernels are compiled with or bounded by.

The ladder's widths are not fixed here: the CPU sweep sizes its scratch from the
factor graph, and the GPU sweep compiles to the graph's maxima under the ceilings
below (`check_gpu_widths`). The frozen convention lives in `loss.masking`.
"""

from __future__ import annotations

#: The ceiling of what the ladder (and a scaled or jittered prior) writes into
#: an active loss mechanism's prior: below `loss.masking.FROZEN_THR`, so a
#: mechanism the ladder merely believes unlikely never reads as frozen.
LADDER_MAX_OUT = 17.0
#: The C kernels' check-degree bound (`checkserial_bp.c` MAX_DEG).
MAX_CHECK_DEG = 4096
#: The GPU sweep's ceilings: a wider graph is refused (`check_gpu_widths`),
#: never truncated. Generous values, not measured. The most rounds of one
#: wire ...
GPU_MAX_ROUNDS = 256
#: ... the most members of one round ...
GPU_MAX_MEMBERS = 64
#: ... and the most mechanisms of one member (a dummy's edges).
GPU_MAX_DUMMY = 64


def check_gpu_widths(max_rounds: int, max_members: int, max_dummy: int) -> None:
    """
    Refuse a factor graph wider than one GPU sweep thread holds.

    Args:
        max_rounds: the most rounds of one wire.
        max_members: the most members of one round.
        max_dummy: the most mechanisms of one member.

    Raises:
        ValueError: If a width exceeds its ceiling.

    """
    for name, width, ceiling in (
        ("rounds of one wire", max_rounds, GPU_MAX_ROUNDS),
        ("members of one round", max_members, GPU_MAX_MEMBERS),
        ("mechanisms of one member", max_dummy, GPU_MAX_DUMMY),
    ):
        if int(width) > ceiling:
            raise ValueError(
                f"the factor graph has {int(width)} {name}, above the GPU sweep's "
                f"ceiling of {ceiling} (contract.py): one thread holds its arrays. "
                "Decode it on the CPU stages, or raise the ceiling once the GPU "
                "has been measured at that width"
            )


__all__ = [
    "GPU_MAX_DUMMY",
    "GPU_MAX_MEMBERS",
    "GPU_MAX_ROUNDS",
    "MAX_CHECK_DEG",
    "check_gpu_widths",
]
