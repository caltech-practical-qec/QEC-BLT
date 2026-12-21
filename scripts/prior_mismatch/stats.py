"""
Paired statistics for two arms decoded on the same shots.

`discordant` counts the shots only one of two arms fails on, and `mcnemar` is
the exact two-sided test on those counts under "a failure on either arm is
equally likely". `wilson` is the 95% interval of one arm's rate (QEC-Atom's).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from qec_atom.evaluation.metrics import wilson_interval


def wilson(failures: int, shots: int) -> tuple[float, float]:
    """
    Give the 95% Wilson interval of `failures` out of `shots`.

    Args:
        failures: the failed shots.
        shots: the shots.

    Returns:
        `(low, high)`.

    """
    low, high = wilson_interval(failures, shots)
    return float(low), float(high)


def discordant(a: npt.ArrayLike, b: npt.ArrayLike) -> tuple[int, int]:
    """
    Count the shots only one of two arms fails on.

    Args:
        a: bool `[shots]` the first arm's failures.
        b: bool `[shots]` the second arm's, on the same shots.

    Returns:
        `(only_a, only_b)`.

    """
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    return int((x & ~y).sum()), int((y & ~x).sum())


def mcnemar(only_a: int, only_b: int) -> float:
    """
    Give the exact two-sided p of discordant counts.

    Args:
        only_a: the shots only the first arm fails on.
        only_b: the shots only the second arm fails on.

    Returns:
        The p-value; 1.0 when there is no discordant shot.

    """
    if only_a + only_b == 0:
        return 1.0
    from scipy.stats import binomtest

    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)
