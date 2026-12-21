"""
Whether a loss circuit's first and last body units match the body.

A body unit at either end can have the body's Pauli DEM but loss mechanisms
whose probabilities conditioned on the wire's loss flag differ. On the one-bit
teleportation gadget, a data wire's loss reaches one unit past its own, and the
first data code instance is prepared at the circuit's start rather than in a
gadget, so its wire has fewer loss locations, each likelier. QEC-Atom sizes its
prologue and epilogue on the loss layer as well as the Pauli layer, which puts
such a unit in the prologue. `boundary_body_units` measures this from the DEM,
and `alg_decoder.problem.check_boundary_units` refuses a structure where it
finds such a unit.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext

#: A loss mechanism's unit-relative signature: its loss flag's measurement
#: relative to the unit's first measurement, and its rounded conditional LLR.
_Signature = tuple[int, float]

#: Decimals conditional LLRs are rounded to before comparison; the differences
#: sought are tenths.
DECIMALS = 4


def unit_signatures(
    ctx: DemContext,
    unit_meas: npt.ArrayLike,
    unit_detectors: npt.ArrayLike,
) -> list[Counter[_Signature]]:
    """
    Each unit's loss mechanisms in unit-relative coordinates.

    A loss mechanism belongs to the unit of its earliest detector; its
    signature is its loss flag's measurement relative to the unit's first
    measurement, and its conditional LLR given its wire is lost.

    Args:
        ctx: The DEM's context.
        unit_meas: Each unit's first measurement, then the total
            (`alg_decoder.problem.unit_cuts`): unit 0 the prologue, the
            last the epilogue.
        unit_detectors: Each unit's first detector, then the total.

    Returns:
        One multiset of `(relative flag measurement, rounded conditional LLR)`
        per unit, in unit order.

    Raises:
        ValueError: On unit boundaries that do not match the context's
            detector and measurement counts.

    """
    first_meas = np.asarray(unit_meas, dtype=np.int64)
    det = np.asarray(unit_detectors, dtype=np.int64)
    if first_meas.size != det.size or first_meas.size < 2:
        raise ValueError(
            f"{first_meas.size} measurement and {det.size} detector boundaries: "
            "one more of each than there are units, and at least one unit"
        )
    if int(det[-1]) != int(ctx.num_detectors) or int(first_meas[-1]) != int(
        ctx.num_measurements
    ):
        raise ValueError(
            f"units cover {int(det[-1])} detectors and {int(first_meas[-1])} "
            f"measurements; the DEM has {int(ctx.num_detectors)} and "
            f"{int(ctx.num_measurements)}"
        )
    n_units = first_meas.size - 1
    n_p = int(ctx.num_mech_pauli)
    H = ctx.H_csr.tocsc()
    ptr = H.indptr[n_p:]
    first = np.full(ptr.size - 1, -1, dtype=np.int64)
    has = np.diff(ptr) > 0
    first[has] = H.indices[ptr[:-1][has]]  # rows sorted: the earliest detector
    owner = np.searchsorted(det, first, side="right") - 1
    meas = np.asarray(ctx.mech_meas, dtype=np.int64)
    cond = np.round(np.asarray(ctx.cond_llr, dtype=np.float64), DECIMALS)
    out: list[Counter[_Signature]] = [Counter() for _ in range(n_units)]
    for u, m, c in zip(owner[has], meas[has], cond[has], strict=True):
        out[int(u)][(int(m - first_meas[u]), float(c))] += 1
    return out


def boundary_body_units(
    ctx: DemContext,
    unit_meas: npt.ArrayLike,
    unit_detectors: npt.ArrayLike,
) -> tuple[int, int]:
    """
    Count the body units at each end whose loss signatures differ from the body.

    The body's signature is the middle body unit's (`unit_signatures`). From
    each end, differing body units are counted up to the first that agrees.

    Args:
        ctx: A DEM context with loss.
        unit_meas: Each unit's first measurement, then the total.
        unit_detectors: Each unit's first detector, then the total.

    Returns:
        `(lead, tail)`, both 0 on QEC-Atom's structure; `(0, 0)` with fewer
        than three body units.

    Raises:
        ValueError: When the middle body unit agrees with neither neighbor.

    """
    sig = unit_signatures(ctx, unit_meas, unit_detectors)
    body = sig[1:-1]
    k = len(body)
    if k < 3:
        return 0, 0
    mid = k // 2
    ref = body[mid]
    if body[mid - 1] != ref and body[mid + 1] != ref:
        raise ValueError(
            f"the middle body unit ({mid + 1} of {k}) agrees with neither "
            "neighbor: no steady body to size the boundaries against"
        )
    lead = next(i for i in range(k) if body[i] == ref)
    tail = next(i for i in range(k) if body[k - 1 - i] == ref)
    return lead, tail


__all__ = ["DECIMALS", "boundary_body_units", "unit_signatures"]
