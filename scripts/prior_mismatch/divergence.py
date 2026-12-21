"""
How far our model of a shot is from the exact one: KL, total variation.

Both models are products of independent classes (`gauge.Shift`). A FINITE SHIFT is a
class both hold, ours at `q` and the exact model at `p`. A PHANTOM is a class only ours
holds. A NEW class is one only the exact model holds: KL is then infinite, and a sample
of the exact model in which one fires counts in full toward the total variation.

- KL(exact || ours) is exact, a sum over classes.
- TV is estimated as `E_exact[(1 - ours/exact)_+]` over samples of the exact model and
  bracketed by the exact Bhattacharyya coefficient BC: `1 - BC <= TV <= sqrt(1 - BC^2)`.
- The phantoms alone give `TV = 1 - prod(1 - q)` exactly; the finite shifts alone are
  estimated by sampling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from scripts.prior_mismatch.gauge import Shift

#: Samples of the exact model per total-variation estimate.
N_MC = 4000


def of(shift: Shift, rng: np.random.Generator, n_mc: int = N_MC) -> dict[str, Any]:
    """
    Measure one shot's `Shift`.

    Args:
        shift: the exact model against ours.
        rng: the generator of the total-variation samples.
        n_mc: samples of the exact model.

    Returns:
        The class counts (`n_changed`, `n_phantom`, `n_new`), `phantom_mass`
        and `new_mass`, `kl` with its parts `kl_shift` and `kl_phantom`
        (nats; `kl` is infinite with a new class), `tv` with its standard
        error `tv_se` and bounds `tv_lo`, `tv_hi`, the parts `tv_phantom`
        (exact) and `tv_shift` (estimated, `tv_shift_se`), and `delta`, the
        finite shifts' log-odds shifts.

    """
    q = np.array([v[0] for v in shift.changed.values()], dtype=np.float64)
    p = np.array([v[1] for v in shift.changed.values()], dtype=np.float64)
    ph = np.array(list(shift.vanished.values()), dtype=np.float64)
    delta = np.log(p / (1 - p)) - np.log(q / (1 - q))
    kl_shift = float((p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))).sum())
    log_keep = float(np.log1p(-ph).sum())  # log P_ours(no phantom fires)
    log_bc = float(np.log(np.sqrt(p * q) + np.sqrt((1 - p) * (1 - q))).sum())
    bc = float(np.exp(log_bc + 0.5 * log_keep))
    # log(ours / exact) of a sample x of the exact model: sum over the finite
    # shifts of x a + (1 - x) b, plus log_keep (the exact model fires no phantom)
    a, b = np.log(q / p), np.log((1 - q) / (1 - p))
    x = rng.random((n_mc, len(p))) < p
    log_ratio = b.sum() + x @ (a - b)
    tv_s = np.clip(1 - np.exp(log_ratio + log_keep), 0, None)
    tv_f = np.clip(1 - np.exp(log_ratio), 0, None)
    # a new class: ours gives 0 to every sample of the exact model that fires one
    new = np.array(list(shift.new.values()), dtype=np.float64)
    p_none = float(np.exp(np.log1p(-new).sum()))  # P_exact(no new class fires)
    bc *= float(np.sqrt(p_none))
    return {
        "n_changed": len(p),
        "n_phantom": len(ph),
        "n_new": len(shift.new),
        "phantom_mass": float(ph.sum()),
        "new_mass": float(sum(shift.new.values())),
        "kl_shift": kl_shift,
        "kl_phantom": -log_keep,
        "kl": kl_shift - log_keep if not shift.new else float("inf"),
        "tv": float(1 - p_none + p_none * tv_s.mean()),
        "tv_se": float(p_none * tv_s.std() / np.sqrt(n_mc)),
        "tv_lo": 1 - bc,
        "tv_hi": float(np.sqrt(max(0.0, 1 - bc * bc))),
        "tv_phantom": float(-np.expm1(log_keep)),
        "tv_shift": float(tv_f.mean()),
        "tv_shift_se": float(tv_f.std() / np.sqrt(n_mc)),
        "delta": delta,
    }
