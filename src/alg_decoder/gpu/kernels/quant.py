"""
Fixed-point formats emulated in float: Relay-BP messages and the loss sweep.

Every stored value is a multiple of one step, saturated at a word's largest
magnitude. `MessageQuant` has two words:

- **message word** (`bits`, `step`): a stored check-to-variable message and the
  variable-to-check value a check reads.
- **posterior word** (`posterior_bits`, step `step / 2^fraction_bits`): a
  posterior, the relay's per-iteration bias, and a live prior. A live prior
  saturates at the last level below the freeze threshold.

Under a `MessageQuant` alone the loss sweep's arithmetic, the memory strengths
and the correction weight stay in float. `SweepQuant` puts the sweep in fixed
point (`cuda/sweep.cuh`'s `SWEEP_QUANT` section) and `round_strength` puts the
memory strengths on a grid.

A frozen mechanism's pin is a flag, never rounded, and a live prior stays below
the freeze threshold, so rounding never freezes a mechanism. The kernel side is
`cuda/quant.cuh` and `cuda/relay_quant.cuh`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

#: A value at or above this is a pin (a deleted mechanism's posterior), never
#: rounded. Below `common.PIN_INF`, above any word's range.
PIN = 1e19
#: The largest float32 the kernels' saturation constants may be.
_FLOAT_MAX = 3.0e38


@dataclass(frozen=True)
class MessageQuant:
    """
    A fixed-point format of the relay's messages.

    Attributes:
        bits: the message word's width, sign included.
        step: one level of the message word, in LLR.
        posterior_bits: the posterior word's width, sign and fraction
            included.
        fraction_bits: the binary places the posterior word has below a
            message level: its step is `step / 2^fraction_bits`.

    Raises:
        ValueError: If the widths, fraction or step are invalid.

    """

    bits: int
    step: float
    posterior_bits: int
    fraction_bits: int = 0

    def __post_init__(self) -> None:
        if self.fraction_bits < 0:
            raise ValueError(
                f"posterior_fraction_bits {self.fraction_bits} must be 0 or more"
            )
        if self.bits < 2 or self.posterior_bits < self.bits + self.fraction_bits:
            raise ValueError(
                f"message_bits {self.bits} must be 2 or more and posterior_bits "
                f"{self.posterior_bits} at least that and the fraction's "
                f"{self.fraction_bits}"
            )
        if not 0.0 < self.step < float("inf"):
            raise ValueError(f"message_step {self.step} must be positive and finite")

    @staticmethod
    def _top(bits: int, step: float) -> float:
        """The largest magnitude of a word, as a float32 the kernels can hold."""
        return float(np.float32(min((2 ** (bits - 1) - 1) * step, _FLOAT_MAX)))

    @property
    def message_max(self) -> float:
        """The message word's largest magnitude, in LLR."""
        return self._top(self.bits, self.step)

    @property
    def posterior_step(self) -> float:
        """One level of the posterior word, in LLR."""
        return float(self.step) / 2.0**self.fraction_bits

    @property
    def posterior_max(self) -> float:
        """The posterior word's largest magnitude, in LLR."""
        return self._top(self.posterior_bits, self.posterior_step)

    def live_max(self, frozen_thr: float) -> float:
        """
        Give the largest live prior: the posterior grid's last level below the
        freeze threshold.

        Args:
            frozen_thr: the freeze threshold.

        Returns:
            The value, in LLR, a float32 below `frozen_thr`.

        """
        step = self.posterior_step
        below = float(np.nextafter(np.float32(frozen_thr), np.float32(0.0)))
        level = float(np.float32(np.floor(below / step) * step))
        while level >= frozen_thr:  # the product rounded up to the threshold
            level = float(np.nextafter(np.float32(level), np.float32(0.0)))
        return min(self.posterior_max, level)

    def defines(self, frozen_thr: float) -> dict[str, str]:
        """
        Give the `#define`s `cuda/quant.cuh` reads.

        Args:
            frozen_thr: the freeze threshold.

        Returns:
            Name to value, float32 literals.

        """

        def lit(x: float) -> str:
            return f"{float(np.float32(x))!r}f"

        return {
            "QUANT_STEP": lit(self.step),
            "QUANT_POST_STEP": lit(self.posterior_step),
            "QUANT_MSG_MAX": lit(self.message_max),
            "QUANT_POST_MAX": lit(self.posterior_max),
            "QUANT_LIVE_MAX": lit(self.live_max(frozen_thr)),
            "QUANT_PIN": lit(PIN),
        }

    def round_prior(
        self, llr: npt.ArrayLike, frozen_thr: float
    ) -> npt.NDArray[np.float32]:
        """
        Round priors on the host as `quant_prior_in` does.

        A live prior goes to the posterior grid, magnitude at most `live_max`;
        a frozen one (at or above the threshold) is kept.

        Args:
            llr: float32 priors, any shape.
            frozen_thr: the freeze threshold.

        Returns:
            The rounded priors, float32.

        """
        x = np.asarray(llr, dtype=np.float32)
        step = np.float32(self.posterior_step)
        top = np.float32(self.live_max(frozen_thr))
        q = np.clip(step * np.rint(x / step), -top, top)
        out: npt.NDArray[np.float32] = np.where(x >= frozen_thr, x, q).astype(
            np.float32
        )
        return out

    def on_grid(self, x: Any, *, posterior: bool = False) -> npt.NDArray[np.bool_]:
        """
        Tell which values are multiples of the step within the word's range.

        Args:
            x: values, any shape.
            posterior: the posterior word (a posterior, a bias, a live
                prior); else the message word.

        Returns:
            bool, `x`'s shape.

        """
        v = np.asarray(x, dtype=np.float64)
        top = self.posterior_max if posterior else self.message_max
        level = v / float(np.float32(self.posterior_step if posterior else self.step))
        ok: npt.NDArray[np.bool_] = (np.abs(level - np.rint(level)) < 1e-3) & (
            np.abs(v) <= top * (1 + 1e-6)
        )
        return ok


#: A value at or below this is an impossible state of the sweep (its rules'
#: `NEG_INF`, a log of 0): a flag, never rounded or saturated.
SWEEP_NEG_INF = -1e30
#: `SweepQuant.table`: every correction-table entry that does not round to 0.
FULL_TABLE = -1


@dataclass(frozen=True)
class SweepQuant:
    """
    A fixed-point format of the loss sweep (`cuda/sweep.cuh`'s `SWEEP_QUANT`).

    Every value the sweep stores or passes is a multiple of `step` saturated at
    the word's top, and every two-term log-sum-exp is max*: the larger term
    plus `log(1 + e^(-d))` at their difference d, from a table on the grid. An
    impossible state (a log of 0) is a flag.

    Attributes:
        bits: the sweep word's width, sign included.
        step: one level of the sweep word, in log units.
        table: the correction table's entries (d = 0, step, ..., (table - 1)
            step); 0 is plain max-log, `FULL_TABLE` every entry not rounding to 0.

    Raises:
        ValueError: If the width, step or table is invalid.

    """

    bits: int
    step: float
    table: int = FULL_TABLE

    def __post_init__(self) -> None:
        if self.bits < 2:
            raise ValueError(f"sweep_bits {self.bits} must be 2 or more")
        if not 0.0 < self.step < float("inf"):
            raise ValueError(f"sweep_step {self.step} must be positive and finite")
        if self.table < FULL_TABLE:
            raise ValueError(
                f"sweep_table {self.table} must be 0 or more, or {FULL_TABLE} (full)"
            )

    @property
    def top(self) -> float:
        """The sweep word's largest magnitude."""
        return MessageQuant._top(self.bits, self.step)

    @property
    def clip(self) -> float:
        """
        The sweep's clip on the grid: the largest level at most
        `SWEEP_LLR_MAX` and the word's top.
        """
        from alg_decoder.gpu.kernels.sources import SWEEP_LLR_MAX

        step = np.float32(self.step)
        cap = min(SWEEP_LLR_MAX, self.top)
        level = np.float32(np.floor(np.float32(cap) / step) * step)
        while level > cap:  # the product rounded above the cap
            level = np.nextafter(level, np.float32(0.0))
        return float(level)

    def round(self, x: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """
        Round values to the sweep word as `sq_round` does; a flag stays.

        Args:
            x: values, any shape.

        Returns:
            float32, `x`'s shape.

        """
        v = np.asarray(x, dtype=np.float32)
        step = np.float32(self.step)
        top = np.float32(self.top)
        with np.errstate(over="ignore", invalid="ignore"):
            q = np.clip(step * np.rint(v / step), -top, top).astype(np.float32)
        out: npt.NDArray[np.float32] = np.where(
            v <= np.float32(SWEEP_NEG_INF), np.float32(SWEEP_NEG_INF), q
        ).astype(np.float32)
        return out

    @property
    def table_size(self) -> int:
        """
        The correction table's entries: `table`, or with `FULL_TABLE` the
        count before the first entry that rounds to 0.
        """
        if self.table != FULL_TABLE:
            return int(self.table)
        n = 0
        while self.round(np.log1p(np.exp(-n * np.float64(self.step))))[()] != 0:
            n += 1
        return n

    def table_values(self) -> npt.NDArray[np.float32]:
        """
        The correction table: `log(1 + e^(-k step))` for k below
        `table_size`, each rounded to the grid.
        """
        k = np.arange(self.table_size, dtype=np.float32)
        d = (k * np.float32(self.step)).astype(np.float32)
        return self.round(np.log1p(np.exp(-d.astype(np.float64))))

    def max_star(self, a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """
        Combine two log weights as the fixed-point `logaddexp_f` does.

        Both are rounded to the word; a flag yields the other, else the larger
        plus the table's entry at their difference, rounded.

        Args:
            a: log weights.
            b: log weights, `a`'s shape or broadcastable.

        Returns:
            float32.

        """
        qa, qb = self.round(a), self.round(b)
        hi = np.maximum(qa, qb)
        d = np.abs(qa - qb).astype(np.float32)
        k = np.rint(d / np.float32(self.step))
        # a zero past the table's last entry: plain max-log reads only it
        table = np.append(self.table_values(), np.float32(0.0))
        with np.errstate(invalid="ignore"):
            idx = np.where(k < table.size - 1, k, table.size - 1).astype(np.int64)
        corr = table[idx]
        out = self.round(hi + corr)
        flag = np.float32(SWEEP_NEG_INF)
        out = np.where(qa <= flag, qb, np.where(qb <= flag, qa, out))
        return np.asarray(out, dtype=np.float32)

    def defines(self) -> dict[str, str]:
        """
        Give the `#define`s the sweep's `SWEEP_QUANT` section reads.

        `SQ_TABLE_D` is the table's extent, `table_size - 1/2` steps; a
        difference below it reads an entry. The full table is written as a
        float32's largest finite value, so every difference reads one.

        Returns:
            Name to value, float32 literals.

        """

        def lit(x: float) -> str:
            return f"{float(np.float32(min(x, _FLOAT_MAX)))!r}f"

        size = self.table_size if self.table != FULL_TABLE else None
        # half a step short of `size` levels: on a step that is no binary
        # fraction, a difference of `size` levels comes out a hair below it
        step = float(np.float32(self.step))
        extent = _FLOAT_MAX if size is None else (size - 0.5) * step
        return {
            "SWEEP_QUANT": "1",
            "SQ_STEP": lit(self.step),
            "SQ_MAX": lit(self.top),
            "SQ_CLIP": lit(self.clip),
            "SQ_TABLE_D": lit(extent),
        }


def round_strength(x: npt.ArrayLike, step: float) -> npt.NDArray[np.float32]:
    """
    Round memory strengths to a grid of `step`.

    Args:
        x: strengths, any shape.
        step: the grid; 0 leaves them as they are.

    Returns:
        float32, `x`'s shape.

    Raises:
        ValueError: If the step is negative or not finite.

    """
    if not 0.0 <= step < float("inf"):
        raise ValueError(f"strength_step {step} must be 0 or positive and finite")
    v = np.asarray(x, dtype=np.float32)
    if step == 0.0:
        return v
    s = np.float32(step)
    out: npt.NDArray[np.float32] = (s * np.rint(v / s)).astype(np.float32)
    return out


__all__ = [
    "FULL_TABLE",
    "PIN",
    "SWEEP_NEG_INF",
    "MessageQuant",
    "SweepQuant",
    "round_strength",
]
