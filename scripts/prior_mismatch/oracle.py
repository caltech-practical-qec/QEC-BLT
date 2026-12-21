"""
Per-shot decoder priors from a shot's known losses: the oracle arms.

Every oracle arm decodes on our columns with the ladder off, told where the
atoms were lost; the arms differ in the Pauli priors alone:

- a mechanism of a shot's true locations takes its static prior (`cond_llr`;
  at exactly 1/2 BP cannot break ties); every other loss mechanism is frozen;
- a FINITELY SHIFTED class's Pauli mechanisms take `exact + m x (ours -
  exact)` in LLR, the exact value being ours rescaled so that the class fires
  at the exact probability (`scale_class`);
- a PHANTOM class's Pauli mechanisms take `k` times our probability; `k = 0`
  freezes them, as the exact model does.

`(m, k) = (0, 0)` is the exact model on our columns, `(1, 1)` is ours. A live
LLR is capped below the decoder's frozen threshold; at large m some priors
pass 1/2.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch.model import xor_all

if TYPE_CHECKING:
    from scripts.prior_mismatch.census import Point, Shot

#: A frozen mechanism's LLR and the largest live one: the decoder's
#: `alg_decoder.loss.masking.BIG_LLR` and a value under its `FROZEN_THR` (18).
Array = npt.NDArray[Any]
BIG_LLR = 20.0
LIVE_MAX = 17.0


def llr_of(p: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The channel LLR `log((1 - p) / p)`."""
    q = np.asarray(p, dtype=np.float64)
    llr: npt.NDArray[np.float64] = np.log1p(-q) - np.log(q)
    return llr


def scale_class(p: npt.NDArray[np.float64], target: float) -> npt.NDArray[np.float64]:
    """
    Scale the mechanisms of one class by a common factor so that, combined as
    independent events, they fire with probability `target`.

    Args:
        p: the mechanisms' probabilities.
        target: the class's probability to reach, below 1/2.

    Returns:
        The scaled probabilities.

    """
    if len(p) == 1:
        return np.array([target])
    want = np.log1p(-2 * target)
    f = target / xor_all(p)
    for _ in range(50):  # Newton on sum(log(1 - 2 f p)) = log(1 - 2 target)
        g = np.log1p(-2 * f * p).sum() - want
        step = g / (-2 * p / (1 - 2 * f * p)).sum()
        f -= step
        if abs(step) < 1e-15 * max(f, 1e-300):
            break
    return f * p


@dataclasses.dataclass(frozen=True)
class Entries:
    """
    One shot's oracle entries, the same for every arm.

    Attributes:
        locs: int64 the shot's true locations.
        shift_cols: int64 the Pauli mechanisms of its finitely shifted classes.
        shift_llr: float64 their exact LLRs.
        phantom_cols: int64 the Pauli mechanisms of its phantom classes.
        num_new: the exact model's classes ours lacks, left out: no column of
            ours can carry them.

    """

    locs: npt.NDArray[np.int64]
    shift_cols: npt.NDArray[np.int64]
    shift_llr: npt.NDArray[np.float64]
    phantom_cols: npt.NDArray[np.int64]
    num_new: int = 0


def entries(point: Point, shot: Shot, allow_new: bool = False) -> Entries:
    """
    Build one shot's entries.

    Args:
        point: the circuit.
        shot: the shot's two models.
        allow_new: keep a shot whose exact model has a class ours lacks,
            leaving that class out and counting it in `num_new` (the exact
            arm is then exact only up to it).

    Returns:
        The entries.

    Raises:
        AssertionError: If the exact model has a class ours lacks and
            `allow_new` is off, or a class's mechanisms do not combine to our
            probability.

    """
    shift = point.shift(shot)
    if shift.new and not allow_new:
        raise AssertionError(
            f"{len(shift.new)} classes of the exact model are not ours"
        )
    p_ours = point.model.pauli_p
    cols: list[int] = []
    exact: list[float] = []
    for r, (q, p) in shift.changed.items():
        js = shot.classes[r]
        if abs(xor_all(p_ours[js]) - q) > 1e-9 * q:
            raise AssertionError(f"class {r:#x}: its mechanisms do not combine to ours")
        cols += js
        exact += llr_of(scale_class(p_ours[js], p)).tolist()
    phantom = [j for r in shift.vanished for j in shot.classes[r]]
    return Entries(
        np.asarray(shot.locs, np.int64),
        np.asarray(cols, np.int64),
        np.asarray(exact, np.float64),
        np.asarray(phantom, np.int64),
        len(shift.new),
    )


def _csr(parts: list[Array], dtype: Any) -> tuple[Array, Array]:
    ptr = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    flat = np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)
    return ptr, flat


@dataclasses.dataclass(frozen=True)
class Block:
    """
    A batch of shots' entries, each list in CSR over the shots.

    Attributes:
        loc_ptr, locs: the true locations.
        shift_ptr, shift_cols, shift_llr: the finitely shifted mechanisms and
            their exact LLRs.
        phantom_ptr, phantom_cols: the phantom mechanisms.

    """

    loc_ptr: Array
    locs: Array
    shift_ptr: Array
    shift_cols: Array
    shift_llr: Array
    phantom_ptr: Array
    phantom_cols: Array

    @classmethod
    def of(cls, shots: list[Entries]) -> Block:
        """Stack the shots' entries."""
        loc_ptr, locs = _csr([e.locs for e in shots], np.int64)
        shift_ptr, shift_cols = _csr([e.shift_cols for e in shots], np.int64)
        _, shift_llr = _csr([e.shift_llr for e in shots], np.float64)
        phantom_ptr, phantom_cols = _csr([e.phantom_cols for e in shots], np.int64)
        return cls(
            loc_ptr, locs, shift_ptr, shift_cols, shift_llr, phantom_ptr, phantom_cols
        )

    @property
    def num_shots(self) -> int:
        """The number of shots."""
        return len(self.loc_ptr) - 1

    def arrays(self) -> dict[str, Array]:
        """The fields by name, to save beside a block's shots."""
        return dataclasses.asdict(self)

    @classmethod
    def load(cls, arrays: Any) -> Block:
        """The block saved as `arrays` (a mapping with at least its fields)."""
        return cls(**{f.name: arrays[f.name] for f in dataclasses.fields(cls)})

    def take(self, lo: int, hi: int) -> Block:
        """The shots `lo` to `hi - 1` as a block of their own."""

        def cut(ptr: Array, *flat: Array) -> tuple[Array, ...]:
            a, b = int(ptr[lo]), int(ptr[min(hi, self.num_shots)])
            return (ptr[lo : hi + 1] - a, *(f[a:b] for f in flat))

        loc_ptr, locs = cut(self.loc_ptr, self.locs)
        shift_ptr, cols, llr = cut(self.shift_ptr, self.shift_cols, self.shift_llr)
        phantom_ptr, phantom = cut(self.phantom_ptr, self.phantom_cols)
        return Block(loc_ptr, locs, shift_ptr, cols, llr, phantom_ptr, phantom)

    def select(self, rows: npt.ArrayLike) -> Block:
        """The shots `rows`, in that order, as a block of their own."""
        rows = np.asarray(rows, dtype=np.int64)

        def pick(ptr: Array, *flat: Array) -> tuple[Array, ...]:
            count = ptr[rows + 1] - ptr[rows]
            new_ptr = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
            # each shot's entries: its start, repeated, plus 0, 1, ...
            at = np.repeat(ptr[rows] - new_ptr[:-1], count) + np.arange(new_ptr[-1])
            return (new_ptr, *(f[at] for f in flat))

        loc_ptr, locs = pick(self.loc_ptr, self.locs)
        shift_ptr, cols, llr = pick(self.shift_ptr, self.shift_cols, self.shift_llr)
        phantom_ptr, phantom = pick(self.phantom_ptr, self.phantom_cols)
        return Block(loc_ptr, locs, shift_ptr, cols, llr, phantom_ptr, phantom)

    def priors(self, ctx: Any, m: float, k: float) -> npt.NDArray[np.float32]:
        """
        Build the per-shot priors of arm `(m, k)`.

        Args:
            ctx: the circuit's `DemContext`.
            m: the finite shifts' multiple of our mismatch (0: exact, 1: ours).
            k: the phantoms' multiple of our probability (0: frozen, 1: ours).

        Returns:
            float32 `[n_shots, n_mech]` channel LLRs in the DEM's mechanism
            order.

        Raises:
            ValueError: If `k` takes a phantom's probability to 1 or above.

        """
        n, n_p = self.num_shots, int(ctx.num_mech_pauli)
        ours = np.asarray(ctx.pauli_llr, dtype=np.float32)
        llr = np.empty((n, int(ctx.num_mech)), dtype=np.float32)
        llr[:, :n_p] = ours
        llr[:, n_p:] = BIG_LLR
        # the true locations' mechanisms, at their static prior
        start = np.asarray(ctx.loc_mech_start, np.int64)[self.locs]
        count = np.asarray(ctx.loc_mech_end, np.int64)[self.locs] - start
        row_of_loc = np.repeat(np.arange(n), np.diff(self.loc_ptr))
        edge = np.repeat(start - np.cumsum(count) + count, count) + np.arange(
            count.sum()
        )
        mech = np.asarray(ctx.mech_of_edge, np.int64)[edge]
        llr[np.repeat(row_of_loc, count), n_p + mech] = np.asarray(
            ctx.cond_llr, np.float32
        )[mech]
        # the finitely shifted classes
        rows = np.repeat(np.arange(n), np.diff(self.shift_ptr))
        if m != 1:  # m = 1 leaves ours, bit for bit
            o = ours[self.shift_cols].astype(np.float64)
            moved = self.shift_llr + m * (o - self.shift_llr)
            llr[rows, self.shift_cols] = np.minimum(moved, LIVE_MAX)
        # the phantoms
        rows = np.repeat(np.arange(n), np.diff(self.phantom_ptr))
        if k == 0:
            llr[rows, self.phantom_cols] = BIG_LLR
        elif k != 1:
            p = k * np.asarray(ctx.pauli_p, np.float64)[self.phantom_cols]
            if (p >= 1).any():
                raise ValueError(f"k = {k} takes a phantom's probability to 1")
            llr[rows, self.phantom_cols] = np.minimum(llr_of(p), LIVE_MAX)
        return llr
