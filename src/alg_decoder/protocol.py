"""
The stage contract and the steps every decode shares.

A stage's `run` takes a `ShotBatch` (the shots still unsolved and everything
needed to decode them) and returns a `StageOut` (its per-shot results and the
shots it passes on). The shared steps are `to_obs` (correction -> observables
over GF(2)), `pack_hint` / `unpack_hint` (the IP warm start) and `shot_labels`
(the per-shot label vocabulary). `BatchRecord` is one decode's per-shot record;
only tests build one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

#: The per-shot accepting-stage label's dtype: a stage's label
#: (at most 8 characters) or "none". numpy truncates a longer string silently,
#: so every array of these labels is built with this one.
ACCEPT_LABEL_DTYPE = "U8"

#: An IP warm-start hint, `pack_hint`'s `(locs, packed_correction)`: `locs` is
#: always None, the packed correction little-endian bit-packed bytes.
Hint = tuple[None, bytes]


def shot_labels(
    escalated: npt.ArrayLike,
    fail: npt.ArrayLike,
    *,
    has_gpu: bool = True,
    ip: npt.ArrayLike | None = None,
) -> tuple[list[str], dict[str, int]]:
    """
    Label each shot and count the labels.

    With GPU stages: a shot the CPU stages failed ("t3_ours_fail") or
    converged ("t3_ours_ok"), one the GPU stages accepted ("gpu_t1t2"), or one
    that failed with no CPU stage after them ("fail"); without: "cpu_ok" /
    "cpu_fail". A shot an ip stage accepted is "ip_ok", escalated but not
    counted in `t3_ours_converged`.

    Args:
        escalated: bool `[n_shots]`, True where the shot reached the CPU stages
            (an ip stage included); read only with `has_gpu`.
        fail: bool `[n_shots]`, True where no stage accepted the shot.
        has_gpu: whether the cascade has GPU stages.
        ip: bool `[n_shots]`, True where an in-cascade ip stage accepted the
            shot; None: no shot.

    Returns:
        The per-shot labels, and the counts `t3_ours` (escalated shots) and
        `t3_ours_converged` (escalated shots the CPU stages accepted).

    Raises:
        ValueError: If a shot an ip stage accepted also failed.

    """
    fail = np.asarray(fail, dtype=bool)
    ip = np.zeros(len(fail), dtype=bool) if ip is None else np.asarray(ip, bool)
    if has_gpu:
        esc = np.asarray(escalated, dtype=bool)
        methods = [
            ("t3_ours_fail" if e else "fail")
            if f
            else ("t3_ours_ok" if e else "gpu_t1t2")
            for e, f in zip(esc, fail, strict=True)
        ]
    else:
        methods = ["cpu_fail" if f else "cpu_ok" for f in fail]
        esc = np.ones(len(fail), dtype=bool)
    if (ip & fail).any():
        raise ValueError("a shot an ip stage accepted cannot have failed")
    methods = ["ip_ok" if i else m for m, i in zip(methods, ip, strict=True)]
    counts = {
        "t3_ours": int(esc.sum()),
        "t3_ours_converged": int((esc & ~fail & ~ip).sum()),
    }
    return methods, counts


def to_obs(L: Any, corrections: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """
    Map corrections to observables over GF(2).

    Args:
        L: `[n_obs, n_mech]` the DEM observable matrix, sparse or dense.
        corrections: `[n_shots, n_mech]` corrections, or a single `[n_mech]`
            one.

    Returns:
        bool `[n_shots, n_obs]`, or bool `[n_obs]` for a single correction.

    """
    c = np.asarray(corrections, dtype=np.int32)
    single = c.ndim == 1
    if single:
        c = c[None, :]
    if sp.issparse(L):
        out = np.asarray((L @ c.T) % 2).T
    else:
        out = (c @ np.asarray(L, dtype=np.int32).T) % 2
    out = out.astype(bool)
    return out[0] if single else out


def pack_rows(bits: npt.ArrayLike) -> bytes:
    """
    Pack bits row by row, little-endian within each byte.

    Args:
        bits: `[n_shots, n]` bits.

    Returns:
        The packed bytes, each row padded to whole bytes (`unpack_rows` drops
        the padding).

    """
    return np.packbits(
        np.asarray(bits, dtype=np.uint8), axis=1, bitorder="little"
    ).tobytes()


def unpack_rows(packed: bytes, n_rows: int, n: int) -> npt.NDArray[np.uint8]:
    """
    Unpack a `pack_rows` payload.

    Args:
        packed: the bytes `pack_rows` wrote.
        n_rows: number of rows packed.
        n: number of bits per row, before the padding.

    Returns:
        uint8 `[n_rows, n]` the bits.

    """
    flat = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
    return flat.reshape(n_rows, (n + 7) // 8 * 8)[:, :n]


def pack_hint(llr: npt.ArrayLike) -> Hint:
    """
    Build an IP warm-start hint: a BP posterior's hard decision, bit-packed.

    Args:
        llr: float `[n_mech]` the posterior LLRs.

    Returns:
        `(locs, packed_correction)`; `locs` is None.

    """
    bits = (np.asarray(llr) < 0).astype(np.uint8)
    return None, np.packbits(bits, bitorder="little").tobytes()


def unpack_hint(hint: Hint, n_mech: int) -> npt.NDArray[np.uint8]:
    """
    Unpack the hard decision a `pack_hint` hint carries.

    Args:
        hint: a `pack_hint` tuple.
        n_mech: number of mechanisms the hint covers.

    Returns:
        uint8 `[n_mech]` the hard decision, padding dropped.

    """
    _locs, packed = hint
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
    return bits[:n_mech]


@dataclass
class BatchRecord:
    """
    One decode of `n_shots` shots, built with `BatchRecord.of`.

    Attributes:
        pred_obs: bool `[n_shots, n_obs]` the predicted observables.
        methods: `[n_shots]` the per-shot labels (`shot_labels`).
        fail: bool `[n_shots]`, True where no stage accepted the shot.
        accept_tier: `ACCEPT_LABEL_DTYPE` `[n_shots]` accepting stage, or "none".
        accept_weight: float32 `[n_shots]` relay's accepted-correction weight, else NaN.
        hints: row -> `pack_hint` tuple, for failed rows only.
        counts: this call's counters beyond the labels.
        work: this call's work (`flops.CostTotals.payload`); None if not tallied.
        timing: per-stage wall / CPU seconds and shots (`decoder.timing_of`), or None.
        window_tiers: `[n_shots, n_windows]` each window's accepting stage, if windowed.
        corrections: `[n_shots, n_mech]` the committed correction, when kept.
        ip_optimal: row -> whether an ip stage proved its accept minimum-weight.

    Raises:
        ValueError: If a per-shot field's length or a `hints` / `ip_optimal` row
            is invalid.

    """

    pred_obs: npt.NDArray[np.bool_]
    methods: list[str]
    fail: npt.NDArray[np.bool_]
    accept_tier: npt.NDArray[np.str_]
    accept_weight: npt.NDArray[np.float32]
    hints: dict[int, Hint] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    work: dict[str, Any] | None = None
    timing: dict[str, Any] | None = None
    window_tiers: npt.NDArray[np.str_] | None = None
    corrections: npt.NDArray[Any] | None = None
    ip_optimal: dict[int, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(np.asarray(self.pred_obs).shape[0])
        lens = {
            "methods": len(self.methods),
            "fail": int(np.asarray(self.fail).shape[0]),
            "accept_tier": int(np.asarray(self.accept_tier).shape[0]),
            "accept_weight": int(np.asarray(self.accept_weight).shape[0]),
        }
        if self.window_tiers is not None:
            lens["window_tiers"] = int(np.asarray(self.window_tiers).shape[0])
        if self.corrections is not None:
            lens["corrections"] = int(np.asarray(self.corrections).shape[0])
        bad = {k: v for k, v in lens.items() if v != n}
        if bad:
            raise ValueError(
                f"a batch record of {n} shots has {bad}: every per-shot field "
                f"must have one entry per shot"
            )
        stray = [i for i in self.hints if not (0 <= int(i) < n and self.fail[int(i)])]
        if stray:
            raise ValueError(f"hints for rows that did not fail: {sorted(stray)[:5]}")
        stray = [
            i
            for i in self.ip_optimal
            if not (0 <= int(i) < n and not self.fail[int(i)])
        ]
        if stray:
            raise ValueError(
                f"ip_optimal for rows no ip stage accepted: {sorted(stray)[:5]}"
            )

    @classmethod
    def of(
        cls,
        pred_obs: npt.ArrayLike,
        methods: Iterable[object],
        fail: npt.ArrayLike,
        *,
        accept_tier: npt.ArrayLike | None = None,
        accept_weight: npt.ArrayLike | None = None,
        hints: Mapping[int, Hint | npt.ArrayLike] | None = None,
        **kw: Any,
    ) -> BatchRecord:
        """
        Build a record, with "none" / NaN for a decoder that reports no
        accepting stage.

        Args:
            pred_obs: bool `[n_shots, n_obs]` the predicted observables.
            methods: `[n_shots]` the per-shot labels, kept as str.
            fail: bool `[n_shots]`, True where no stage accepted the shot.
            accept_tier: `[n_shots]` the accepting stage's label of each shot;
                None: "none" for every shot.
            accept_weight: `[n_shots]` the accepted-correction weights; None:
                NaN for every shot.
            hints: row -> a `pack_hint` tuple or a posterior to pack; only the
                failed rows' are kept.
            **kw: the other fields of `BatchRecord`.

        Returns:
            The record.

        """
        fail = np.asarray(fail, dtype=bool)
        n = fail.shape[0]
        return cls(
            pred_obs=np.asarray(pred_obs, dtype=bool),
            methods=[str(m) for m in methods],
            fail=fail,
            accept_tier=(
                np.full(n, "none", dtype=ACCEPT_LABEL_DTYPE)
                if accept_tier is None
                else np.asarray(accept_tier, dtype=ACCEPT_LABEL_DTYPE)
            ),
            accept_weight=(
                np.full(n, np.nan, dtype=np.float32)
                if accept_weight is None
                else np.asarray(accept_weight, dtype=np.float32)
            ),
            hints={
                int(i): (h if isinstance(h, tuple) else pack_hint(h))
                for i, h in (hints or {}).items()
                if 0 <= int(i) < n and fail[int(i)]
            },
            **kw,
        )


# The stage contract.


@dataclass
class ShotBatch:
    """
    The shots still unsolved, plus everything a stage needs to decode them.

    `wire_active` carries shots on axis 1, the other arrays on axis 0; slice a
    batch with `select` only, so no shot is decoded against another's masks.

    Attributes:
        det_values: uint8 `[n_shots, n_det]` the detector values.
        channel_llr: float32 `[n_shots, n_mech]` the per-shot channel LLRs in
            the factor graph's columns; a C-contiguous cupy array where every
            stage takes its priors on the card.
        shot_ids: int64 `[n_shots]` the global shot ids.
        wire_active: bool `[n_wire, n_shots]`, True where the wire's
            measurement was lost (`loss.masking.loss_masks`); None on a
            lossless batch.
        carry: `[n_shots]` a `cpu.stage.ShotCarry` per shot, passed from one
            CPU stage to the next; None before the first CPU stage.
        project: accept to the observables where a stage can (the result's
            `obs`, no correction).

    """

    det_values: npt.NDArray[np.uint8]
    channel_llr: npt.NDArray[np.float32]
    shot_ids: npt.NDArray[np.int64]
    wire_active: npt.NDArray[np.bool_] | None = None
    carry: list[Any] | None = None
    project: bool = False

    def __len__(self) -> int:
        return len(self.shot_ids)

    def select(self, rows: npt.ArrayLike) -> ShotBatch:
        """
        Take a sub-batch, every field sliced to match.

        Args:
            rows: the rows (positions in this batch) to keep, in order.

        Returns:
            The sub-batch.

        """
        rows = np.asarray(rows, dtype=np.int64)
        llr = self.channel_llr
        if type(llr).__module__.split(".")[0] == "cupy":  # gathered on the card
            import cupy as cp

            llr = llr[cp.asarray(rows)]
        else:
            llr = llr[rows]
        return ShotBatch(
            det_values=self.det_values[rows],
            channel_llr=llr,
            shot_ids=self.shot_ids[rows],
            wire_active=(
                None if self.wire_active is None else self.wire_active[:, rows]
            ),
            carry=None if self.carry is None else [self.carry[r] for r in rows],
            project=self.project,
        )

    def without(self, results: Iterable[Mapping[str, Any]]) -> ShotBatch:
        """
        Take the sub-batch of shots no result consumed.

        Args:
            results: per-shot results, each with its `shot_id`.

        Returns:
            The sub-batch of the shots no result names.

        """
        done = {int(r["shot_id"]) for r in results}
        return self.select(
            [i for i, s in enumerate(self.shot_ids) if int(s) not in done]
        )


class StageOut(NamedTuple):
    """
    One stage's call: its per-shot results, the shots it passes on, and the
    work it did.

    A result dict has `shot_id`, `correction` (None: consumed and failed,
    unless `obs` is given) and `accept_tier`, and optionally `accept_weight`,
    `hint` (IP warm start, read where `correction` is None), `set` (the
    correction's nonzero columns and values, from which it is written), `obs`
    (a projecting stage's observables) and `ip_optimal`.

    Attributes:
        results: the per-shot result dicts.
        rest: the shots the stage passes on.
        work: the stage's work, in `flops.CostTotals.payload` form; None when
            it tallies none.

    """

    results: list[dict[str, Any]]
    rest: ShotBatch
    work: dict[str, Any] | None = None


class Stage(Protocol):
    """
    A stage of a cascade: a batch decoder (`gpu.stage.GpuStage`,
    `cpu.stage.CpuStage`, `stages.ip.IpStage`); no stage calls another.
    """

    @property
    def name(self) -> str:
        """The stage's name; it keys the stage's timing."""
        ...

    @property
    def device(self) -> str:
        """Where the stage runs: "gpu" or "cpu"."""
        ...

    def run(self, batch: ShotBatch) -> StageOut:
        """
        Decode a batch: answer the shots the stage accepts (or consumes and
        fails), and pass the rest on.

        Args:
            batch: the shots still unsolved.

        Returns:
            The per-shot results and the shots passed on; together they name
            each shot of `batch` exactly once (`decoder.check_split`).

        """
        ...
