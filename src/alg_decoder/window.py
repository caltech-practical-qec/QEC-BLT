"""
The window decoder: an alg config on the windows of a QEC-Atom stream.

    dec = AlgWindowDecoder(WindowConfig(cfg, commit_units=3, buffer_units=3), ctx)
    obs, next_imprint, accepted, seconds = dec.predict(window_inputs)

The stream is decoded through its template plan (`problem.window_problem`),
one template window per kind, so `predict` dispatches on `inputs.kind`. Each
kind has its own `decoder.Decoder` on the kind's `DemContext`. A window's
priors are masked under the window's own context and permuted into its kind's
mechanism order (`window_batch`); its commit gives the logical flips and the
next window's imprint (`WindowPlan.window_commit`).

Where a kind's decoder takes its priors on the card
(`Decoder.takes_device_priors`), `load` uploads the template window's
lossless row (`prior_base`) and each batch's priors are laid out on the card
from it, with the same values as the host layout.

A lossy BODY or EPILOGUE window reads the loss flags of measurements before
its first unit (`lookback_width`) from `inputs.meas_lost_before`.
"""

from __future__ import annotations

import dataclasses
import time
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from qec_atom.data.window_data import WindowKind

from alg_decoder.config import Config
from alg_decoder.decoder import Decoder, has_gpu
from alg_decoder.device import free_device_memory
from alg_decoder.loss.graph import factor_graph
from alg_decoder.loss.masking import loss_masks
from alg_decoder.problem import window_problem
from alg_decoder.protocol import ShotBatch

if TYPE_CHECKING:
    from qec_atom.data.window_data import WindowInputData
    from qec_atom.experiment import WindowContext

    from alg_decoder.decoder import CascadeResult
    from alg_decoder.dem_tools.windows.plan import WindowPlan, WindowStep

#: The window kinds, in stream order.
ALL_KINDS = (WindowKind.PROLOGUE, WindowKind.BODY, WindowKind.EPILOGUE)

Bits = npt.NDArray[np.bool_]


@dataclasses.dataclass(frozen=True)
class WindowConfig:
    """
    An alg config on a stream's windows.

    Attributes:
        cascade: The decoder's config: stages, blend, loss model, execution.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.
        kinds: The window kinds this decoder decodes.

    """

    cascade: Config
    commit_units: int
    buffer_units: int
    kinds: tuple[WindowKind, ...] = ALL_KINDS

    def __post_init__(self) -> None:
        if not isinstance(self.cascade, Config):
            raise TypeError(f"cascade is a config.Config, got {self.cascade!r}")
        if self.commit_units < 1 or self.buffer_units < 0:
            raise ValueError(
                f"commit_units >= 1 and buffer_units >= 0, got "
                f"{self.commit_units} and {self.buffer_units}"
            )
        if not self.kinds or any(k not in ALL_KINDS for k in self.kinds):
            raise ValueError(f"kinds are some of {ALL_KINDS}, got {self.kinds}")


# A window's inputs: the decoder's masking on the window's own context.


@dataclasses.dataclass(frozen=True)
class _Priors:
    """
    One template window's priors at one blend, in its kind's mechanism order:
    the shared lossless row and what each lost measurement changes.

    Attributes:
        graph: the window's factor graph.
        base: float32 `[n_kind]` the LLRs of a shot that lost nothing.
        ptr: int64 `[n_visible + 1]` per measurement the window sees
            (`WindowPlan.loss_visible`'s order), where its entries start.
        col: int64 the kind columns of the loss mechanisms that measurement
            opens.
        val: float32 their LLRs on a shot that lost it.

    """

    graph: Any
    base: npt.NDArray[np.float32]
    ptr: npt.NDArray[np.int64]
    col: npt.NDArray[np.int64]
    val: npt.NDArray[np.float32]


#: `_window_priors`' cache: per plan (dropped with it), per (template window,
#: the blend's type, the blend).
_PRIORS: weakref.WeakKeyDictionary[
    WindowPlan, dict[tuple[int, type, float], _Priors]
] = weakref.WeakKeyDictionary()


def _window_priors(plan: WindowPlan, t: int, blend_alpha: float) -> _Priors:
    """
    Build (once per plan, template window and blend) the `_Priors` that
    `window_inputs` lays a batch's priors out from.

    The masking selects, per loss mechanism, one of two LLRs by its
    measurement's flag, so a batch's priors are the lossless row with the
    entries its lost measurements open written over. Both rows come from
    `window_masks`: no measurement lost, and every visible one lost.

    Args:
        plan: The window plan.
        t: The template window.
        blend_alpha: The decoder's blend.

    Returns:
        The window's `_Priors`.

    """
    cache = _PRIORS.setdefault(plan, {})
    # numpy may round the masking's float32 product by the blend's type, so a
    # numpy scalar and a Python float of one value keep a row each
    key = (int(t), type(blend_alpha), float(blend_alpha))
    if key not in cache:
        visible = np.asarray(plan.loss_visible(t), dtype=np.int64)
        perm = np.asarray(plan.kind_maps[t].perm, dtype=np.int64)
        graph = factor_graph(plan.window_ctxs[t])
        ends = np.zeros((2, visible.size), dtype=bool)
        ends[1] = True
        llr, _ = window_masks(plan, t, ends, blend_alpha=blend_alpha)
        both = np.take(np.asarray(llr, dtype=np.float32), perm, axis=1)
        # each kind column's loss measurement as a position in `visible`
        # (-1: a Pauli column, or a measurement the window does not see)
        pos = np.full(plan.ctx.num_measurements, -1, dtype=np.int64)
        pos[visible] = np.arange(visible.size, dtype=np.int64)
        loss_col = perm - int(graph.num_mech_pauli)
        col = np.flatnonzero(loss_col >= 0)
        at = pos[np.asarray(graph.mech_meas, dtype=np.int64)[loss_col[col]]]
        col, at = col[at >= 0], at[at >= 0]
        order = np.argsort(at, kind="stable")
        col = col[order]
        ptr = np.searchsorted(at[order], np.arange(visible.size + 1)).astype(np.int64)
        # unique columns keep the device scatter's (shot, column) pairs unique
        assert np.unique(col).size == col.size, "a loss column opens twice"
        cache[key] = _Priors(graph, both[0].copy(), ptr, col, both[1, col].copy())
    return cache[key]


def prior_base(
    plan: WindowPlan, t: int, *, blend_alpha: float
) -> npt.NDArray[np.float32]:
    """
    Give template window `t`'s lossless row: a shot's priors in its kind's
    mechanism order when it lost nothing.

    Args:
        plan: The window plan.
        t: The template window.
        blend_alpha: The decoder's blend.

    Returns:
        float32 `[n_kind]`, read only (the cache's own row).

    """
    base = _window_priors(plan, t, blend_alpha).base
    view = base.view()
    view.flags.writeable = False
    return view


def window_masks(
    plan: WindowPlan,
    t: int,
    loss: npt.NDArray[np.bool_],
    *,
    blend_alpha: float,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """
    Mask template window `t`'s priors by its loss flags.

    Masking runs on the window's own context because it is keyed by absolute
    measurement, on the factor graph under the default loss model (the
    correlation patches do not change the wires the masking reads).

    Args:
        plan: The window plan.
        t: The template window.
        loss: bool `[n_shots, n_visible]`: the flags of the measurements the
            window sees (`WindowPlan.loss_visible`).
        blend_alpha: The decoder's blend.

    Returns:
        `(channel_llr, wire_active)`: float32 `[n_shots, n_mech]` in the
        window's mechanism order, and bool `[n_wire, n_shots]`.

    """
    seen = np.zeros((loss.shape[0], plan.ctx.num_measurements), dtype=bool)
    seen[:, plan.loss_visible(t)] = loss
    graph = factor_graph(plan.window_ctxs[t])
    llr, wire_active = loss_masks(graph, seen, blend_alpha=blend_alpha)
    return llr[:, : graph.num_mech_dem], wire_active


def _opened(
    pri: _Priors, shot: npt.NDArray[np.int64], meas: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """
    List the entries a batch's lost measurements open.

    Args:
        pri: The window's `_Priors`.
        shot: int64 `[n_lost]` the shot of each lost measurement.
        meas: int64 `[n_lost]` its position in `WindowPlan.loss_visible`.

    Returns:
        `(rows, columns, values)`: the shot, the kind column and the LLR of
        each opened entry; no `(row, column)` pair twice.

    """
    count = pri.ptr[meas + 1] - pri.ptr[meas]
    total = int(count.sum())
    # the ranges ptr[m]..ptr[m + 1] of every lost measurement, concatenated
    at = np.repeat(pri.ptr[meas] - (np.cumsum(count) - count), count)
    at += np.arange(total, dtype=np.int64)
    return np.repeat(shot, count), pri.col[at], pri.val[at]


def _device_llr(
    base: Any,
    n_shots: int,
    opened: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[Any]],
) -> Any:
    """
    Lay a batch's priors out on the card: the lossless row on every shot,
    the opened entries written over it.

    Args:
        base: cupy float32 `[n_kind]` the window's lossless row.
        n_shots: The batch's shots.
        opened: `_opened`'s `(rows, columns, values)`.

    Returns:
        cupy float32 `[n_shots, n_kind]`, C-contiguous.

    """
    import cupy as cp

    llr = cp.empty((n_shots, int(base.size)), dtype=cp.float32)
    llr[:] = base[None, :]
    rows, cols, vals = opened
    if rows.size:
        # (row, column) pairs are unique (`_window_priors`)
        llr[cp.asarray(rows), cp.asarray(cols)] = cp.asarray(vals)
    return llr


def window_inputs(
    plan: WindowPlan,
    step: WindowStep,
    residual: npt.NDArray[np.uint8],
    loss: npt.NDArray[np.bool_],
    *,
    blend_alpha: float,
    device_base: Any = None,
) -> tuple[int, ShotBatch]:
    """
    Build window `step`'s batch for its kind's cascade, in the kind's
    mechanism order.

    Wire order is identical across a kind, so the wire activity needs no
    permutation.

    Args:
        plan: The window plan.
        step: The window.
        residual: uint8 `[n_shots, rows]`: the window's residual detector rows.
        loss: bool `[n_shots, n_visible]`: the loss flags it reads.
        blend_alpha: The decoder's blend.
        device_base: cupy float32 `[n_kind]`, the window's `prior_base` on
            the card, to lay the priors out there; None: on the host.

    Returns:
        `(kind, ShotBatch)`; its `channel_llr` a C-contiguous float32
        `[n_shots, n_kind]`, a cupy array with `device_base`.

    Raises:
        ValueError: If `device_base` is not the window's lossless row's shape
            and dtype.

    """
    km = plan.kind_maps[step.t]
    pri = _window_priors(plan, step.t, blend_alpha)
    if device_base is not None and (
        device_base.shape != pri.base.shape or device_base.dtype != np.float32
    ):
        raise ValueError(
            f"device_base of shape {device_base.shape} and dtype "
            f"{device_base.dtype}: the window's lossless row is float32 "
            f"{pri.base.shape}"
        )
    # equal to `window_masks` permuted into the kind's order, built sparsely
    n_shots = int(np.shape(loss)[0])
    seen = np.zeros((n_shots, plan.ctx.num_measurements), dtype=bool)
    visible = plan.loss_visible(step.t)
    seen[:, visible] = loss
    opened = _opened(pri, *np.nonzero(seen[:, visible]))
    if device_base is None:
        llr = np.empty((n_shots, pri.base.size), dtype=np.float32)
        llr[:] = pri.base
        llr[opened[0], opened[1]] = opened[2]
    else:
        llr = _device_llr(device_base, n_shots, opened)
    wire_meas = np.asarray(pri.graph.wire_meas, dtype=np.int64)
    batch = ShotBatch(
        det_values=np.ascontiguousarray(residual, dtype=np.uint8),
        channel_llr=llr,
        shot_ids=np.arange(residual.shape[0]),
        wire_active=seen[:, wire_meas].T.copy(),
    )
    return km.kind, batch


def window_batch(
    plan: WindowPlan,
    step: WindowStep,
    det_values: npt.ArrayLike,
    meas_lost: npt.ArrayLike | None,
    *,
    blend_alpha: float,
    device_base: Any = None,
) -> tuple[int, ShotBatch]:
    """
    Build window `step`'s batch from its own inputs (`window_inputs`).

    Args:
        plan: The window plan.
        step: The window.
        det_values: `[n_shots, rows]`: its detector rows, the incoming imprint
            applied.
        meas_lost: bool `[n_shots, n_meas]`: the flags of its `meas` span
            (`WindowPlan.spans`); None on a lossless plan.
        blend_alpha: The decoder's blend.
        device_base: as `window_inputs`.

    Returns:
        `(kind, ShotBatch)`, as `window_inputs`.

    Raises:
        ValueError: When the detector values or the loss flags are not the
            window's shape.

    """
    (d0, d1), (m0, m1), _ = plan.spans[step.t]
    det_values = np.asarray(det_values)
    if det_values.ndim != 2 or det_values.shape[1] != d1 - d0:
        raise ValueError(
            f"window {step.i}: detector values of shape {det_values.shape}, its "
            f"rows are {d1 - d0}"
        )
    if plan.lossy:
        meas_lost = np.asarray(meas_lost, dtype=bool)
        if meas_lost.shape != (det_values.shape[0], m1 - m0):
            raise ValueError(
                f"window {step.i}: loss flags of shape {meas_lost.shape}, it reads "
                f"{m1 - m0} measurements for {det_values.shape[0]} shots"
            )
        loss = meas_lost[:, plan.loss_visible(step.t) - m0]
    else:
        loss = np.zeros((det_values.shape[0], 0), dtype=bool)
    return window_inputs(
        plan, step, det_values, loss, blend_alpha=blend_alpha, device_base=device_base
    )


def decode_window(
    plan: WindowPlan,
    decoder: Decoder,
    step: WindowStep,
    det_values: npt.ArrayLike,
    meas_lost: npt.ArrayLike | None,
    *,
    device_base: Any = None,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8] | None, CascadeResult]:
    """
    Decode window `step` with its kind's decoder and commit it.

    Args:
        plan: The window plan.
        decoder: The `Decoder` of the window's kind.
        step: The window.
        det_values: uint8 `[n_shots, rows]`: its detector rows, the incoming
            imprint applied.
        meas_lost: bool `[n_shots, n_meas]`: the flags of its `meas` span; None
            on a lossless plan.
        device_base: as `window_inputs`, for a decoder that
            `takes_device_priors`.

    Returns:
        `(obs, next_imprint, result)`: uint8 `[n_shots, n_obs]`, uint8
        `[n_shots, width]` (None for the last window) and the cascade's result.

    """
    det = np.asarray(det_values, dtype=np.uint8)
    _, batch = window_batch(
        plan,
        step,
        det,
        meas_lost,
        blend_alpha=decoder.blend_alpha,
        device_base=device_base,
    )
    res = decoder.decode_batch(batch)
    obs, nxt = plan.window_commit(step, res.corrections, entries=res.entries)
    return obs, nxt, res


def template_steps(plan: WindowPlan) -> dict[WindowKind, WindowStep]:
    """
    Map each window kind to its template window.

    Args:
        plan: A template plan (`problem.window_problem`).

    Returns:
        The step of each kind's one window.

    Raises:
        ValueError: When the plan does not hold one window of each kind (two,
            with no BODY window).

    """
    steps, _, _ = plan.schedule(None)
    if len(steps) == len(ALL_KINDS):
        return dict(zip(ALL_KINDS, steps, strict=True))
    if len(steps) == 2:
        return {WindowKind.PROLOGUE: steps[0], WindowKind.EPILOGUE: steps[1]}
    raise ValueError(f"a template plan has one window per kind, not {len(steps)}")


def lookback_width(plan: WindowPlan, step: WindowStep) -> int:
    """
    Count the measurements before window `step`'s first unit whose loss
    flags it reads.

    Args:
        plan: The window plan.
        step: The window.

    Returns:
        The count; 0 for a PROLOGUE and on a lossless plan.

    """
    if not plan.lossy:
        return 0
    first = int(plan.layout.unit_meas[plan.layout.windows[step.t][0]])
    return max(0, first - int(plan.spans[step.t][1][0]))


def _loss_span(
    inputs: WindowInputData, plan: WindowPlan, step: WindowStep
) -> npt.NDArray[np.bool_] | None:
    """The loss flags of window `step`'s `meas` span, lookback included."""
    if not plan.lossy:
        return None
    own = np.asarray(inputs.meas_lost, dtype=bool)
    width = lookback_width(plan, step)
    m0 = int(plan.spans[step.t][1][0])
    first = int(plan.layout.unit_meas[plan.layout.windows[step.t][0]])
    if width:
        before = getattr(inputs, "meas_lost_before", None)
        if before is None:
            raise ValueError(
                f"a lossy {inputs.kind.value} window reads the loss flags of "
                f"{width} measurements before it: give meas_lost_before"
            )
        before = np.asarray(before, dtype=bool)
        if before.ndim != 2 or before.shape[1] < width:
            raise ValueError(
                f"a lossy {inputs.kind.value} window reads the loss flags of "
                f"{width} measurements before it, meas_lost_before has shape "
                f"{before.shape}"
            )
        own = np.concatenate([before[:, before.shape[1] - width :], own], axis=1)
    return own[:, max(0, m0 - first) :]


class AlgWindowDecoder:
    """
    An alg config on the windows of a QEC-Atom stream.

    Satisfies `decoder_eval.protocol.WindowDecoder` structurally. `load`
    builds each kind's decoder; `unload` drops them and frees the device
    memory; `predict` loads when needed, before its clock starts.

    Args:
        config: The window config.
        context: QEC-Atom's window context of the stream.

    Attributes:
        config: The window config.
        plan: The template plan, shared by every decoder of the context.

    Raises:
        TypeError: When `config` is not a `WindowConfig`.
        ValueError: When the stream has no window of a kind `config.kinds`
            names, or `problem.window_problem` refuses it.

    """

    def __init__(self, config: WindowConfig, context: WindowContext) -> None:
        if not isinstance(config, WindowConfig):
            raise TypeError(f"an AlgWindowDecoder takes a WindowConfig, got {config!r}")
        self.config = config
        self.plan = window_problem(
            context,
            commit_units=config.commit_units,
            buffer_units=config.buffer_units,
            loss_model=config.cascade.decoder.loss_model.as_dict(),
        )
        steps = template_steps(self.plan)
        missing = [k.value for k in config.kinds if k not in steps]
        if missing:
            raise ValueError(f"the stream has no {missing} window")
        self._steps = {k: steps[k] for k in config.kinds}
        self._decoders: dict[int, Decoder] = {}
        # template window -> its `prior_base` on the card, while loaded
        self._device_rows: dict[int, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Whether the decoders of `config.kinds` are built."""
        return bool(self._decoders)

    def load(self) -> None:
        """
        Build each kind's decoder and its stages, and where a decoder takes
        device priors (`Decoder.takes_device_priors`) upload its template
        window's lossless row. Idempotent.
        """
        for step in self._steps.values():
            kind = self.plan.kind_maps[step.t].kind
            if kind not in self._decoders:
                dec = Decoder(self.config.cascade, self.plan.kind_ctxs[kind])
                dec.stages  # noqa: B018 # built now: `predict` times no build
                self._decoders[kind] = dec
            dec = self._decoders[kind]
            if step.t not in self._device_rows and dec.takes_device_priors:
                import cupy as cp

                base = prior_base(self.plan, step.t, blend_alpha=dec.blend_alpha)
                self._device_rows[step.t] = cp.asarray(base)

    def unload(self) -> None:
        """
        Drop each kind's decoder and its device rows and return the freed
        device memory. Idempotent.
        """
        if not self._decoders:
            return
        self._device_rows.clear()
        self._decoders.clear()
        if has_gpu(self.config.cascade):
            free_device_memory()

    def predict(self, inputs: WindowInputData) -> tuple[Bits, Bits, Bits, float]:
        """
        Decode one window of a batch of streams.

        Args:
            inputs: The window; `imprint` is the previous window's next
                imprint, which is applied here, or None. A lossy BODY or
                EPILOGUE window also carries `meas_lost_before`.

        Returns:
            The logical flip of the commit region, bool `[n_shots, n_obs]`; the
            next imprint, bool `[n_shots, width]` (`[n_shots, 0]` for an
            EPILOGUE); the acceptance flag, bool `[n_shots]`; and the decode's
            wall time in seconds.

        Raises:
            ValueError: On a window kind this decoder does not decode, or loss
                flags from before the window that are missing or too few.

        """
        step = self._steps.get(inputs.kind)
        if step is None:
            raise ValueError(
                f"this decoder decodes {[k.value for k in self._steps]} windows, "
                f"not {inputs.kind.value}"
            )
        self.load()
        start = time.perf_counter()
        det = np.asarray(inputs.det_values, dtype=np.uint8)
        if inputs.imprint is not None:
            imprint = np.asarray(inputs.imprint, dtype=np.uint8)
            det = det.copy()
            det[:, : imprint.shape[1]] ^= imprint
        lost = _loss_span(inputs, self.plan, step)
        decoder = self._decoders[self.plan.kind_maps[step.t].kind]
        obs, nxt, res = decode_window(
            self.plan,
            decoder,
            step,
            det,
            lost,
            device_base=self._device_rows.get(step.t),
        )
        n = det.shape[0]
        nxt_bits = np.zeros((n, 0), bool) if nxt is None else nxt.astype(bool)
        seconds = time.perf_counter() - start
        return obs.astype(bool), nxt_bits, ~np.asarray(res.failed, bool), seconds


__all__ = [
    "ALL_KINDS",
    "AlgWindowDecoder",
    "WindowConfig",
    "decode_window",
    "lookback_width",
    "prior_base",
    "template_steps",
    "window_batch",
    "window_inputs",
    "window_masks",
]
