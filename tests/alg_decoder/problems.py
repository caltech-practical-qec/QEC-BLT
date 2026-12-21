"""
Small decoding problems from QEC-Atom's contexts, for the decoder's tests.

Builders of noise, codes, window and full-shot contexts and window plans
(through `alg_decoder.problem`); `PlanDecoder` and `decode_plan`, which decode a
plan's own circuit window after window; `stub_decoder`, whose every window's
cascade is a test's `decode(kind, batch)`, so no stage is built.

On sys.path for the tests in this directory (pytest's rootdir-relative
import); a test in a subdirectory adds `Path(__file__).parents[k]` itself.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import stim
    from qec_atom.experiment import AtomicNoiseParams, FullShotContext, WindowContext

    from alg_decoder.config import Config
    from alg_decoder.decoder import CascadeResult, Decoder
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.dem_tools.windows.plan import WindowPlan, WindowSpec, WindowStep
    from alg_decoder.protocol import ShotBatch

#: The committed DEMs' noise, as QEC-Atom's field names
NOISE_FIELDS = {
    "p_reset": 1e-3,
    "p_meas": 1e-3,
    "p_data_meas": 1e-3,
    "p_dep_single": 1e-3,
    "p_dep_two": 1e-3,
    "p_dep_idle": 1e-4,
    "p_loss_single": 5e-4,
    "p_loss_two": 1e-3,
    "p_loss_idle": 1e-4,
    "loss_two_corr": 0.5,
}
#: The one-bit gadget's teleportation period of the gross144 contexts
GROSS_PERIOD = 4


def noise(**fields: float) -> AtomicNoiseParams:
    """
    Build QEC-Atom's noise: `NOISE_FIELDS` with `fields` replaced.

    Args:
        **fields: `AtomicNoiseParams` fields to change.

    Returns:
        The noise.

    """
    from qec_atom.experiment import AtomicNoiseParams

    return AtomicNoiseParams(**{**NOISE_FIELDS, **fields})


def lossless_noise(dep: float) -> AtomicNoiseParams:
    """
    Build a lossless memory's noise: every gate, reset and measurement at
    `dep`, idle at `dep / 10`.

    Args:
        dep: The Pauli error rate.

    Returns:
        The noise.

    """
    from qec_atom.experiment import AtomicNoiseParams

    return AtomicNoiseParams(
        p_reset=dep,
        p_meas=dep,
        p_data_meas=dep,
        p_dep_single=dep,
        p_dep_two=dep,
        p_dep_idle=dep / 10,
    )


@functools.cache
def code(name: str) -> object:
    """
    Load a QEC-Atom code: "steane", or a code file of QEC-Atom's `data/codes`.

    Args:
        name: The code.

    Returns:
        The `CSSCode`.

    """
    from qec_atom.codes import CSSCode, steane

    if name == "steane":
        return steane()
    from pathlib import Path

    import qec_atom

    root = Path(qec_atom.__file__).resolve().parents[2] / "data" / "codes"
    return CSSCode.load(root / f"{name}.npz")


def window_context(
    code_name: str,
    *,
    rounds: int,
    basis: Literal["X", "Z"] = "Z",
    gadget: Literal["standard", "onebit", "knill"] = "onebit",
    period: int | None = GROSS_PERIOD,
    noise_params: AtomicNoiseParams | None = None,
) -> WindowContext:
    """
    Build QEC-Atom's window context of a memory.

    Args:
        code_name: The code (`code`).
        rounds: The memory's rounds.
        basis: Its basis.
        gadget: Its circuit type.
        period: Its teleportation period; None for a standard memory.
        noise_params: The noise; None for `noise()`.

    Returns:
        The window context.

    """
    from qec_atom.experiment import MemoryCircuitParams, build_window_context

    params = MemoryCircuitParams(basis, rounds, gadget, period)
    return build_window_context(code(code_name), params, noise_params or noise())


def full_shot_context(
    code_name: str,
    *,
    rounds: int,
    basis: Literal["X", "Z"] = "Z",
    gadget: Literal["standard", "onebit", "knill"] = "onebit",
    period: int | None = GROSS_PERIOD,
    noise_params: AtomicNoiseParams | None = None,
) -> FullShotContext:
    """
    Build QEC-Atom's full-shot context of a memory (`window_context`'s args).

    Returns:
        The full-shot context.

    """
    from qec_atom.experiment import MemoryCircuitParams, build_full_shot_context

    params = MemoryCircuitParams(basis, rounds, gadget, period)
    return build_full_shot_context(code(code_name), params, noise_params or noise())


def steane_window_context(
    rounds: int = 12, basis: Literal["X", "Z"] = "Z"
) -> WindowContext:
    """
    Build the lossy Steane memory, one-bit teleportation every 2 rounds: at
    12 rounds and 1 + 1 units it has 4 windows (PROLOGUE, 2 BODY, EPILOGUE),
    and its template 10 rounds.

    Args:
        rounds: The memory's rounds.
        basis: Its basis.

    Returns:
        The window context.

    """
    return window_context("steane", rounds=rounds, basis=basis, period=2)


def circuit_plan(
    context: WindowContext,
    *,
    commit_units: int,
    buffer_units: int,
    loss_model: dict[str, bool] | None = None,
) -> WindowPlan:
    """
    Build the window plan of a window context's own circuit, every window.

    Args:
        context: QEC-Atom's window context.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.
        loss_model: The decoder's loss-model options; None: the default.

    Returns:
        The plan.

    """
    from qec_atom.data.stream_shots import stream_circuit

    from alg_decoder import problem
    from alg_decoder.dem_tools.windows.layout import UnitLayout
    from alg_decoder.dem_tools.windows.plan import WindowPlan

    rounds = int(context.params.num_rounds)
    circuit = stream_circuit(context)
    dem = problem.circuit_dem(circuit)
    lossy = bool(dem.num_mech_loss)
    layout = UnitLayout(
        **problem.unit_layout(
            context.structure,
            rounds=rounds,
            commit_units=commit_units,
            buffer_units=buffer_units,
        )
    )
    return WindowPlan(
        dem,
        circuit,
        layout=layout,
        loss_model=loss_model,
        n_data=problem.data_qubits(context) if lossy else None,
        lost_readout=problem.LOST_READOUT if lossy else None,
    )


def template_plan(
    context: WindowContext,
    *,
    commit_units: int,
    buffer_units: int,
    loss_model: dict[str, bool] | None = None,
) -> WindowPlan:
    """
    Build the template plan `AlgWindowDecoder` decodes `context` with
    (`problem.window_problem`, memoized).

    Args:
        context: QEC-Atom's window context.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.
        loss_model: The decoder's loss-model options; None: the default.

    Returns:
        The plan, one window per kind.

    """
    from alg_decoder.problem import window_problem

    return window_problem(
        context,
        commit_units=commit_units,
        buffer_units=buffer_units,
        loss_model=loss_model,
    )


def lossless_plan(
    code_name: str,
    *,
    dep: float,
    rounds: int,
    commit_units: int,
    buffer_units: int,
    basis: Literal["X", "Z"] = "Z",
) -> WindowPlan:
    """
    Build the window plan of a lossless standard memory's own circuit.

    Args:
        code_name: The code (`code`).
        dep: The Pauli error rate (`lossless_noise`).
        rounds: The memory's rounds.
        commit_units: The BODY windows' commit region, in rounds.
        buffer_units: Their buffer, in rounds.
        basis: Its basis.

    Returns:
        The plan.

    """
    context = window_context(
        code_name,
        rounds=rounds,
        basis=basis,
        gadget="standard",
        period=None,
        noise_params=lossless_noise(dep),
    )
    return circuit_plan(context, commit_units=commit_units, buffer_units=buffer_units)


def circuit_dem_of(context: FullShotContext) -> DemContext:
    """
    Build a full-shot context's DEM (`problem.full_shot_problem`, memoized).

    Args:
        context: QEC-Atom's full-shot context.

    Returns:
        The DEM of `context.circuit`.

    """
    from alg_decoder.problem import full_shot_problem

    return full_shot_problem(context)


class PlanDecoder:
    """
    A config's `Decoder` on every window kind of a plan, decoding the plan's
    own windows one at a time.

    Args:
        plan: The window plan.
        config: The decoder's config.

    Attributes:
        plan: The window plan.
        config: The decoder's config.
        windows: The plan's windows (`WindowPlan.window_specs`).
        steps: Their steps (`WindowPlan.schedule`), in the same order.

    """

    def __init__(self, plan: WindowPlan, config: Config) -> None:
        self.plan, self.config = plan, config
        self.windows: list[WindowSpec] = plan.window_specs()
        self.steps: list[WindowStep] = plan.schedule(plan.target_windows)[0]
        self._decoders: dict[int, Decoder] = {}

    def decoder(self, kind: int) -> Decoder:
        """
        Get window kind `kind`'s decoder, its stages built on first use.
        Under `resident="one"` building a kind drops the one built before
        and frees its device memory.

        Args:
            kind: The plan's window kind.

        Returns:
            The kind's `Decoder`.

        """
        from alg_decoder.decoder import Decoder
        from alg_decoder.device import free_device_memory

        if kind not in self._decoders:
            if self.config.execution.resident == "one" and self._decoders:
                self._decoders.clear()
                free_device_memory()
            dec = Decoder(self.config, self.plan.kind_ctxs[kind])
            dec.stages  # noqa: B018 # built now, while this kind is resident
            self._decoders[kind] = dec
        return self._decoders[kind]

    def decode_window(self, kind: int, batch: ShotBatch) -> CascadeResult:
        """
        Decode one window's batch with its kind's cascade (a stub replaces
        this method, `stub_decoder`).

        Args:
            kind: The window kind.
            batch: The window's batch, in the kind's mechanism order.

        Returns:
            The kind decoder's `CascadeResult`.

        """
        return self.decoder(kind).decode_batch(batch)

    def predict_window(
        self,
        i: int,
        det_values: npt.ArrayLike,
        meas_lost: npt.ArrayLike | None = None,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8] | None, Any]:
        """
        Decode window `i` of the plan's own circuit.

        Args:
            i: The window.
            det_values: uint8 `[n_shots, rows]`: its detector rows with the
                previous window's next imprint applied.
            meas_lost: bool `[n_shots, n_meas]`: the loss flags of its `meas`
                span; None on a lossless plan.

        Returns:
            `(obs, next_imprint, result)`: uint8 `[n_shots, n_obs]`, uint8
            `[n_shots, width]` (None for the last window) and the window's
            `decode_window` result.

        """
        from alg_decoder.window import window_batch

        step = self.steps[i]
        det = np.asarray(det_values, dtype=np.uint8)
        blend = self.config.decoder.blend_alpha
        kind, batch = window_batch(self.plan, step, det, meas_lost, blend_alpha=blend)
        res = self.decode_window(kind, batch)
        obs, nxt = self.plan.window_commit(step, res.corrections)
        return obs, nxt, res


@dataclasses.dataclass(frozen=True)
class PlanRun:
    """
    What `decode_plan` returns.

    Attributes:
        obs: uint8 `[n_shots, n_obs]`: the observable flips of every commit.
        committed: int32 `[n_shots, num_mech]`: every committed bit, with
            `keep_corrections`; None otherwise.
        windows: Each window's `decode_window` result, in window order.

    """

    obs: npt.NDArray[np.uint8]
    committed: npt.NDArray[np.int32] | None
    windows: list[Any]

    @property
    def failed(self) -> npt.NDArray[np.bool_]:
        """The shots some window failed, bool `[n_shots]`."""
        fails = [np.asarray(w.failed, bool) for w in self.windows]
        return np.logical_or.reduce(fails)


def _checked_inputs(
    plan: WindowPlan, det_values: npt.ArrayLike, meas_lost: npt.ArrayLike | None
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_] | None]:
    """Refuse inputs that are not the plan's circuit's shape."""
    n_det, n_meas = plan.n_det_target, plan.n_meas_target
    det = np.asarray(det_values, dtype=np.uint8)
    if det.ndim != 2 or det.shape[1] != n_det:
        raise ValueError(
            f"detector values of shape {det.shape}; the circuit has {n_det}"
        )
    if meas_lost is None:
        return det, None
    lost = np.asarray(meas_lost, dtype=bool)
    if lost.shape != (det.shape[0], n_meas):
        raise ValueError(
            f"loss flags of shape {lost.shape} for {det.shape[0]} shots of a "
            f"circuit with {n_meas} measurements"
        )
    return det, lost


def decode_plan(
    dec: PlanDecoder,
    det_values: npt.ArrayLike,
    meas_lost: npt.ArrayLike | None = None,
    *,
    keep_corrections: bool = False,
) -> PlanRun:
    """
    Decode the plan's circuit window after window, each window handed the
    previous one's next imprint. The caller's arrays are never modified.

    Args:
        dec: The plan decoder.
        det_values: uint8 `[n_shots, n_det]`: the circuit's detector values.
        meas_lost: bool `[n_shots, n_meas]`: its loss flags; None on a
            lossless plan.
        keep_corrections: Gather every committed bit.

    Returns:
        The commits' observable flips, each window's result and, with
        `keep_corrections`, the committed bits.

    Raises:
        ValueError: When the inputs are not the circuit's shape.

    """
    plan = dec.plan
    det, lost = _checked_inputs(plan, det_values, meas_lost)
    obs = np.zeros((det.shape[0], plan.num_observables), dtype=np.uint8)
    committed = (
        np.zeros((det.shape[0], plan.num_mech), dtype=plan.committed_dtype)
        if keep_corrections
        else None
    )
    imprint: npt.NDArray[np.uint8] | None = None
    results = []
    for spec, step in zip(dec.windows, dec.steps, strict=True):
        rows = det[:, spec.det[0] : spec.det[1]].copy()
        if imprint is not None:
            rows[:, : imprint.shape[1]] ^= imprint
        loss = None if lost is None else lost[:, spec.meas[0] : spec.meas[1]]
        o, imprint, res = dec.predict_window(spec.i, rows, loss)
        obs ^= o
        if committed is not None:
            mechs = plan.graphs[step.t].commit_mechs
            committed[:, mechs] ^= plan.commit_bits(step, res.corrections)
        results.append(res)
    return PlanRun(obs=obs, committed=committed, windows=results)


#: `decode(kind, batch)`: a window kind and its window's `ShotBatch` ->
#: anything with `corrections` (and `accept_tier`, `failed` if read)
WindowDecode = Callable[[int, Any], Any]


def stub_decoder(
    plan: WindowPlan, decode: WindowDecode | None, *, blend_alpha: float = 0.0
) -> PlanDecoder:
    """
    Build a `PlanDecoder` on `plan` whose every window `decode(kind, batch)`
    decodes, under a CPU config of blend `blend_alpha` whose stages are never
    built.

    Args:
        plan: The window plan.
        decode: The stand-in for every window's cascade; None for a test that
            decodes no window.
        blend_alpha: The masking's blend.

    Returns:
        The decoder, its `decode_window` replaced by `decode`.

    """
    from legacy_specs import config_of, cpu, cpu_loss_policy

    cfg = config_of(cpu(cpu_loss_policy(blend_alpha)), blend_alpha=blend_alpha)
    dec = PlanDecoder(plan, cfg)
    # the stand-in replaces this instance's method, not the class's
    setattr(dec, "decode_window", decode)
    return dec


def stub_run(
    plan: WindowPlan,
    det_values: npt.ArrayLike,
    meas_lost: npt.ArrayLike | None,
    decode: WindowDecode,
    *,
    blend_alpha: float = 0.0,
    keep_corrections: bool = False,
) -> PlanRun:
    """
    Run `decode_plan` with `stub_decoder(plan, decode)`.

    Args:
        plan: The window plan.
        det_values: uint8 `[n_shots, n_det]`: the circuit's detector values.
        meas_lost: bool `[n_shots, n_meas]`: its loss flags; None on a
            lossless plan.
        decode: The stand-in for every window's cascade.
        blend_alpha: The masking's blend.
        keep_corrections: Gather every committed bit.

    Returns:
        `decode_plan`'s result.

    """
    dec = stub_decoder(plan, decode, blend_alpha=blend_alpha)
    return decode_plan(dec, det_values, meas_lost, keep_corrections=keep_corrections)


def sample_inputs(
    circuit: stim.Circuit, shots: int, seed: int, loss_rate: float = 3e-3
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """
    Sample a circuit's detector values, with random loss flags (stim does not
    simulate loss: only the decode's arithmetic is exercised, not physics).

    Args:
        circuit: The circuit.
        shots: The shots.
        seed: The seed of both.
        loss_rate: Each measurement's loss probability.

    Returns:
        uint8 `[shots, n_det]` and bool `[shots, n_meas]`.

    """
    det, _ = circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True
    )
    lost = np.random.default_rng(seed).random((shots, circuit.num_measurements))
    return det.astype(np.uint8), lost < loss_rate
