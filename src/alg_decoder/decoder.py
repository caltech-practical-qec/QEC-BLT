"""
The decoder: a config and one DEM -> a `Decoder`, which runs the config's
stages as a cascade.

    from alg_decoder import config
    from alg_decoder.decoder import Decoder

    dec = Decoder(config.named(config.TUNED), ctx)
    out = dec.decode(det_values, meas_lost)  # out.obs [n_shots, n_obs], out.result
    res = dec.decode_batch(batch)            # priors the caller computed

`ctx` is one DEM's `DemContext`, lossy or lossless. The decoder builds the
factor graph every stage sweeps under the config's loss model
(`loss.graph.factor_graph`). The stages work in the graph's columns, which add
one degenerate copy per further ladder node of a mechanism; the decoder takes
priors and returns corrections in the DEM's own mechanisms
(`FactorGraph.expand`, `FactorGraph.fold`).

`escalate` runs the stages in order: each answers the shots it accepts (or
consumes and fails) and passes the rest on, and no stage calls another.
Everything a call produces is returned in a `CascadeResult`; nothing
accumulates on the decoder or its stages between calls.
"""

from __future__ import annotations

import dataclasses
import functools
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.protocol import (
    ACCEPT_LABEL_DTYPE,
    Hint,
    ShotBatch,
    Stage,
    StageOut,
    to_obs,
)

if TYPE_CHECKING:
    from alg_decoder.config import Config
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph


@dataclasses.dataclass
class DecodeOutput:
    """
    What `Decoder.decode` returns.

    Attributes:
        obs: uint8 `[n_shots, n_obs]` the predicted logical flips.
        result: the `CascadeResult` (corrections, accept labels, failures,
            stats).
        wall_s: wall seconds inside the call.

    """

    obs: npt.NDArray[np.uint8]
    result: CascadeResult
    wall_s: float


@dataclasses.dataclass(frozen=True)
class StageStats:
    """
    What one stage did in one call.

    Attributes:
        name: the stage's name.
        shots: number of shots entering the stage.
        wall_s: wall seconds the stage's call took.
        cpu_s: process CPU seconds (all threads) while it ran.
        work: the stage's work, `StageOut.work`; None when it tallies none.

    """

    name: str
    shots: int
    wall_s: float
    cpu_s: float
    work: dict[str, Any] | None = None


@dataclasses.dataclass
class CascadeResult:
    """
    One call of the cascade (`escalate`), row-aligned with its batch.

    Attributes:
        corrections: int32 `[n_shots, n_mech]`; all-zero for a shot no stage
            accepted.
        accept_tier: `ACCEPT_LABEL_DTYPE` `[n_shots]` the accepting stage's
            label (its config's `label`), "none" if nothing accepted.
        accept_weight: float32 `[n_shots]` a relay stage's accepted-correction
            weight, NaN elsewhere.
        failed: bool `[n_shots]`, True where no stage accepted the shot.
        hints: row -> IP warm start, for failed rows the terminal stage gave
            one.
        reached: stage name -> bool `[n_shots]`, True where the shot entered it.
        stats: what each stage that ran did, in cascade order.
        ip_optimal: row -> whether an `ip` stage's accept was proven
            minimum-weight (else a time-limited incumbent).
        obs: row -> bool `[n_obs]`, for the rows a stage decoded to their
            observables and not to a correction (`ShotBatch.project`); their
            `corrections` row is all-zero.

    """

    corrections: npt.NDArray[np.int32]
    accept_tier: npt.NDArray[np.str_]
    accept_weight: npt.NDArray[np.float32]
    failed: npt.NDArray[np.bool_]
    hints: dict[int, Hint]
    reached: dict[str, npt.NDArray[np.bool_]]
    stats: list[StageStats] = dataclasses.field(default_factory=list)
    ip_optimal: dict[int, bool] = dataclasses.field(default_factory=dict)
    obs: dict[int, npt.NDArray[np.bool_]] = dataclasses.field(default_factory=dict)
    #: `corrections`' nonzero entries `(rows, columns, values)`, rows then
    #: columns ascending, where every answering stage named its own; else None
    entries: (
        tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.uint8]]
        | None
    ) = None

    def timing(self) -> dict[str, float]:
        """
        Sum each stage's wall time, CPU time and shots reached (`timing_of`).

        Returns:
            The sums, keyed `{name}_s`, `{name}_cpu_s`, `{name}_shots`.

        """
        return timing_of(self.stats)


# The cascade.


def run_cascade(
    stages: Iterable[Stage], batch: ShotBatch
) -> tuple[
    dict[int, dict[str, Any]],
    ShotBatch,
    dict[str, npt.NDArray[np.int64]],
    list[StageStats],
]:
    """
    Run a batch through a cascade; the first stage to answer a shot wins.

    Args:
        stages: the cascade's stages, in order.
        batch: the shots to decode.

    Returns:
        The results by shot id, the batch no stage consumed, the shot ids each
        stage saw, and a `StageStats` per stage run.

    Raises:
        ValueError: If the batch's shot ids repeat.
        RuntimeError: If a stage call does not answer or pass on each shot it
            was given exactly once (`check_split`).

    """
    ids = np.asarray(batch.shot_ids, dtype=np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError(
            f"the batch's shot ids repeat ({ids.size - np.unique(ids).size} "
            "duplicates): the cascade keys every result by shot id"
        )
    results: dict[int, dict[str, Any]] = {}
    seen: dict[str, npt.NDArray[np.int64]] = {}
    stats: list[StageStats] = []
    for stage in stages:
        if len(batch) == 0:
            break
        seen[stage.name] = np.asarray(batch.shot_ids)
        t0, c0 = time.time(), time.process_time()
        n_in = len(batch)
        out = stage.run(batch)
        check_split(stage.name, batch.shot_ids, out)
        stats.append(
            StageStats(
                stage.name,
                n_in,
                time.time() - t0,
                time.process_time() - c0,
                out.work,
            )
        )
        batch = out.rest
        for r in out.results:
            results[int(r["shot_id"])] = r
    return results, batch, seen, stats


def escalate(stages: Iterable[Stage], batch: ShotBatch, n_mech: int) -> CascadeResult:
    """
    Decode a batch by a cascade of stages (`run_cascade`).

    Shots no stage consumed, and shots a stage consumed but failed
    (`correction=None`), get the all-zero correction and are `failed`.

    Args:
        stages: the cascade's stages, in order.
        batch: the shots to decode.
        n_mech: number of mechanisms, the corrections' width.

    Returns:
        The `CascadeResult`, row-aligned with the batch.

    Raises:
        ValueError: If the batch's shot ids repeat.
        RuntimeError: If a stage call does not answer or pass on each shot it
            was given exactly once.

    """
    order = np.asarray(batch.shot_ids)
    results, _, seen, stats = run_cascade(stages, batch)
    row = {int(s): i for i, s in enumerate(order)}
    n_shots = len(order)
    corrections = np.zeros((n_shots, n_mech), dtype=np.int32)
    acc_tier = np.full(n_shots, "none", dtype=ACCEPT_LABEL_DTYPE)
    weight = np.full(n_shots, np.nan, dtype=np.float32)
    hints: dict[int, Hint] = {}
    ip_optimal: dict[int, bool] = {}
    obs: dict[int, npt.NDArray[np.bool_]] = {}
    # results that carry "set" (columns, values) are written from them; if all
    # do, the entries are kept for the window commit
    sets: dict[int, tuple[Any, Any]] | None = {}
    for sid, r in results.items():
        i = row[sid]
        if r.get("correction") is not None:
            if r.get("set") is not None:
                cols, bits = r["set"]
                corrections[i, cols] = bits
                if sets is not None:
                    sets[i] = (cols, bits)
            else:
                corrections[i] = r["correction"]
                sets = None
        elif r.get("obs") is not None:
            obs[i] = np.asarray(r["obs"], dtype=bool)
        acc_tier[i] = str(r.get("accept_tier", "none"))
        weight[i] = float(r.get("accept_weight", np.nan))
        if r.get("hint") is not None and r.get("correction") is None:
            hints[i] = r["hint"]
        if "ip_optimal" in r:
            ip_optimal[i] = bool(r["ip_optimal"])
    failed = np.array(
        [
            results.get(int(s), {}).get("correction") is None
            and results.get(int(s), {}).get("obs") is None
            for s in order
        ],
        dtype=bool,
    )
    reached: dict[str, npt.NDArray[np.bool_]] = {}
    for name, sids in seen.items():
        m = np.zeros(n_shots, dtype=bool)
        m[[row[int(s)] for s in sids]] = True
        reached[name] = m
    entries = None
    if sets is not None:
        at = sorted(sets)
        sizes = [len(sets[i][0]) for i in at]
        entries = (
            np.repeat(np.asarray(at, dtype=np.int64), sizes),
            np.concatenate([sets[i][0] for i in at] or [np.zeros(0, np.int64)]),
            np.concatenate([sets[i][1] for i in at] or [np.zeros(0, np.uint8)]),
        )
    return CascadeResult(
        corrections=corrections,
        accept_tier=acc_tier,
        accept_weight=weight,
        failed=failed,
        hints=hints,
        reached=reached,
        stats=stats,
        ip_optimal=ip_optimal,
        obs=obs,
        entries=entries,
    )


def check_split(name: str, shot_ids: npt.ArrayLike, out: StageOut) -> None:
    """
    Check that a stage call answered or passed on each shot exactly once.

    Args:
        name: the stage's name.
        shot_ids: the shot ids the stage was given.
        out: what the call returned.

    Raises:
        RuntimeError: If a shot was dropped, invented or returned twice.

    """
    given = np.sort(np.asarray(shot_ids, dtype=np.int64))
    answered = np.array([int(r["shot_id"]) for r in out.results], dtype=np.int64)
    back = np.concatenate([answered, np.asarray(out.rest.shot_ids, dtype=np.int64)])
    if np.array_equal(np.sort(back), given):
        return
    vals, n = np.unique(back, return_counts=True)
    raise RuntimeError(
        f"stage {name!r} was given {given.size} shots and answered {len(answered)} "
        f"and passed on {len(out.rest)}: shots it dropped "
        f"{np.setdiff1d(given, back)[:5].tolist()}, invented "
        f"{np.setdiff1d(back, given)[:5].tolist()}, returned twice "
        f"{vals[n > 1][:5].tolist()}; a stage must answer or pass on each "
        "shot it is given exactly once"
    )


def timing_of(stats: Iterable[StageStats]) -> dict[str, float]:
    """
    Sum per-stage wall / CPU seconds and decodes by stage.

    Args:
        stats: the `StageStats` to sum.

    Returns:
        The sums, keyed `{name}_s`, `{name}_cpu_s` and `{name}_shots` per
        stage name; the shot counts are ints.

    """
    t: dict[str, float] = {}
    for s in stats:
        t[f"{s.name}_s"] = t.get(f"{s.name}_s", 0.0) + s.wall_s
        t[f"{s.name}_cpu_s"] = t.get(f"{s.name}_cpu_s", 0.0) + s.cpu_s
        t[f"{s.name}_shots"] = t.get(f"{s.name}_shots", 0) + s.shots
    return t


def prepare_loss_batch(
    ctx: FactorGraph,
    det_values: npt.ArrayLike,
    meas_lost: npt.ArrayLike | None,
    *,
    blend_alpha: float,
    channel_llr: npt.ArrayLike | None = None,
) -> ShotBatch:
    """
    Build the masked `ShotBatch` of shots on a loss context.

    Args:
        ctx: the decoder's factor graph, with its loss block.
        det_values: uint8 `[n_shots, n_det]` the detector values.
        meas_lost: bool `[n_shots, n_meas]` the loss flags; None is refused.
        blend_alpha: the loss blend of the masking.
        channel_llr: float32 `[n_shots, n_mech]` priors that replace the
            masked ones (`loss.masking.override_priors`); None: the masked
            priors.

    Returns:
        The batch, shot ids `[0, n_shots)`, with the wire activity.

    Raises:
        ValueError: If the flags or priors do not fit the shots or context.

    """
    from alg_decoder.loss.masking import loss_masks, override_priors

    det_values = np.asarray(det_values, dtype=np.uint8)
    if meas_lost is None:
        raise ValueError("a loss context needs the shots' loss flags, got None")
    if np.shape(meas_lost)[0] != det_values.shape[0]:
        raise ValueError(
            f"loss flags for {np.shape(meas_lost)[0]} shots beside "
            f"{det_values.shape[0]} detector values: each shot needs its own row "
            "of both"
        )
    llr, wire_active = loss_masks(ctx, meas_lost, blend_alpha=blend_alpha)
    if channel_llr is not None:
        llr = override_priors(llr, channel_llr)
    return ShotBatch(
        det_values=det_values,
        channel_llr=llr,
        shot_ids=np.arange(det_values.shape[0]),
        wire_active=wire_active,
    )


# The decoder.


def has_gpu(cfg: Config) -> bool:
    """
    Tell whether a config has a GPU stage.

    Args:
        cfg: the config.

    Returns:
        True if any of its stages runs on the GPU.

    """
    from alg_decoder.stages.registry import KINDS

    return any(KINDS[s.kind].device == "gpu" for s in cfg.decoder.stages)


def cpu_entry(cfg: Config) -> str | None:
    """
    Find a config's first CPU stage.

    Args:
        cfg: the config.

    Returns:
        The first CPU stage's name; None if the cascade has no CPU stage.

    """
    from alg_decoder.stages.registry import KINDS

    return next(
        (s.name for s in cfg.decoder.stages if KINDS[s.kind].device == "cpu"), None
    )


class Decoder:
    """
    A config's cascade of stages on one DEM.

    Attributes:
        config: the `config.Config` it was built from.
        ctx: the DEM it decodes, its `DemContext`.
        graph: its factor graph under the config's loss model
            (`loss.graph.factor_graph`), which the masking reads and every
            stage is built on.
        blend_alpha: the config's loss blend.
        t1_chunk_scale: the BP stages' chunk widening.

    """

    def __init__(
        self,
        config: Config,
        ctx: DemContext,
        *,
        t1_chunk_scale: int = 1,
    ) -> None:
        """
        Build a decoder of a config on a DEM; the stages are built on first use.

        Args:
            config: the `config.Config`.
            ctx: the DEM's `DemContext`.
            t1_chunk_scale: widens the BP stages' chunks
                (`stages.gpu.t1_chunk_scale`); never changes a decode.

        Raises:
            TypeError: If `config` or `ctx` has the wrong type.
            ValueError: If the factor graph, its twins, its GPU widths or its
                priors fail their checks.

        """
        from alg_decoder.contract import check_gpu_widths
        from alg_decoder.dem_tools.context import DemContext
        from alg_decoder.loss.graph import factor_graph, refuse_anti_commons
        from alg_decoder.loss.masking import check_priors
        from alg_decoder.loss.soft_merge import check_twins_on_nodes

        _require_config(config)
        if not isinstance(ctx, DemContext):
            raise TypeError(f"a decoder takes a DemContext, got {type(ctx).__name__}")
        self.graph: FactorGraph = factor_graph(ctx, config.decoder.loss_model)
        refuse_anti_commons(self.graph)
        g = self.graph
        check_priors(g)  # no real prior may read as frozen
        check_twins_on_nodes(g, g.twin_pairs)
        if has_gpu(config):  # refused when loaded, before anything compiles
            check_gpu_widths(g.max_rounds, g.max_members, g.max_dummy)
        self.config = config
        self.ctx = ctx
        self.blend_alpha = config.decoder.blend_alpha
        self.t1_chunk_scale = int(t1_chunk_scale)

    @functools.cached_property
    def stages(self) -> list[Stage]:
        """
        The config's stages on the factor graph, built on first use
        (`stages.build.build_stages`).
        """
        from alg_decoder.stages.build import build_stages

        return build_stages(self.graph, self.config, t1_chunk_scale=self.t1_chunk_scale)

    @property
    def takes_device_priors(self) -> bool:
        """
        Whether every stage takes priors as a cupy array (builds the stages).
        """
        from alg_decoder.stages.build import takes_device_priors

        return takes_device_priors(self.stages)

    def decode(
        self,
        det_values: npt.ArrayLike,
        meas_lost: npt.ArrayLike | None = None,
        *,
        channel_llr: npt.ArrayLike | None = None,
        project: bool = True,
    ) -> DecodeOutput:
        """
        Decode a batch of shots.

        Args:
            det_values: uint8 `[n_shots, n_det]` the detector values.
            meas_lost: bool `[n_shots, n_meas]` the loss flags; None on a
                lossless context.
            channel_llr: float32 `[n_shots, n_mech]` priors in the DEM's
                mechanisms that replace the masked ones (loss context only).
            project: let a stage that can accept to the observables do so
                (`CascadeResult.obs`).

        Returns:
            The predicted observables, the `CascadeResult` and the wall time.

        Raises:
            ValueError: If an input does not fit the context.

        """
        t0 = time.perf_counter()
        det_values = np.asarray(det_values, dtype=np.uint8)
        if channel_llr is not None and not self.graph.num_measurements:
            raise ValueError(
                "per-shot priors are for the batch decoder on a loss context"
            )
        batch = self._batch(det_values, meas_lost, channel_llr)
        batch.project = bool(project)
        res = self._fold(escalate(self.stages, batch, int(self.graph.num_mech)))
        obs = self.pred_obs(res, det_values.shape[0]).astype(np.uint8)
        return DecodeOutput(obs, res, time.perf_counter() - t0)

    def decode_batch(self, batch: ShotBatch) -> CascadeResult:
        """
        Decode a `ShotBatch` whose priors the caller computed, in the DEM's
        mechanism order.

        Args:
            batch: the shots, with their priors and masks; the priors may be a
                cupy array where `takes_device_priors`.

        Returns:
            Its `CascadeResult`, corrections in the DEM's mechanisms.

        """
        batch = dataclasses.replace(
            batch, channel_llr=self.graph.expand(batch.channel_llr)
        )
        return self._fold(escalate(self.stages, batch, batch.channel_llr.shape[1]))

    def _fold(self, res: CascadeResult) -> CascadeResult:
        """
        Fold a result's corrections and IP warm starts from the graph's
        columns back onto the DEM's mechanisms (`FactorGraph.fold`).
        """
        g = self.graph
        if not g.copy_of.size:
            return res
        from alg_decoder.protocol import pack_hint, unpack_hint

        hints = {
            i: pack_hint(1.0 - 2.0 * g.fold(unpack_hint(h, g.num_mech)))
            for i, h in res.hints.items()
        }
        return dataclasses.replace(
            res, corrections=g.fold(res.corrections), hints=hints, entries=None
        )

    def _batch(
        self,
        det_values: npt.NDArray[np.uint8],
        meas_lost: npt.ArrayLike | None,
        channel_llr: npt.ArrayLike | None = None,
    ) -> ShotBatch:
        """Build the `ShotBatch` of `det_values`."""
        n_det, loss = int(self.ctx.num_detectors), self.graph
        if det_values.ndim != 2 or det_values.shape[1] != n_det:
            raise ValueError(
                f"detector values of shape {det_values.shape} for a graph with "
                f"{n_det} detectors"
            )
        if (
            loss.num_measurements == 0
        ):  # a lossless graph: every shot on the base priors
            if meas_lost is not None and np.size(meas_lost):
                raise ValueError(
                    "loss flags for a lossless graph (no measurements): they "
                    "would be ignored; pass None"
                )
            n_shots = det_values.shape[0]
            return ShotBatch(
                det_values=np.ascontiguousarray(det_values),
                channel_llr=np.tile(loss.channel_llr_base, (n_shots, 1)),
                shot_ids=np.arange(n_shots),
            )
        if channel_llr is not None:
            channel_llr = self.graph.expand(channel_llr)
        return prepare_loss_batch(
            loss,
            det_values,
            meas_lost,
            blend_alpha=self.blend_alpha,
            channel_llr=channel_llr,
        )

    def pred_obs(self, res: CascadeResult, n_shots: int) -> npt.NDArray[np.bool_]:
        """
        Predict the observables: projected rows as decoded, the rest as
        `L @ correction mod 2`.

        Args:
            res: the cascade's result.
            n_shots: number of shots of the batch.

        Returns:
            bool `[n_shots, n_obs]` the predicted observables.

        """
        if not res.obs:
            return to_obs(self.ctx.L_csr, res.corrections)
        pred = np.zeros((n_shots, self.ctx.L_csr.shape[0]), dtype=bool)
        rows = np.setdiff1d(np.arange(n_shots), np.fromiter(res.obs, dtype=np.int64))
        pred[rows] = to_obs(self.ctx.L_csr, res.corrections[rows])
        for i, o in res.obs.items():
            pred[i] = o
        return pred


def _require_config(cfg: object) -> None:
    from alg_decoder.config import Config

    if not isinstance(cfg, Config):
        raise TypeError(f"a decoder is built from a config.Config, got {cfg!r}")


__all__ = [
    "CascadeResult",
    "DecodeOutput",
    "Decoder",
    "StageStats",
    "check_split",
    "cpu_entry",
    "escalate",
    "run_cascade",
    "has_gpu",
    "prepare_loss_batch",
    "timing_of",
]
