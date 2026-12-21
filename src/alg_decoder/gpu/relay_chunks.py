"""
Relay BP over a call (`run_phase`, called by `GpuRelayBP.run`): the prior
entries in turn, each over chunks of `batch_size` shots, each chunk's legs on
one CUDA-graph bundle whose live lanes are repacked into narrower bundles as
shots reach their quorum (`rebatch`).

A prior entry's per-shot results are one `RelayResults`; a chunk's own state
(bundle, width, lane -> shot map, recorded cosets) is a `Chunk`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from alg_decoder.contract import LADDER_MAX_OUT
from alg_decoder.loss.masking import FROZEN_THR

try:
    import cupy as cp
except ImportError:  # the decoder refuses to build without it
    cp = None

if TYPE_CHECKING:
    from alg_decoder.gpu.relay import GpuRelayBP, RelayPhase
    from alg_decoder.gpu.relay_graph import _RelayGraphBundle

logger = logging.getLogger(__name__)

#: A wire activity mask: bool (or uint8) `[n_wire, n_shots]`, True where the
#: factor graph's wire is lost (`masking.loss_masks`).
ActivityMask = npt.NDArray[np.bool_ | np.uint8]


def perturbed_prior_in(
    llr_nB: npt.NDArray[np.float32], scale: float, noise_std: float, seeds: list[int]
) -> npt.NDArray[np.float32]:
    """
    Build Lambda0 for one prior entry: `llr * scale * (1 + N(0, noise_std))` on
    the active mechanisms only.

    A frozen mechanism (at or above FROZEN_THR) passes through untouched, since
    the kernels pin it only while its prior stays there; a perturbed active one
    is clamped to LADDER_MAX_OUT so it cannot become frozen.

    Args:
        llr_nB: float32 `[n_mech, n_lanes]`, the per-shot masked prior, one
            lane per column.
        scale: the entry's prior scale.
        noise_std: the entry's relative noise.
        seeds: one noise seed per lane.

    Returns:
        float32 `[n_mech, n_lanes]`; `llr_nB` itself at `(1.0, 0.0)`.

    """
    if scale == 1.0 and noise_std == 0.0:
        return llr_nB
    out = llr_nB * np.float32(scale)
    if noise_std > 0.0:
        for b, seed in enumerate(seeds):
            noise = (
                np.random.default_rng(seed)
                .normal(0, noise_std, size=llr_nB.shape[0])
                .astype(np.float32)
            )
            out[:, b] *= np.float32(1.0) + noise
    frozen = llr_nB >= FROZEN_THR
    return np.where(frozen, llr_nB, np.minimum(out, np.float32(LADDER_MAX_OUT))).astype(
        np.float32
    )


def bucket_size(target: int, buckets: tuple[int, ...]) -> int:
    """
    Pick the rebatch bucket for `target` live lanes.

    A rebatch only shrinks (`target_B < n_lanes` in `run_chunk`).

    Args:
        target: live lanes.
        buckets: the bucket widths, ascending.

    Returns:
        The smallest bucket >= target, or the largest if target exceeds them
        all.

    """
    for b in buckets:
        if b >= target:
            return b
    return buckets[-1]


@dataclass
class RelayResults:
    """
    One prior entry's per-shot results over its R shots, in the order it relays
    them. A chunk writes each shot once: when a rebatch drops its lane, else
    when the chunk ends.

    Attributes:
        conv: bool `[R]`, True where the shot's quorum agreed on one coset.
        best_res: int32 `[R]`, the kept leg's residual.
        best_weight: float64 `[R]`, the kept leg's weight.
        best_corr: uint8 `[R, n]`, the kept leg's correction; `[R, 0]` if not
            downloaded.
        best_llr: float32 `[R, n]`, the kept leg's posterior; `[R, 0]` likewise.
        n_conv: int32 `[R]`, the converged legs.
        obs: uint8 `[R, n_obs]`, the kept correction's `L @ correction` mod 2.
        quorum_leg: int32 `[R]`, the leg (0 for leg 0) that reached `quorum`, or -1.
        conv_legs: int32 `[R, quorum]`, the first `quorum` converged legs; -1 pads.
        conv_weights: float32 `[R, quorum]`, their weights as the selection
            kernels compare them; inf pads.
        conv_obs: uint8 `[R, quorum, n_obs]`, their corrections' observables.

    """

    conv: npt.NDArray[np.bool_]
    best_res: npt.NDArray[np.int32]
    best_weight: npt.NDArray[np.float64]
    best_corr: npt.NDArray[np.uint8]
    best_llr: npt.NDArray[np.float32]
    n_conv: npt.NDArray[np.int32]
    obs: npt.NDArray[np.uint8]
    quorum_leg: npt.NDArray[np.int32]
    conv_legs: npt.NDArray[np.int32]
    conv_weights: npt.NDArray[np.float32]
    conv_obs: npt.NDArray[np.uint8]

    @classmethod
    def empty(
        cls,
        R: int,
        n: int,
        n_obs: int,
        *,
        quorum: int = 0,
        correction: bool = True,
        posterior: bool = True,
    ) -> RelayResults:
        """
        Start every shot unconverged, at the defaults a shot no chunk reached
        keeps.

        Args:
            R: number of shots.
            n: number of mechanisms.
            n_obs: number of observables.
            quorum: the width of the converged-leg records: the quorum when
                the relay records its legs (`GpuRelayBP.record_legs`), else 0.
            correction: download the kept legs' corrections.
            posterior: download the kept legs' posteriors.

        Returns:
            The results.

        """
        return cls(
            conv=np.zeros(R, dtype=bool),
            best_res=np.full(R, 999999, dtype=np.int32),
            best_weight=np.full(R, np.inf, dtype=np.float64),
            best_corr=np.zeros((R, n if correction else 0), dtype=np.uint8),
            best_llr=np.zeros((R, n if posterior else 0), dtype=np.float32),
            n_conv=np.zeros(R, dtype=np.int32),
            obs=np.zeros((R, n_obs), dtype=np.uint8),
            quorum_leg=np.full(R, -1, dtype=np.int32),
            conv_legs=np.full((R, quorum), -1, dtype=np.int32),
            conv_weights=np.full((R, quorum), np.inf, dtype=np.float32),
            conv_obs=np.zeros((R, quorum, n_obs), dtype=np.uint8),
        )

    def write(
        self,
        bundle: _RelayGraphBundle,
        lanes: npt.NDArray[np.integer[Any]],
        shots: npt.NDArray[np.integer[Any]],
        L_gpu: Any,
    ) -> None:
        """
        Write lanes `lanes` of `bundle` as shots `shots`: the leg each kept
        (minimum weight among the converged), its residual, its count of
        converged legs and its correction's observables.

        Args:
            bundle: the bundle the lanes sit in.
            lanes: the lanes to read.
            shots: each lane's shot, an index into these results.
            L_gpu: the observable matrix on the device, float32 cupyx CSR.

        """
        if lanes.size == 0:
            return
        lanes_d = cp.asarray(lanes)
        corr_d = bundle.corr[:, lanes_d]
        if self.best_llr.shape[1]:
            self.best_llr[shots] = cp.asnumpy(bundle.best_post[:, lanes_d]).T
        self.best_res[shots] = cp.asnumpy(bundle.best_res[lanes_d])
        self.best_weight[shots] = cp.asnumpy(bundle.best_weight[lanes_d]).astype(
            np.float64
        )
        if self.best_corr.shape[1]:
            self.best_corr[shots] = cp.asnumpy(corr_d).T
        self.n_conv[shots] = cp.asnumpy(bundle.n_conv[lanes_d])
        # float32 sums of 0/1 terms are exact; the parity in int32 (as
        # `Chunk.capture_cosets`)
        obs_d = (L_gpu @ corr_d.astype(cp.float32)).astype(cp.int32) % 2
        self.obs[shots] = cp.asnumpy(obs_d).T.astype(np.uint8)


@dataclass
class Chunk:
    """
    One chunk's relay: the bundle its lanes sit in and its width `n_lanes`, the
    lane -> shot map (`live_to_prior`; a padded dummy lane is shot -1), and the
    cosets each of its `cs` shots' converged legs recorded.

    Attributes:
        start: the chunk's first shot.
        cs: the chunk's shots.
        quorum: converged legs that must agree on one coset.
        bundle: the bundle the lanes sit in.
        n_lanes: the bundle's width.
        live_to_prior: int32 `[n_lanes]`, each lane's shot; -1 for a padded
            dummy lane.
        rec_cosets: per shot, the cosets its converged legs recorded, as
            bytes.
        rec_legs: per shot, those legs (0 for leg 0), in order; recorded
            only with `record`.
        rec_weights: per shot, those legs' correction weights; likewise.
        record: whether to record the legs and weights
            (`GpuRelayBP.record_legs`).
        num_recorded: int32 `[cs]`, the cosets recorded per shot.
        quorum_leg: int32 `[cs]`, the leg whose capture brought a shot's
            recorded cosets to `quorum`; -1 until then.

    """

    start: int
    cs: int
    quorum: int
    bundle: _RelayGraphBundle
    n_lanes: int
    live_to_prior: npt.NDArray[np.int32]
    rec_cosets: list[list[bytes]]
    rec_legs: list[list[int]]
    rec_weights: list[list[float]]
    num_recorded: npt.NDArray[np.int32]
    quorum_leg: npt.NDArray[np.int32]
    record: bool = False

    def capture_cosets(self, L_gpu: Any, leg: int) -> None:
        """
        Record the logical coset (`L @ correction`) of every real lane whose
        leg just converged, up to `quorum` per shot (with `record`, also the
        leg and the correction's weight), and `leg` as the `quorum_leg` of a
        shot this brings to `quorum`, where the selection kernels freeze it.

        Args:
            L_gpu: the observable matrix on the device, float32 cupyx CSR.
            leg: the leg that just ran, 0 for leg 0.

        """
        bnd, l2p = self.bundle, self.live_to_prior
        res = cp.asnumpy(bnd.residual)
        conv_lanes = np.nonzero(res == 0)[0]
        conv_lanes = conv_lanes[l2p[conv_lanes] >= 0]  # drop the padded dummy lanes
        if conv_lanes.size == 0:
            return
        gl = l2p[conv_lanes] - self.start
        keep = self.num_recorded[gl] < self.quorum
        conv_lanes = conv_lanes[keep]
        gl = gl[keep]
        if conv_lanes.size == 0:
            return
        lanes_d = cp.asarray(conv_lanes)
        corr_gpu = (bnd.posterior[:, lanes_d] < 0.0).astype(cp.float32)
        # float32 sums of 0/1 terms are exact; the parity in int32, not a
        # uint8 cast (a count past 255 does not convert to uint8)
        coset_gpu = (L_gpu @ corr_gpu).astype(cp.int32) % 2
        coset_h = cp.asnumpy(coset_gpu).T
        weight_h = cp.asnumpy(bnd.weight[lanes_d]) if self.record else None
        for j in range(conv_lanes.size):
            gi = int(gl[j])
            self.rec_cosets[gi].append(coset_h[j].tobytes())
            if weight_h is not None:
                self.rec_legs[gi].append(leg)
                self.rec_weights[gi].append(float(weight_h[j]))
            self.num_recorded[gi] += 1
            if self.num_recorded[gi] == self.quorum:
                self.quorum_leg[gi] = leg

    def write_records(self, out: RelayResults) -> None:
        """
        Write each shot's converged-leg records into `out` (`conv_legs`, ...);
        nothing without `record`.
        """
        if not self.record:
            return
        n_obs = out.conv_obs.shape[2]
        for i in range(self.cs):
            k = len(self.rec_legs[i])
            if k == 0:
                continue
            g = self.start + i
            out.conv_legs[g, :k] = self.rec_legs[i]
            out.conv_weights[g, :k] = self.rec_weights[i]
            out.conv_obs[g, :k] = np.frombuffer(
                b"".join(self.rec_cosets[i]), dtype=np.int32
            ).reshape(k, n_obs)

    def quorum_verdict(self) -> npt.NDArray[np.bool_]:
        """
        Decide each shot: accepted if and only if `quorum` converged legs were
        recorded and they all agree on the coset, in which the kept
        (minimum-weight) correction then lies.

        Returns:
            bool `[cs]`, True where accepted.

        """
        conv = np.zeros(self.cs, dtype=bool)
        for i in range(self.cs):
            cosets = self.rec_cosets[i]
            if len(cosets) >= self.quorum and len(set(cosets)) == 1:
                conv[i] = True
        return conv


def rebatch(tier: GpuRelayBP, chunk: Chunk, target_B: int, out: RelayResults) -> None:
    """
    Move `chunk`'s lanes into the decoder's width-`target_B` bundle: the live ones
    (`found == 0`) first, padded with already-frozen lanes (`found = 1`). The
    sweep and the selection kernels skip a frozen lane; the other kernels keep
    running BP on it, and `Chunk.capture_cosets` records no coset past its
    shot's quorum. The frozen lanes left over are dropped, their results
    written to `out` here.

    Args:
        tier: the relay decoder whose bundles and sweeper are used.
        chunk: the chunk to move; updated to the new bundle.
        target_B: the new width, at least the live lanes.
        out: the prior entry's results, written for the dropped lanes.

    """
    tier.rebatch_events += 1
    old_bundle = chunk.bundle
    live_idx_d = cp.where(old_bundle.found == 0)[0]
    frozen_idx_d = cp.where(old_bundle.found != 0)[0]
    live_count = int(live_idx_d.size)
    n_pad = target_B - live_count
    pad_idx_d = frozen_idx_d[:n_pad]
    new_order_d = cp.concatenate([live_idx_d, pad_idx_d])

    # a padded dummy lane (shot -1) is dropped without a write-back
    dropped_idx_h = cp.asnumpy(frozen_idx_d[n_pad:])
    dropped_idx_h = dropped_idx_h[chunk.live_to_prior[dropped_idx_h] >= 0]
    out.write(
        old_bundle, dropped_idx_h, chunk.live_to_prior[dropped_idx_h], tier._L_gpu
    )

    new_bundle = tier._get_bundle(target_B)
    new_bundle.det_values[...] = old_bundle.det_values[:, new_order_d]
    new_bundle.prior_in[...] = old_bundle.prior_in[:, new_order_d]
    new_bundle.best_post[...] = old_bundle.best_post[:, new_order_d]
    new_bundle.best_res[...] = old_bundle.best_res[new_order_d]
    new_bundle.best_weight[...] = old_bundle.best_weight[new_order_d]
    new_bundle.n_conv[...] = old_bundle.n_conv[new_order_d]
    new_bundle.corr[...] = old_bundle.corr[:, new_order_d]
    new_bundle.current_post[...] = old_bundle.current_post[:, new_order_d]
    # `posterior` moves too: the ladder reads it before `memory_iter_init`.
    # `prior` needs no permuting: `memory_iter_init` rewrites it before any read.
    new_bundle.posterior[...] = old_bundle.posterior[:, new_order_d]
    # the wire activity follows the same permutation, so a moved lane keeps
    # its own shot's loss mask
    sweeper = tier._sweeper
    if sweeper is not None:
        old_wa, _ = sweeper.ensure_batch(old_bundle.n_lanes)
        new_wa, _ = sweeper.ensure_batch(target_B)
        if sweeper.n_wire:
            new_wa[...] = old_wa[:, new_order_d]
        # the correlation patches' per-lane state too
        sweeper.permute_patch_state(old_bundle.n_lanes, target_B, new_order_d)

    new_bundle.found[...] = cp.concatenate(
        [
            cp.zeros(live_count, dtype=cp.uint8),
            cp.ones(n_pad, dtype=cp.uint8),
        ]
    )

    chunk.bundle, chunk.n_lanes = new_bundle, target_B
    chunk.live_to_prior = chunk.live_to_prior[cp.asnumpy(new_order_d)]


def _upload_chunk(
    tier: GpuRelayBP,
    bundle: _RelayGraphBundle,
    rem_det_values: npt.NDArray[np.uint8],
    chunk_start: int,
    cs: int,
    prior_idx: int,
    scale: float,
    noise_std: float,
    rem_channel_llr: npt.NDArray[np.float32] | None,
    wire_active: ActivityMask | None,
) -> None:
    """
    Upload the chunk's detector values, Lambda0 and ladder activity into
    `bundle`, its `bundle.n_lanes - cs` padding lanes dummy shots (zero
    detector values, base prior, inactive wires); before any graph launch.
    """
    n_var, n_lanes = tier.n, bundle.n_lanes
    chunk_end = chunk_start + cs
    pad = n_lanes - cs
    det_values_chunk = rem_det_values[chunk_start:chunk_end]
    if pad > 0:
        det_values_chunk = np.concatenate(
            [
                det_values_chunk,
                np.zeros(
                    (pad, det_values_chunk.shape[1]), dtype=det_values_chunk.dtype
                ),
            ],
            axis=0,
        )
    bundle.det_values[...] = cp.asarray(
        np.ascontiguousarray(det_values_chunk.T)
    )  # `[m, n_lanes]`

    if rem_channel_llr is None and scale == 1.0 and noise_std == 0.0:
        bundle.prior_in[...] = cp.broadcast_to(
            tier._channel_llr_d[:, None], (n_var, n_lanes)
        )
    else:
        # each shot's own prior; `perturbed_prior_in` leaves frozen mechanisms
        # at or above FROZEN_THR
        if rem_channel_llr is None:
            chunk_llr = np.tile(tier.channel_llr[None, :], (cs, 1))
        else:
            chunk_llr = rem_channel_llr[chunk_start:chunk_end]
        chunk_llr = np.ascontiguousarray(chunk_llr, dtype=np.float32)
        if pad > 0:
            pad_llr = np.tile(tier.channel_llr[None, :], (pad, 1)).astype(np.float32)
            chunk_llr = np.concatenate([chunk_llr, pad_llr], axis=0)
        seed_off = prior_idx * 10000 + chunk_start
        seeds = [
            (tier.BASE_SEED + seed_off + b * 997) & 0xFFFFFFFF for b in range(n_lanes)
        ]
        bundle.prior_in[...] = cp.asarray(
            perturbed_prior_in(
                np.ascontiguousarray(chunk_llr.T), scale, noise_std, seeds
            )
        )

    # The chunk's wire activity, zero-padded (inactive) to the bundle width;
    # after `_get_bundle`, which allocates the buffers the graphs record.
    if tier.blend_alpha > 0.0 and wire_active is not None:
        sweeper = tier._sweeper
        assert sweeper is not None  # blend_alpha is 0 without a sweeper
        wa = np.zeros((sweeper.n_wire, n_lanes), dtype=np.uint8)
        sel = np.arange(chunk_start, chunk_end, dtype=np.int64)
        wa[:, :cs] = np.asarray(wire_active, dtype=np.uint8)[:, sel]
        sweeper.set_active(wa, n_lanes)


def run_chunk(
    tier: GpuRelayBP,
    rem_det_values: npt.NDArray[np.uint8],
    chunk_start: int,
    batch_size: int,
    prior_idx: int,
    scale: float,
    noise_std: float,
    phase: RelayPhase,
    out: RelayResults,
    rem_channel_llr: npt.NDArray[np.float32] | None = None,
    deadline: float | None = None,
    wire_active: ActivityMask | None = None,
) -> None:
    """
    Relay the chunk of `rem_det_values` from `chunk_start` through every leg of
    `phase` under prior entry `prior_idx`, and write its shots to `out`.

    Args:
        tier: the relay decoder.
        rem_det_values: uint8 `[R, n_det]`, the shots the entry relays.
        chunk_start: the chunk's first shot in `rem_det_values`.
        batch_size: shots per chunk.
        prior_idx: the prior entry's index in `phase.priors`.
        scale: the entry's prior scale.
        noise_std: the entry's relative noise.
        phase: the relay's phase spec.
        out: the entry's results.
        rem_channel_llr: float32 `[R, n_mech]`, the shots' own priors; None for
            the tier's base prior.
        deadline: wall-clock time (`time.time()`) after which no further leg
            starts; None for no limit.
        wire_active: `[n_wire, R]`, the shots' wire activity.

    """
    R = rem_det_values.shape[0]
    chunk_end = min(chunk_start + batch_size, R)
    cs = chunk_end - chunk_start

    # The bundle runs at a standing width only, so the cache holds no bundle
    # per call size: `batch_size` for a wider call, else the smallest standing
    # width that holds it. The padding lanes are dummy shots (zero detector
    # values, base prior), frozen after leg 0, dropped by the first rebatch,
    # and mapped to shot -1, which no write-back or coset capture reads.
    widths = sorted({int(tier.batch_size), *tier.rebatch_buckets})
    n_lanes = batch_size if R > batch_size else next((w for w in widths if w >= cs), cs)
    pad = n_lanes - cs

    bundle = tier._get_bundle(n_lanes)
    _upload_chunk(
        tier,
        bundle,
        rem_det_values,
        chunk_start,
        cs,
        prior_idx,
        scale,
        noise_std,
        rem_channel_llr,
        wire_active,
    )
    chunk = Chunk(
        start=chunk_start,
        cs=cs,
        quorum=int(phase.quorum),
        bundle=bundle,
        n_lanes=n_lanes,
        live_to_prior=np.concatenate(
            [
                np.arange(chunk_start, chunk_start + cs, dtype=np.int32),
                np.full(pad, -1, dtype=np.int32),
            ]
        ),
        rec_cosets=[[] for _ in range(cs)],
        rec_legs=[[] for _ in range(cs)],
        rec_weights=[[] for _ in range(cs)],
        num_recorded=np.zeros(cs, dtype=np.int32),
        quorum_leg=np.full(cs, -1, dtype=np.int32),
        record=bool(tier.record_legs),
    )

    timing_debug = logger.isEnabledFor(logging.DEBUG)
    t_legs0 = time.time()

    bundle.gamma[...] = cp.full(tier.n, tier.gamma0_value(phase.gamma0))
    bundle.leg0_graph.launch(stream=tier._stream)
    tier.cost_lane_iters += int(n_lanes) * int(phase.gamma0_iters)
    tier.cost_real_lane_iters += int(cs) * int(phase.gamma0_iters)
    if prior_idx == 0:
        # later prior entries relay the same shots again: count them once
        tier.cost_shots += int(cs)

    chunk.capture_cosets(tier._L_gpu, 0)
    if pad > 0:
        # the dummies are frozen now; the next rebatch drops them
        bundle.found[cs:] = 1
    gamma_sched = tier._sample_gamma_sched(prior_idx, phase.n_runs)

    legs_run = 1
    for leg in range(1, phase.n_runs):
        live_count = int((chunk.bundle.found == 0).sum().get())
        if live_count == 0:
            break
        if tier.rebatch and live_count < chunk.n_lanes:
            target_B = bucket_size(live_count, tier.rebatch_buckets)
            if live_count <= target_B < chunk.n_lanes:
                if timing_debug:
                    logger.debug(
                        "[relay timing] rebatch n_lanes=%s -> %s (live_count=%s) "
                        "at leg=%s",
                        chunk.n_lanes,
                        target_B,
                        live_count,
                        leg,
                    )
                rebatch(tier, chunk, target_B, out)
        if deadline is not None and time.time() > deadline:
            # budget spent: shots without their quorum stay unconverged and
            # pass to the caller as such
            break
        chunk.bundle.gamma[...] = gamma_sched[leg]
        chunk.bundle.legN_graph.launch(stream=tier._stream)
        tier.cost_lane_iters += int(chunk.n_lanes) * int(phase.leg_max_iter)
        # real lanes still live at this leg
        tier.cost_real_lane_iters += min(int(live_count), int(cs)) * int(
            phase.leg_max_iter
        )
        chunk.capture_cosets(tier._L_gpu, leg)
        legs_run += 1

    if timing_debug:
        logger.debug(
            "[relay timing] n_lanes=%s cs=%s legs_run=%s/%s leg_wall_s=%.2fs",
            chunk.n_lanes,
            cs,
            legs_run,
            phase.n_runs,
            time.time() - t_legs0,
        )

    # the lanes still in the bundle; `rebatch` wrote the ones it dropped
    real = np.nonzero(chunk.live_to_prior >= 0)[0]
    out.write(chunk.bundle, real, chunk.live_to_prior[real], tier._L_gpu)
    out.conv[chunk_start : chunk_start + cs] = chunk.quorum_verdict()
    out.quorum_leg[chunk_start : chunk_start + cs] = chunk.quorum_leg
    chunk.write_records(out)


def run_phase(
    tier: GpuRelayBP,
    det_values: npt.NDArray[np.uint8],
    phase: RelayPhase,
    batch_size: int,
    channel_llr: npt.NDArray[np.float32] | None = None,
    deadline: float | None = None,
    *,
    wire_active: ActivityMask | None = None,
    correction: bool = True,
) -> dict[str, npt.NDArray[Any]]:
    """
    Relay every shot under `phase.priors` in turn, each entry over the shots no
    earlier entry accepted, in chunks of `batch_size`.

    Args:
        tier: the relay decoder.
        det_values: uint8 `[n_shots, n_det]`.
        phase: the relay's phase spec.
        batch_size: shots per chunk.
        channel_llr: float32 `[n_shots, n_mech]`, the shots' own priors; None
            for the tier's base prior.
        deadline: `time.time()` after which no leg, chunk or entry starts; None
            for no limit.
        wire_active: `[n_wire, n_shots]`, the shots' wire activity.
        correction: download the corrections; False leaves them on the card.

    Returns:
        Per shot, with `RelayResults`' dtypes and `n_shots` in place of R:
        "converged"; the accepted result, else the lowest-residual one over the
        entries: "best_res", "best_corr" (`[n_shots, 0]` without `correction`),
        "best_llr" (`[n_shots, 0]` unless `tier.return_posterior`), "obs";
        "best_weight" (inf unless accepted); "n_conv", "conv_legs",
        "conv_weights", "conv_obs" of the last entry that ran it (width 0
        unless `tier.record_legs`); "variant_idx" int32, the accepting entry,
        and "accept_leg" int32, its `quorum_leg`, both -1 for none.

    """
    n_shots = det_values.shape[0]
    n_var = tier.n
    n_obs = int(tier._L_gpu.shape[0])
    posterior = bool(tier.return_posterior)

    out_conv = np.zeros(n_shots, dtype=bool)
    out_res = np.full(n_shots, 999999, dtype=np.int32)
    out_weight = np.full(n_shots, np.inf, dtype=np.float64)
    out_corr = np.zeros((n_shots, n_var if correction else 0), dtype=np.uint8)
    out_llr = np.zeros((n_shots, n_var if posterior else 0), dtype=np.float32)
    out_obs = np.zeros((n_shots, n_obs), dtype=np.uint8)
    out_variant = np.full(n_shots, -1, dtype=np.int32)
    out_nconv = np.zeros(n_shots, dtype=np.int32)
    out_leg = np.full(n_shots, -1, dtype=np.int32)
    quorum = int(phase.quorum) if tier.record_legs else 0
    out_conv_legs = np.full((n_shots, quorum), -1, dtype=np.int32)
    out_conv_weights = np.full((n_shots, quorum), np.inf, dtype=np.float32)
    out_conv_obs = np.zeros((n_shots, quorum, n_obs), dtype=np.uint8)

    remaining_idx: npt.NDArray[np.integer[Any]] = np.arange(n_shots)

    for prior_idx, (scale, noise_std) in enumerate(phase.priors):
        if len(remaining_idx) == 0:
            break
        if deadline is not None and time.time() > deadline:
            break  # remaining shots stay unconverged, see run_chunk's own check
        R = len(remaining_idx)
        rem_det_values = det_values[remaining_idx]
        rem_channel_llr = (
            channel_llr[remaining_idx] if channel_llr is not None else None
        )
        res = RelayResults.empty(
            R, n_var, n_obs, quorum=quorum, correction=correction, posterior=posterior
        )

        with tier._stream:
            for chunk_start in range(0, R, batch_size):
                if deadline is not None and time.time() > deadline:
                    # the remaining chunks stay unconverged, as in run_chunk
                    break
                run_chunk(
                    tier,
                    rem_det_values,
                    chunk_start,
                    batch_size,
                    prior_idx,
                    scale,
                    noise_std,
                    phase,
                    res,
                    rem_channel_llr,
                    deadline=deadline,
                    # the remaining shots' masks, in rem_* order
                    wire_active=(
                        None if wire_active is None else wire_active[:, remaining_idx]
                    ),
                )

        out_nconv[remaining_idx] = res.n_conv
        out_conv_legs[remaining_idx] = res.conv_legs
        out_conv_weights[remaining_idx] = res.conv_weights
        out_conv_obs[remaining_idx] = res.conv_obs

        cg = remaining_idx[res.conv]
        if cg.size:
            loc = np.where(res.conv)[0]
            out_conv[cg] = True
            out_res[cg] = 0
            out_weight[cg] = res.best_weight[loc]
            out_corr[cg] = res.best_corr[loc]
            out_llr[cg] = res.best_llr[loc]
            out_obs[cg] = res.obs[loc]
            out_variant[cg] = prior_idx
            out_leg[cg] = res.quorum_leg[loc]

        nc = ~res.conv
        ncg = remaining_idx[nc]
        if ncg.size:
            loc = np.where(nc)[0]
            imp = res.best_res[loc] < out_res[ncg]
            upd_loc = loc[imp]
            upd_g = ncg[imp]
            out_res[upd_g] = res.best_res[upd_loc]
            out_corr[upd_g] = res.best_corr[upd_loc]
            out_llr[upd_g] = res.best_llr[upd_loc]
            out_obs[upd_g] = res.obs[upd_loc]
        remaining_idx = ncg

    return {
        "converged": out_conv,
        "best_llr": out_llr,
        "best_res": out_res,
        "best_weight": out_weight,
        "best_corr": out_corr,
        "obs": out_obs,
        "variant_idx": out_variant,
        "n_conv": out_nconv,
        "accept_leg": out_leg,
        "conv_legs": out_conv_legs,
        "conv_weights": out_conv_weights,
        "conv_obs": out_conv_obs,
    }


__all__ = [
    "Chunk",
    "RelayResults",
    "bucket_size",
    "perturbed_prior_in",
    "rebatch",
    "run_chunk",
    "run_phase",
]
