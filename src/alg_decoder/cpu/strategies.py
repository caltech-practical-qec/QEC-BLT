"""
The five per-shot CPU strategies P0 to P4, each run as a cascade stage.

Each strategy takes all its settings at construction (`stages.cpu` builds
them), so two copies with different settings can coexist in one stack. Their
only common part is the interface `run(dec, shot) -> correction | None`.
Seed derivations, prior construction and variant order are part of the
decode: changing any of them changes decodes. Seeds derive from per-strategy
constants, not stack position, so reordering a stack does not
change any strategy's random stream.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .bp import LegContext
    from .engine import CpuEngine
    from .relay import CosetTally, RelayResult

    class Strategy(Protocol):
        """
        The strategy interface: `P0Sweep` .. `P4RelayTable`, or any class like
        them.

        Attributes:
            method: the label its accepts are recorded under ("bp_p0" ..
                "bp_p4").

        """

        method: str

        def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
            """Run the block on one shot; the accepted correction, or None."""


__all__ = [
    "BASE_SEED",
    "MemRelay",
    "P0Sweep",
    "P1PriorRelay",
    "P2QuorumRelay",
    "P3SingleSweep",
    "P4RelayTable",
    "ShotState",
]

#: Default base of every leg's seed; overridable per engine (`base_seed=`) for
#: repeated randomized decodes. Changing it changes decodes.
BASE_SEED = 12345
# The per-strategy seed blocks (P1 0, P2 50k, P3 300k, P4 400k, stepped by
# 10000 per prior or variant) overlap when a strategy has enough variants (P1
# from six priors, P2 from 26 variants, P3 from 11); each strategy derives its
# seeds from a base by its own formula.


@dataclass
class ShotState:
    """
    Mutable per-shot state for one `CpuEngine.run_block` call (thread-local).

    Attributes:
        det_values: uint8 `[n_det]` the shot's detector values.
        channel_llr: float32 `[n_mech]` the shot's channel LLRs.
        key: the shot's seed key (`engine.shot_key`).
        buffers: the shot's `bp.LegContext`, handed to every leg.
        num_mech: number of mechanisms, `n_mech`.
        budget: BP wall budget in seconds; None disables.
        t_start: the budget's clock start (`time.time()`).
        best_res: the residual of `best_llr`; a large sentinel by default, so
            the first `track` always records.
        best_llr: float32 `[n_mech]` the lowest-residual posterior of the legs
            that did not accept, over all strategies so far: the IP's warm
            start.

    """

    det_values: npt.NDArray[np.uint8]
    channel_llr: npt.NDArray[np.float32]
    key: int
    buffers: LegContext
    num_mech: int
    budget: float | None = None
    t_start: float | None = None
    best_res: int = 2**31
    best_llr: npt.NDArray[np.float32] | None = None

    def track(self, res: int, llr: npt.NDArray[np.float32] | None) -> None:
        """
        Keep `llr` as the best posterior if its residual `res` is lower (a
        relay that kept no posterior reports None at a residual too high to
        be kept).
        """
        if res < self.best_res:
            self.best_res, self.best_llr = res, llr

    def bp_over(self) -> bool:
        """Whether the shot has a budget and is past it."""
        # a budget comes with its clock (`engine.CpuEngine.run_block`)
        return (
            self.budget is not None
            and time.time() - cast(float, self.t_start) > self.budget
        )


def _scaled_prior(
    channel_llr: npt.NDArray[np.float32],
    scale: float,
    noise_std: float,
    seed: int,
    n_mech: int,
) -> npt.NDArray[np.float32]:
    """
    Return `channel_llr * scale * (1 + N(0, noise_std))`, contiguous float32.

    At noise 0 no noise is drawn. Scaling the frozen mechanisms too is
    harmless: they are trimmed from the shot's view.
    """
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, noise_std, size=n_mech).astype(np.float32)
        return np.ascontiguousarray(channel_llr * scale * (1.0 + noise))
    return np.ascontiguousarray(channel_llr * scale)


class _Votes:
    """
    A consensus strategy's attempts on one shot, settled one at a time.

    Consensus (P0, P1, P3) k > 1: a converged attempt is a vote on the
    logical coset. The strategy accepts once k votes agree; two converged
    attempts that disagree escalate the shot. k = 1 is first-converged-wins.
    """

    #: `offer`'s "go on to the block's next attempt".
    NEXT = object()

    dec: CpuEngine
    need: int
    keys: set[bytes]
    first: npt.NDArray[np.uint8] | None
    n: int

    def __init__(self, dec: CpuEngine, need: int) -> None:
        self.dec, self.need = dec, int(need)
        self.keys, self.first, self.n = set(), None, 0

    def offer(
        self,
        shot: ShotState,
        conv: bool,
        corr: npt.NDArray[np.uint8] | None,
        res: int,
        llr: npt.NDArray[np.float32] | None,
    ) -> object:
        """
        Settle one attempt's outcome.

        Args:
            shot: the shot, whose best posterior an unconverged attempt
                updates (`track`).
            conv: whether the attempt converged.
            corr: uint8 `[n_mech]` a converged attempt's correction; None
                when unconverged.
            res: the attempt's residual.
            llr: float32 `[n_mech]` the attempt's posterior (a relay's best
                kept one, which may be None).

        Returns:
            The correction to accept, None when two votes disagree, or `NEXT`.

        """
        if not conv:
            shot.track(res, llr)
            return self.NEXT
        if self.need <= 1:
            return corr
        # converged: the attempt has its correction
        self.keys.add(self.dec._coset_key(cast("npt.NDArray[np.uint8]", corr)))
        if len(self.keys) > 1:
            return None
        if self.first is None:
            self.first = corr
        self.n += 1
        return self.first if self.n >= self.need else self.NEXT


def _quorum_state(
    quorum: int, stop_nconv: int, *, distinct: bool = False
) -> tuple[CosetTally | None, int]:
    """
    Build the vote tally and the converged-leg cap of P2 and P4.

    The tally is shared across the calling strategy's variants. The cap is
    raised to `quorum` so the quorum stays reachable. `quorum=1` returns no
    tally: first-converged-leg-wins.
    """
    from .relay import CosetTally

    tally = CosetTally(quorum, distinct=distinct) if quorum > 1 else None
    return tally, max(stop_nconv, quorum)


def _check_consensus(block: str, consensus: int, attempts: int) -> None:
    """Refuse a consensus of more legs than the strategy runs (never reachable)."""
    if int(consensus) > 1 and int(consensus) > attempts:
        raise ValueError(
            f"{block} consensus={consensus} needs at least that many legs; the "
            f"block runs {attempts}"
        )


@dataclass
class P0Sweep:
    """
    P0: cheap single BP legs over prior-scale/noise variants.

    Attributes:
        variants: `(label, scale, noise_std, seed_offset)` per leg.
        iters: iterations per leg at most.
        alpha_max: the normalization schedule's ceiling.
        tau: the schedule's time constant.
        consensus: legs that must agree on the observables (1:
            first-converged-wins).
        method: the label its accepts are recorded under.

    """

    variants: Sequence[tuple[str, float, float, int]]
    iters: int
    alpha_max: float
    tau: float
    consensus: int
    method: str = "bp_p0"

    def __post_init__(self) -> None:
        _check_consensus("P0Sweep", self.consensus, len(self.variants))

    def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
        """
        Run the variants' legs on one shot.

        Args:
            dec: the engine.
            shot: the shot's state.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None.

        """
        alpha = dec._alpha_for(self.iters, self.alpha_max, self.tau)
        votes = _Votes(dec, self.consensus)
        for vi, (_label, scale, noise_std, seed_offset) in enumerate(self.variants):
            seed = (dec.base_seed + seed_offset + shot.key * 7 + vi * 13) & 0xFFFFFFFF
            prior = _scaled_prior(
                shot.channel_llr, scale, noise_std, seed, shot.num_mech
            )
            conv, res, llr = dec._call_bp(
                shot.det_values, prior, self.iters, alpha, seed, shot.buffers
            )
            corr = (llr < 0).astype(np.uint8) if conv else None
            out = votes.offer(shot, conv, corr, res, llr)
            if out is not _Votes.NEXT:
                return cast("npt.NDArray[np.uint8] | None", out)
        return None


@dataclass
class P1PriorRelay:
    """
    P1: gamma-remix relay legs, one group per prior scale.

    Attributes:
        priors: the prior scales, one relay each.
        runs: legs per relay at most.
        iters: iterations per leg at most.
        alpha_max: the normalization schedule's ceiling.
        tau: the schedule's time constant.
        consensus: relays that must agree on the observables (1:
            first-converged-wins).
        method: the label its accepts are recorded under.

    """

    priors: Sequence[float]
    runs: int
    iters: int
    alpha_max: float
    tau: float
    consensus: int
    method: str = "bp_p1"

    def __post_init__(self) -> None:
        _check_consensus("P1PriorRelay", self.consensus, len(self.priors))

    def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
        """
        Run one remix relay per prior scale on one shot.

        Args:
            dec: the engine.
            shot: the shot's state.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None.

        """
        alpha = dec._alpha_for(self.iters, self.alpha_max, self.tau)
        votes = _Votes(dec, self.consensus)
        for pi, prior_scale in enumerate(self.priors):
            seed_base = dec.base_seed + pi * 10000
            conv, corr, res, llr = dec._relay_bp(
                shot.det_values,
                prior_scale,
                self.runs,
                self.iters,
                alpha,
                seed_base,
                shot.key,
                shot.buffers,
                channel_llr=shot.channel_llr,
            )
            out = votes.offer(shot, conv, corr, res, llr)
            if out is not _Votes.NEXT:
                return cast("npt.NDArray[np.uint8] | None", out)
        return None


@dataclass(frozen=True)
class MemRelay:
    """
    The mem relay's settings (`relay.RelayMixin._relay_bp_mem`).

    Leg 0 runs a constant `gamma0` for `gamma0_iters` iterations; legs 1..
    draw each variable's gamma from gamma_center +- gamma_width / 2, which may
    be negative.

    Attributes:
        gamma0: the warm-up leg's constant gamma.
        gamma0_iters: the warm-up leg's iterations.
        gamma_center: the center of the later legs' gamma range.
        gamma_width: the width of that range.
        ladder: run the ladder sweep in its legs; without it the mem relay
            uses static loss priors even under the ladder policy.

    """

    gamma0: float
    gamma0_iters: int
    gamma_center: float
    gamma_width: float
    ladder: bool


@dataclass
class P2QuorumRelay:
    """
    P2: relay ensemble with coset-quorum acceptance pooled across variants.

    A converged leg votes for its logical coset in a tally shared across the
    variants; a coset is accepted at `quorum` votes, and a shot whose legs
    never agree escalates. The tally is pooled because legs within one variant
    are seeded from each other and agree almost by construction. `relay_kind`
    picks the relay; the acceptance is the same.

    Attributes:
        variants: `(prior_scale, noise_std)` per variant, one relay each.
        runs: legs per relay at most.
        iters: iterations per leg at most.
        alpha_max: the normalization schedule's ceiling.
        tau: the schedule's time constant.
        quorum: votes a coset needs (1: first-converged-leg-wins); > 1 needs L.
        stop_nconv: converged legs per variant that did not win after which the
            variant gives up.
        relay_kind: "remix" or "mem".
        mem: the mem relay's settings, set if and only if `relay_kind` is "mem".
        seed_block: the strategy's seed constant.
        method: the label its accepts are recorded under.

    Raises:
        ValueError: If `relay_kind` is unknown or disagrees with `mem`.

    """

    variants: Sequence[tuple[float, float]]
    runs: int
    iters: int
    alpha_max: float
    tau: float
    quorum: int
    stop_nconv: int
    relay_kind: str
    mem: MemRelay | None
    seed_block: int = 50000
    method: str = "bp_p2"

    def __post_init__(self) -> None:
        if self.relay_kind not in ("remix", "mem"):
            raise ValueError(
                f"relay_kind must be 'remix' or 'mem', got {self.relay_kind!r}"
            )
        if (self.mem is not None) != (self.relay_kind == "mem"):
            raise ValueError(
                "the mem relay's settings are set exactly when relay_kind is "
                f"'mem' (relay_kind {self.relay_kind!r}, mem {self.mem})"
            )

    def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
        """
        Run one relay per variant on one shot, under the strategy's quorum.

        Args:
            dec: the engine.
            shot: the shot's state.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None.

        """
        alpha = dec._alpha_for(self.iters, self.alpha_max, self.tau)
        relay: Callable[..., RelayResult]
        if self.relay_kind == "mem":
            # `mem` is set under "mem" (`__post_init__`)
            relay = functools.partial(dec._relay_bp_mem, mem=cast(MemRelay, self.mem))
        else:
            relay = dec._relay_bp
        tally, stop_nconv = _quorum_state(self.quorum, self.stop_nconv)
        for pi, (ps, noise_std) in enumerate(self.variants):
            seed_base = dec.base_seed + self.seed_block + pi * 10000
            bl = (
                _scaled_prior(
                    shot.channel_llr,
                    ps,
                    noise_std,
                    seed_base + shot.key * 997,
                    shot.num_mech,
                )
                if noise_std > 0
                else None
            )
            conv, corr, res, llr = relay(
                shot.det_values,
                ps,
                self.runs,
                self.iters,
                alpha,
                seed_base,
                shot.key,
                shot.buffers,
                base_llr=bl,
                channel_llr=shot.channel_llr,
                tally=tally,
                stop_nconv=stop_nconv,
                alpha_max=self.alpha_max,
                tau=self.tau,
            )
            if conv:
                return corr
            shot.track(res, llr)
        return None


@dataclass
class P3SingleSweep:
    """
    P3: the heaviest single-leg sweep.

    Per-variant iteration caps, several seeds for noisy variants, and wall
    budget checks between variants (the only strategy that checks inside its
    run), since one hard shot could otherwise overrun the budget many times.

    Attributes:
        variants: `(label, prior_scale, iters, noise_std, alpha_max)` per
            variant.
        n_seeds: seeds per noisy variant (a noiseless one runs once).
        tau: the schedule's time constant.
        consensus: legs that must agree on the observables (1:
            first-converged-wins).
        seed_block: the strategy's seed constant.
        method: the label its accepts are recorded under.

    """

    variants: Sequence[tuple[str, float, int, float, float]]
    n_seeds: int
    tau: float
    consensus: int
    seed_block: int = 300000
    method: str = "bp_p3"

    def __post_init__(self) -> None:
        legs = sum(self.n_seeds if v[3] > 0 else 1 for v in self.variants)
        _check_consensus("P3SingleSweep", self.consensus, legs)

    def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
        """
        Run the variants' legs on one shot, checking the budget between
        variants.

        Args:
            dec: the engine.
            shot: the shot's state.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None (also when the
            budget runs out).

        """
        votes = _Votes(dec, self.consensus)
        for vi, (_label, ps, iters, noise_std, alpha_max) in enumerate(self.variants):
            if shot.bp_over():
                return None
            alpha = dec._alpha_for(iters, alpha_max, self.tau)
            n_seeds = self.n_seeds if noise_std > 0 else 1
            for si in range(n_seeds):
                seed = (
                    dec.base_seed
                    + self.seed_block
                    + vi * 10000
                    + shot.key * 13
                    + si * 7
                ) & 0xFFFFFFFF
                prior = _scaled_prior(
                    shot.channel_llr, ps, noise_std, seed, shot.num_mech
                )
                conv, res, llr = dec._call_bp(
                    shot.det_values, prior, iters, alpha, seed, shot.buffers
                )
                corr = (llr < 0).astype(np.uint8) if conv else None
                out = votes.offer(shot, conv, corr, res, llr)
                if out is not _Votes.NEXT:
                    return cast("npt.NDArray[np.uint8] | None", out)
        return None


@dataclass
class P4RelayTable:
    """
    P4: last-resort remix relay variants, each with its own leg count and
    prior noise.

    `quorum` is P2's coset-quorum rule. `quorum_distinct` counts distinct
    variants instead of votes, so one variant's warm-started legs cannot
    confirm a wrong coset, at the cost of failing shots only one variant
    solves. Quorum > 1 needs L.

    Attributes:
        variants: `(label, prior_scale, noise_std, runs, iters, alpha_max)` per
            variant; non-empty.
        tau: the schedule's time constant.
        quorum: votes a coset needs (1: first-converged-leg-wins).
        quorum_distinct: count distinct variants instead of votes.
        stop_nconv: converged legs per variant that did not win after which the
            variant gives up.
        seed_block: the strategy's seed constant.
        method: the label its accepts are recorded under.

    Raises:
        ValueError: If the table is empty or the quorum settings are
            unreachable or have no effect.

    """

    variants: list[tuple[str, float, float, int, int, float]]
    tau: float
    quorum: int
    quorum_distinct: bool
    stop_nconv: int
    seed_block: int = 400000
    method: str = "bp_p4"

    def __post_init__(self) -> None:
        if not self.variants:
            # an empty table would look like a strategy that ran and failed
            raise ValueError(
                "an empty relay table runs no relay: drop the stage instead"
            )
        if self.quorum_distinct and self.quorum <= 1:
            raise ValueError(
                "quorum_distinct=True with quorum<=1 is a no-op (one distinct "
                "voter is first-converged-leg-wins); set quorum>=2 or drop the "
                "distinct flag"
            )
        # each variant casts at most one distinct vote per coset, so a quorum
        # above the variant count can never accept
        if self.quorum_distinct and self.quorum > len(self.variants):
            raise ValueError(
                f"quorum_distinct=True needs quorum <= len(variants) "
                f"distinct variants to ever accept, got quorum={self.quorum} "
                f"with {len(self.variants)} variant(s)"
            )

    def run(self, dec: CpuEngine, shot: ShotState) -> npt.NDArray[np.uint8] | None:
        """
        Run one remix relay per variant on one shot, under the strategy's quorum.

        Args:
            dec: the engine.
            shot: the shot's state.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None.

        """
        tally, stop_nconv = _quorum_state(
            self.quorum, self.stop_nconv, distinct=self.quorum_distinct
        )
        for ri, (_rlabel, rps, rns, rruns, riters, ram) in enumerate(self.variants):
            # a seed block per variant, so equal prior scales still differ
            relay_seed_base = dec.base_seed + self.seed_block + ri * 10000
            bl = _scaled_prior(
                shot.channel_llr,
                rps,
                rns,
                relay_seed_base + shot.key * 997,
                shot.num_mech,
            )
            alpha = dec._alpha_for(riters, ram, self.tau)
            conv, corr, res, llr = dec._relay_bp(
                shot.det_values,
                rps,
                rruns,
                riters,
                alpha,
                relay_seed_base,
                shot.key,
                shot.buffers,
                base_llr=bl,
                channel_llr=shot.channel_llr,
                tally=tally,
                stop_nconv=stop_nconv,
                voter=ri,
            )
            if conv:
                return corr
            shot.track(res, llr)
        return None
