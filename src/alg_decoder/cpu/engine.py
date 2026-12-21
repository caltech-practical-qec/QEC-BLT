"""
The CPU engine: the check-serial kernel's state for one graph, and its loss
policy.

`CpuEngine` holds what every CPU strategy shares on a graph: the C kernel's
handle, H and its views, the packed factor graph and the `LossPolicy`.
`run_block` runs one strategy on one shot; each `stage.CpuStage` calls it.
Every leg's seed derives from the shot's detector values (`shot_key`).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from .bp import BPLegsMixin
from .relay import RelayMixin
from .strategies import BASE_SEED, ShotState

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

    from .stage import ShotCarry
    from .strategies import MemRelay, Strategy

logger = logging.getLogger(__name__)

__all__ = [
    "CpuEngine",
    "LossPolicy",
    "shot_key",
]


@dataclass(frozen=True)
class LossPolicy:
    """
    How the engine treats a shot's loss block, for every strategy it runs.

    "mask": static per-mechanism loss priors for the whole decode; the three
    ladder settings are None. "ladder": the ladder sweep runs inside every leg
    every `ladder_every` iterations, damped by `loss_damping`, at `blend_alpha`
    in (0, 1] (the weight of the live estimate against the static prior).
    "mask" is not the ladder at blend 0: the ladder kernel would reset every
    leg's loss block to the unscaled static prior, where mask mode keeps the
    leg's own scaled, noised prior. The decoder's blend fixes the policy (`of`).

    Attributes:
        loss_mode: "mask" or "ladder".
        blend_alpha, ladder_every, loss_damping: the ladder's settings above;
            None under "mask".

    Raises:
        ValueError: If the mode or the settings are inconsistent.

    """

    loss_mode: str
    blend_alpha: float | None
    ladder_every: int | None
    loss_damping: float | None

    def __post_init__(self) -> None:
        if self.loss_mode not in ("mask", "ladder"):
            raise ValueError(
                f"loss_mode must be 'mask' or 'ladder', got {self.loss_mode!r}"
            )
        settings = ("blend_alpha", "ladder_every", "loss_damping")
        unset = [f for f in settings if getattr(self, f) is None]
        if self.loss_mode == "mask" and len(unset) != len(settings):
            raise ValueError(
                f"the mask policy reads no ladder setting: {sorted(settings)} "
                "must be None"
            )
        if self.loss_mode == "ladder":
            if unset:
                raise ValueError(f"the ladder policy needs {unset}")
            # set: `unset` is empty here
            if int(cast(int, self.ladder_every)) < 1:
                raise ValueError(
                    f"ladder_every={self.ladder_every} must be >= 1: the sweep "
                    "runs every that many iterations"
                )
            if not 0.0 < cast(float, self.loss_damping) <= 1.0:
                raise ValueError(
                    f"loss_damping={self.loss_damping} outside (0, 1]: the "
                    "sweep's update is a blend with the leg's own estimate"
                )
            if not cast(float, self.blend_alpha) > 0.0:
                raise ValueError(
                    f"the ladder at blend_alpha={self.blend_alpha} is not the "
                    "static-prior decoder (the ladder kernel resets each leg's "
                    "loss block to the unscaled static prior); for static loss "
                    "priors use the mask policy"
                )

    @classmethod
    def of(
        cls, blend_alpha: float, ladder_every: int | None, loss_damping: float | None
    ) -> LossPolicy:
        """
        Build the policy for a decoder blend: the mask at 0, else the ladder.

        Args:
            blend_alpha: the decoder's loss blend.
            ladder_every: the ladder's sweep period, read only above 0.
            loss_damping: the ladder's damping, read only above 0.

        Returns:
            The policy.

        """
        if blend_alpha > 0:
            return cls("ladder", float(blend_alpha), ladder_every, loss_damping)
        return cls("mask", None, None, None)


def shot_key(det_values: npt.ArrayLike) -> int:
    """
    Compute a shot's seed key: a 32-bit hash of its detector values.

    Every leg's seed derives from it (with the strategy's seed constant and
    `base_seed`), so a shot decodes the same in any batch, shard or cascade
    position.

    Args:
        det_values: uint8 `[n_det]` the shot's detector values.

    Returns:
        The key, in `[0, 2**32)`.

    """
    packed = np.packbits(np.asarray(det_values, dtype=np.uint8))
    digest = hashlib.blake2b(packed.tobytes(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


class CpuEngine(BPLegsMixin, RelayMixin):
    """
    The CPU engine for a fixed graph H: the C kernel's state, its legs, and
    `run_block` (one strategy on one shot).

    Thread-safe for concurrent shots: the C kernel releases the GIL, each shot
    gets its own scratch buffers, and the shared alpha-schedule cache holds
    only deterministic values (a race computes one schedule twice).

    Attributes:
        bp_wall_budget_s: the per-shot wall budget in seconds, or None.
        policy: the loss policy.
        base_seed: the seed every leg's seed derives from.

    """

    def __init__(
        self,
        H: sp.spmatrix | npt.ArrayLike,
        *,
        policy: LossPolicy,
        stack: Sequence[Strategy],
        bp_wall_budget_s: float | None = None,
        L: sp.spmatrix | npt.ArrayLike | None = None,
        base_seed: int = BASE_SEED,
        ladder_ctx: FactorGraph | DemContext | None = None,
    ) -> None:
        """
        Build the engine and admit each strategy of `stack` (`admit`).

        Args:
            H: `[n_det, n_mech]` the graph, sparse or dense.
            policy: the loss policy.
            stack: the strategies.
            bp_wall_budget_s: per-shot wall budget in seconds, None for none.
                The clock is the shot's own time in its CPU stages, checked
                after each strategy and between P3's variants; a shot past it
                fails, its best posterior kept as the IP's warm start. With a
                budget a decode depends on machine load and the rest of the
                batch, so a capped LER is comparable only at the same budget.
            L: `[n_obs, n_mech]` the DEM observable matrix, needed only for
                coset quorum and consensus; None: no strategy may vote.
            base_seed: the seed every leg's seed derives from.
            ladder_ctx: the DEM whose factor graph the ladder legs sweep (the
                graph itself, or a `DemContext`); required under the ladder
                policy.

        Raises:
            TypeError: If `policy` is not a `LossPolicy`.
            ValueError: If the stack is empty, a strategy is refused, or the
                kernels cannot take the graph or context.

        """
        self.bp_wall_budget_s = (
            float(bp_wall_budget_s) if bp_wall_budget_s is not None else None
        )
        if not isinstance(policy, LossPolicy):
            raise TypeError(f"policy: a LossPolicy, got {type(policy).__name__}")
        self._stack, self.policy = list(stack), policy
        if not self._stack:
            raise ValueError("a CPU engine needs at least one strategy")
        self.base_seed = int(base_seed)
        self._L = None if L is None else sp.csr_matrix(L).astype(np.uint8)
        self._init_engine(H, ladder_ctx=ladder_ctx)
        for block in self._stack:
            self.admit(block)

    def admit(self, block: Strategy) -> None:
        """
        Check a strategy can run on this engine, and log what its settings mean.

        A setting that validated and then had no effect would misrepresent the
        run, so such settings are refused.

        Args:
            block: the strategy to run.

        Raises:
            ValueError: If its mem relay applies the ladder without the ladder
                policy, or it votes (quorum or consensus > 1) without `L`.

        """
        # duck-typed: only a P2QuorumRelay has a `mem`
        mem: MemRelay | None = getattr(block, "mem", None)
        if mem is not None and mem.ladder:
            if self.policy.loss_mode != "ladder":
                raise ValueError(
                    "MemRelay.ladder applies the ladder to the mem relay: it "
                    "needs the ladder policy (a decoder blend_alpha > 0)"
                )
            logger.info(
                "[cpu] mem relay with ladder: the mem relay legs run the "
                "combined mem+ladder kernel (gamma re-blend on the Pauli block, "
                "live loss inference on the loss block)."
            )
        elif mem is not None and self.policy.loss_mode == "ladder":
            # not an error: the plain mem relay has no ladder, so it decodes
            # mask-style under either policy
            logger.warning(
                "[cpu] the ladder with the mem relay: the mem relay decodes "
                "MASK-STYLE (static loss priors on the shot's trimmed graph; no "
                "ladder sweep in its C kernel); all other stages infer loss "
                "live. MemRelay.ladder enables the combined kernel."
            )
        votes = getattr(block, "quorum", 1) > 1 or getattr(block, "consensus", 1) > 1
        if self._L is None and votes:
            raise ValueError(
                "a block with quorum or consensus > 1 needs the logical "
                "matrix L to compute coset keys, but L=None was passed. Either "
                "pass L or keep both 1 for first-converged-leg-wins."
            )

    def run_block(
        self,
        block: Strategy,
        det_values: npt.NDArray[np.uint8],
        channel_llr: npt.NDArray[np.float32],
        carry: ShotCarry,
    ) -> npt.NDArray[np.uint8] | None:
        """
        Run one strategy on one shot.

        The shot's leg context (scratch buffers and graph view, by the loss
        mode) is built per call rather than carried between stages, which
        would hold one per pending shot. The budget is checked after the
        strategy, so the first always runs in full.

        Args:
            block: the strategy to run.
            det_values: uint8 `[n_det]` the shot's detector values.
            channel_llr: float32 `[n_mech]` the shot's channel LLRs.
            carry: the shot's state across stages, updated in place.

        Returns:
            uint8 `[n_mech]` the accepted correction, or None.

        """
        legs = self._new_buffers()
        legs.cost, legs.rungs = carry.cost, carry.rungs
        legs.view = (
            self.ladder_view(channel_llr)
            if self.policy.loss_mode == "ladder"
            else self.trim_view(channel_llr)
        )
        shot = ShotState(
            det_values=det_values,
            channel_llr=channel_llr,
            key=carry.key,
            buffers=legs,
            num_mech=self.num_mech,
            budget=self.bp_wall_budget_s,
            # the clock resumes where the shot's previous CPU stage left it
            t_start=time.time() - carry.elapsed,
            best_res=carry.best_res,
            best_llr=carry.best_llr,
        )
        hit = block.run(self, shot)
        carry.best_res, carry.best_llr, carry.rungs = (
            shot.best_res,
            shot.best_llr,
            legs.rungs,
        )
        carry.elapsed = time.time() - cast(float, shot.t_start)
        carry.over = hit is None and shot.bp_over()
        return hit
