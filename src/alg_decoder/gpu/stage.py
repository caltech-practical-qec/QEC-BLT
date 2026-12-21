"""
The GPU stage runtime: the batch stage over a CUDA decoder (BP or relay BP;
`GpuStage`) and the wrappers a stage's knobs put around its decoder.

Each wrapper is a decoder itself (`run(det_values, channel_llr, **kw)`, the
inner decoder's counters and sizes through `__getattr__`), so they compose:
`ScaledPrior` (knob `prior_scale`), `CostVeto` (`cost_veto`), `PauliJitter`
(`pauli_jitter`), `SoftMerge` (`soft_merge`), `Consensus` (`consensus`) and
`LatchStops` (`stops`). `stages.gpu` holds the knobs and the build that
composes these; it imports this module, never the reverse.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import scipy.sparse as sp

    from alg_decoder.loss.graph import FactorGraph
    from alg_decoder.loss.soft_merge import FullMerge, PriorXorMerge
    from alg_decoder.protocol import ShotBatch, StageOut


class Tier(Protocol):
    """
    What a stage decodes with: `GpuBP`, `GpuRelayBP`, or a wrapper here.

    `run` takes `(det_values, channel_llr)` and decoder-specific keywords and
    returns a dict holding at least "converged" and "correction" (None when
    projecting). `GpuStage.run` reads the counters (`cost_lane_iters`,
    `cost_real_lane_iters`, `cost_shots`) and the edge count `E` by name.
    """

    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """
        Decode a batch; see `GpuBP.run` and `GpuRelayBP.run`.
        """
        ...


class LatchedTier(Tier, Protocol):
    """
    A decoder whose iteration count `LatchStops` reads: a latched `GpuBP`.

    Attributes:
        n_iters: BP iterations per run.

    """

    n_iters: int


class ScaledPrior:
    """
    A GPU decoder that decodes with its non-frozen LLRs scaled by `scale`.

    A scaled live LLR is clamped to +-LADDER_MAX_OUT, below FROZEN_THR, so a
    scaled-up active mechanism never reads as frozen. The shots this stage
    rejects go on with their original priors.

    Args:
        inner: the decoder run on the scaled priors.
        scale: the factor on every live LLR.

    """

    def __init__(self, inner: Tier, scale: float) -> None:
        self.inner, self.scale = inner, float(scale)

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the live LLRs scaled.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: passed to the inner decoder (the wire activity).

        Returns:
            The inner decoder's result.

        Raises:
            ValueError: If `channel_llr` is None.

        """
        from alg_decoder.contract import LADDER_MAX_OUT
        from alg_decoder.loss.masking import FROZEN_THR

        if channel_llr is None:
            raise ValueError("a prior-scaled stage needs per-shot channel_llr")
        llr = np.asarray(channel_llr, dtype=np.float32)
        live = np.abs(llr) < FROZEN_THR
        scaled = np.clip(llr * self.scale, -LADDER_MAX_OUT, LADDER_MAX_OUT)
        return self.inner.run(det_values, np.where(live, scaled, llr), **kwargs)

    def __getattr__(self, name: str) -> Any:  # cost counters, E, ... of the inner one
        return getattr(self.inner, name)


class CostVeto:
    """
    A GPU decoder whose converged shots are rejected when their correction costs
    more than `cost_max`: cost = sum of |channel LLR| over the corrected
    mechanisms. The vetoed shots go on to the next stage.

    Args:
        inner: the decoder whose accepts are vetoed.
        cost_max: the highest cost an accepted correction may have.

    """

    def __init__(self, inner: Tier, cost_max: float) -> None:
        self.inner, self.cost_max = inner, float(cost_max)

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode, then reject the converged shots whose correction costs more
        than `cost_max`.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: passed to the inner decoder (the wire activity).

        Returns:
            The inner decoder's result, "converged" False where vetoed.

        Raises:
            ValueError: If `channel_llr` is None.

        """
        if channel_llr is None:
            raise ValueError("a cost veto needs the per-shot channel_llr")
        out = self.inner.run(det_values, channel_llr, **kwargs)
        corr = np.asarray(out["correction"], dtype=bool)
        llr = np.abs(np.asarray(channel_llr, dtype=np.float64))
        cost = np.where(corr, llr, 0.0).sum(axis=1)
        out["converged"] = np.asarray(out["converged"], dtype=bool) & (
            cost <= self.cost_max
        )
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class PauliJitter:
    """
    A GPU decoder that decodes with every live Pauli LLR (mechanism index < n_P,
    |llr| < FROZEN_THR) scaled by a FIXED per-mechanism factor
    max(1 + std z, 0.05), z ~ N(0, 1) from `seed` (one vector for every shot,
    so a shot's result does not depend on its batch), and clipped to
    +-LADDER_MAX_OUT. Loss and frozen mechanisms are untouched.

    Args:
        inner: the decoder run on the jittered priors.
        n_P: number of Pauli mechanisms.
        std: the factor's spread.
        seed: seed of the factor's draw.

    """

    def __init__(self, inner: Tier, n_P: int, std: float, seed: int) -> None:
        from alg_decoder.contract import LADDER_MAX_OUT
        from alg_decoder.loss.masking import FROZEN_THR

        z = np.random.default_rng(seed).standard_normal(n_P).astype(np.float32)
        self.factor = np.maximum(1.0 + np.float32(std) * z, np.float32(0.05))
        self.inner, self.n_P = inner, int(n_P)
        self._thr, self._cap = FROZEN_THR, LADDER_MAX_OUT

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the live Pauli LLRs jittered.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: passed to the inner decoder (the wire activity).

        Returns:
            The inner decoder's result.

        Raises:
            ValueError: If `channel_llr` is None.

        """
        if channel_llr is None:
            raise ValueError("a Pauli jitter needs the per-shot channel_llr")
        llr = np.array(channel_llr, dtype=np.float32, copy=True)
        pauli = llr[:, : self.n_P]
        live = np.abs(pauli) < self._thr
        jittered = np.clip(pauli * self.factor, -self._cap, self._cap)
        llr[:, : self.n_P] = np.where(live, jittered, pauli)
        return self.inner.run(det_values, llr, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass(frozen=True)
class _DevicePlan:
    """
    A full merge's `SoftPlan` as card tables (`SoftMerge._apply_on_device`).

    Attributes:
        n_P: number of Pauli mechanisms.
        n_loss: number of loss columns (the priors' width less `n_P`).
        pauli: cupy int64 `[n_c]` the Paulis with a mergeable twin, unique.
        twin: cupy int64 `[n_c, K]` their twins' global columns; -1 pads.
        loss_col: cupy int64 `[n_c, K]` the twins' loss columns, `n_loss`
            (a column never live) for a pad.
        position: cupy int16 `[K]` the preference positions.
        is_plain: cupy bool `[n_c, K]` where the twin is a real plain one.
        has_plain: whether the plan has a plain twin at all.

    """

    n_P: int
    n_loss: int
    pauli: Any
    twin: Any
    loss_col: Any
    position: Any
    is_plain: Any
    has_plain: bool


class SoftMerge:
    """
    A GPU decoder that decodes with the soft-conditional merge: per shot, each
    merged Pauli is frozen at BIG_LLR (`loss.soft_merge.PriorXorMerge` /
    `FullMerge`), and a plain twin (an all-round mechanism, a linear model's
    loss mechanism) takes the XOR of the two priors, which is exact since the
    Pauli and its twin are one mechanism. At "full" the inner decoder's ladder
    softens a common or member edge's factor on the same choice
    (`gpu.kernels.sweep_soft`). The merge depends only on the shot's own LLRs,
    so decoding stays batch-independent. `merges` counts the frozen Paulis over
    the decoder's lifetime.

    Args:
        inner: the decoder run on the merged priors.
        merge: the host side of the merge (`merge_of`).

    """

    def __init__(self, inner: Tier, merge: PriorXorMerge | FullMerge) -> None:
        self.inner, self.merge = inner, merge
        self.merges = 0
        self._tables: _DevicePlan | None = None  # `_device_plan`

    @staticmethod
    def merge_of(
        graph: FactorGraph, level: str | None, blend_alpha: float
    ) -> PriorXorMerge | FullMerge | None:
        """
        Build the host side of merge `level` on a factor graph.

        Args:
            graph: the decoder's factor graph; its `twin_pairs` are merged.
            level: "gauge" (the plain twins, `PriorXorMerge`), "full" (every
                twin, `FullMerge`), or None for off.
            blend_alpha: the stage's blend; the merge needs 1.

        Returns:
            The merge, or None when off.

        Raises:
            ValueError: If `blend_alpha` is not 1.

        """
        from alg_decoder.loss.soft_merge import FullMerge, PriorXorMerge

        if level is None:
            return None
        if float(blend_alpha) != 1.0:
            # a blended all-round mechanism is not the plain variable at
            # all_p the prior XOR merges, and a blended ladder column is not
            # the ladder's own message
            raise ValueError(f"soft_merge needs blend_alpha 1, not {blend_alpha}")
        if level == "gauge":
            return PriorXorMerge.of(graph, graph.twin_pairs)
        return FullMerge.of(graph)

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the merged Paulis frozen, counting them in `merges`.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: passed to the inner decoder (the wire activity).

        Returns:
            The inner decoder's result.

        Raises:
            ValueError: If `channel_llr` is None.

        """
        if channel_llr is None:
            raise ValueError("a soft merge needs the per-shot channel_llr")
        if on_device(channel_llr) and device_priors(self):
            llr, merges = self._apply_on_device(channel_llr)
        else:
            llr, merges = self.merge.apply(channel_llr)
        self.merges += int(merges.sum())
        return self.inner.run(det_values, llr, **kwargs)

    def _apply_on_device(self, channel_llr: Any) -> tuple[Any, npt.NDArray[np.int64]]:
        """
        `FullMerge.apply` on priors that are on the card, by dense operations
        on the plan's tables (`_device_plan`): each Pauli's first live twin is
        the least preference position whose loss column is live. Only the plain
        twins' XOR priors are computed on the host, with `apply`'s own function,
        because numpy's and CUDA's transcendental functions differ.

        Args:
            channel_llr: cupy float32 `[n_shots, n_mech]`.

        Returns:
            `apply`'s `(llr, merges)`: the LLRs a C-contiguous cupy float32
            `[n_shots, n_mech]`, the merge counts int64 `[n_shots]`.

        """
        import cupy as cp

        from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR

        tab = self._device_plan(int(channel_llr.shape[1]))
        llr = cp.array(channel_llr, dtype=cp.float32, order="C", copy=True)
        n_shots, K = int(llr.shape[0]), int(tab.twin.shape[1])
        live = cp.zeros((n_shots, tab.n_loss + 1), dtype=cp.bool_)  # last: a pad
        live[:, : tab.n_loss] = llr[:, tab.n_P :] < FROZEN_THR
        at = cp.where(live[:, tab.loss_col], tab.position, cp.int16(K))
        first = at.min(axis=2)  # [n_shots, n_c], K where no twin is live
        merged = first < K
        if tab.has_plain:
            self._xor_plain(llr, tab, first, merged)
        frozen = cp.where(merged, cp.float32(BIG_LLR), llr[:, tab.pauli])
        llr[:, tab.pauli] = frozen  # `pauli` is unique (`_device_plan`)
        merges = cp.asnumpy(merged.sum(axis=1)).astype(np.int64)
        return llr, merges

    def _device_plan(self, n_mech: int) -> _DevicePlan:
        """
        The full merge's plan as card tables, uploaded on first use.

        Args:
            n_mech: the priors' width.

        Returns:
            The tables.

        """
        import cupy as cp

        from alg_decoder.loss.soft_merge import GAUGE, FullMerge

        assert isinstance(self.merge, FullMerge)  # what `device_priors` admits
        plan = self.merge.plan
        if self._tables is None:
            real = plan.twin >= 0
            # a scatter onto repeated columns is nondeterministic on the card:
            # the freeze writes the Paulis, the XOR the twins
            assert np.unique(plan.pauli).size == plan.pauli.size
            assert np.unique(plan.twin[real]).size == int(real.sum())
            n_loss = n_mech - plan.n_P
            K = int(plan.twin.shape[1])
            self._tables = _DevicePlan(
                n_P=int(plan.n_P),
                n_loss=n_loss,
                pauli=cp.asarray(plan.pauli),
                twin=cp.asarray(plan.twin),
                loss_col=cp.asarray(np.where(real, plan.twin - plan.n_P, n_loss)),
                position=cp.arange(K, dtype=cp.int16),
                is_plain=cp.asarray(real & (plan.kind == GAUGE)),
                has_plain=bool((real & (plan.kind == GAUGE)).any()),
            )
        if self._tables.n_P + self._tables.n_loss != n_mech:
            raise ValueError(
                f"priors over {n_mech} columns; the merge's plan was laid out for "
                f"{self._tables.n_P + self._tables.n_loss}"
            )
        return self._tables

    @staticmethod
    def _xor_plain(llr: Any, tab: _DevicePlan, first: Any, merged: Any) -> None:
        """
        Write each plain first twin's XOR prior into `llr` (a cupy array this
        merge owns), reading both operands before any write, as
        `FullMerge.apply` does.

        Args:
            llr: cupy float32 `[n_shots, n_mech]`, written in place.
            tab: the plan's tables.
            first: cupy int16 `[n_shots, n_c]` each Pauli's first live twin's
                position, K where none.
            merged: cupy bool `[n_shots, n_c]`, `first < K`.

        """
        import cupy as cp

        from alg_decoder.loss.soft_merge import xor_llr

        K = int(tab.twin.shape[1])
        k = cp.minimum(first, K - 1).astype(cp.int64)
        rows = cp.arange(int(tab.twin.shape[0]), dtype=cp.int64)[None, :]
        b, c = cp.nonzero(merged & tab.is_plain[rows, k])
        if not b.size:
            return
        twin = tab.twin[c, k[b, c]]
        mine = cp.asnumpy(llr[b, tab.pauli[c]])
        theirs = cp.asnumpy(llr[b, twin])
        # each twin is one Pauli's: no (shot, twin) pair twice, so the scatter
        # is deterministic
        llr[b, twin] = cp.asarray(xor_llr(mine, theirs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def on_device(array: Any) -> bool:
    """
    Whether `array` is a cupy array (cupy is not imported to ask).

    Args:
        array: any array.

    Returns:
        True for a cupy array.

    """
    return type(array).__module__.split(".")[0] == "cupy"


def device_priors(tier: Tier) -> bool:
    """
    Whether `tier` takes a batch's priors as a cupy array: a BP decoder, bare
    or under the full soft merge, and a split decoder whose two sides do
    (`gpu.split.SplitTypes`).

    Args:
        tier: a GPU decoder.

    Returns:
        True where `tier.run` accepts a cupy `channel_llr`.

    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.split import SplitTypes
    from alg_decoder.loss.soft_merge import FullMerge

    if isinstance(tier, SplitTypes):
        return tier._on_card()
    if isinstance(tier, SoftMerge):
        return isinstance(tier.merge, FullMerge) and isinstance(tier.inner, GpuBP)
    return isinstance(tier, GpuBP)


#: the rules by which a `Consensus` compares every pass's answer (`rule`)
GROUP_RULES = ("largest",)


class Consensus:
    """
    The relay passes of one stage, accepted where they agree on a shot's
    observables.

    Pass p >= 1 draws its own leg gammas (`stages.gpu.build_consensus`). A
    shot's group is the passes that accepted it with equal observables (a
    pass's own "obs", else `L @ correction`); an accepted shot takes the
    result of its group's first pass. The three rules:

    1. `agree` None: every pass accepts with the same observables; pass p runs
       only on the shots every earlier pass accepted.
    2. `agree` k: accepted at the first pass that brings a group to k members;
       each pass runs on the shots not accepted yet.
    3. `agree` k, `rule` "largest": accepted where the largest group, over
       every pass, has at least k passes and more than any other (a tie rejects).

    Args:
        passes: the relay decoders, one per pass, pass 0 first.
        L: observable matrix `[n_obs, n_mech]`.
        agree: None: every pass (rule 1); k: any k of them.
        rule: with `agree`: None for rule 2, "largest" for rule 3.
        stop: rule 3 skips a shot whose largest group no later pass can change;
            results equal those of False.

    """

    def __init__(
        self,
        passes: Iterable[Tier],
        L: sp.csr_matrix,
        agree: int | None = None,
        rule: str | None = None,
        stop: bool = True,
    ) -> None:
        self.passes, self.L = list(passes), L
        self.agree = None if agree is None else int(agree)
        self.rule = rule
        self.stop = bool(stop)
        if self.agree is not None and not 1 <= self.agree <= len(self.passes):
            raise ValueError(
                f"agree {agree} is not between 1 and the {len(self.passes)} passes"
            )
        if rule not in (None, *GROUP_RULES):
            raise ValueError(f"rule {rule!r} is not None or one of {GROUP_RULES}")
        if rule is not None and self.agree is None:
            raise ValueError(
                f"rule {rule!r} reads the passes `agree` counts: set agree"
            )

    def _run_any(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None,
        agree: int,
        project: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the passes in turn, each on the shots no group of `agree`
        passes has accepted yet (the class docstring's second rule).

        Returns:
            Pass 0's result with each accepted shot's rows from the first
            pass of its group, "converged" True where a group reached `agree`.

        """
        det = np.asarray(det_values)
        n = len(det)
        done = np.zeros(n, dtype=bool)
        first = np.full(n, -1, dtype=np.int64)
        has: list[npt.NDArray[np.bool_]] = []
        obs: list[npt.NDArray[np.int64]] = []
        res: list[tuple[npt.NDArray[np.int64], dict[str, Any]]] = []
        for p, tier in enumerate(self.passes):
            idx = np.flatnonzero(~done)
            if p and not idx.size:
                # pass 0 runs on any call, an empty one too: its result is
                # the stage's
                break
            kw = {
                k: (None if v is None else np.asarray(v)[..., idx])
                for k, v in kwargs.items()
            }
            llr = None if channel_llr is None else np.asarray(channel_llr)[idx]
            r = tier.run(det[idx], llr, **kw, **self._asks(project))
            c = np.asarray(r["converged"], dtype=bool)
            h = np.zeros(n, dtype=bool)
            h[idx] = c
            o = np.zeros((n, self.L.shape[0]), dtype=np.int64)
            o[idx[c]] = self._obs_of(r, c)
            # the earlier passes that accepted a shot with this pass's observables
            match = [h & hq & (oq == o).all(axis=1) for hq, oq in zip(has, obs)]
            take = h & (1 + sum(m.astype(np.int64) for m in match) >= agree)
            lead = np.full(n, p, dtype=np.int64)
            for q in range(len(match) - 1, -1, -1):
                lead[match[q]] = q
            first[take] = lead[take]
            done |= take
            has.append(h)
            obs.append(o)
            res.append((idx, r))
        out = dict(res[0][1])
        for key, val in list(out.items()):
            # a per-shot entry: one row a shot in every pass's result (the
            # passes ran on different numbers of shots)
            if not all(
                isinstance(r.get(key), np.ndarray)
                and r[key].ndim
                and len(r[key]) == len(idx)
                for idx, r in res
            ):
                continue
            rows_of = val.copy()
            for q in range(1, len(res)):
                rows = np.flatnonzero(done & (first == q))
                idx, r = res[q]
                if rows.size and key in r:
                    at = np.full(n, -1, dtype=np.int64)
                    at[idx] = np.arange(len(idx))
                    rows_of[rows] = np.asarray(r[key])[at[rows]]
            out[key] = rows_of
        out["converged"] = done
        return out

    def _run_groups(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None,
        agree: int,
        rule: str,
        project: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the passes and compare the groups of passes that accepted
        a shot with equal observables (the class docstring's third rule,
        `rule` "largest").

        Returns:
            Pass 0's result with each accepted shot's rows from the first
            pass of its largest group, "converged" True where the shot is
            accepted.

        """
        det = np.asarray(det_values)
        n = len(det)
        settled = np.zeros(n, dtype=bool)  # no later pass can change it
        has: list[npt.NDArray[np.bool_]] = []
        obs: list[npt.NDArray[np.int64]] = []
        res: list[tuple[npt.NDArray[np.int64], dict[str, Any]]] = []
        for p, tier in enumerate(self.passes):
            # the later passes skip a shot whose largest group they can no
            # longer change
            idx = np.flatnonzero(~settled) if self.stop else np.arange(n)
            if p and not idx.size:
                # pass 0 runs on any call, an empty one too: its result is
                # the stage's
                break
            kw = {
                k: (None if v is None else np.asarray(v)[..., idx])
                for k, v in kwargs.items()
            }
            llr = None if channel_llr is None else np.asarray(channel_llr)[idx]
            r = tier.run(det[idx], llr, **kw, **self._asks(project))
            c = np.asarray(r["converged"], dtype=bool)
            h = np.zeros(n, dtype=bool)
            h[idx] = c
            o = np.zeros((n, self.L.shape[0]), dtype=np.int64)
            o[idx[c]] = self._obs_of(r, c)
            has.append(h)
            obs.append(o)
            res.append((idx, r))
            left = len(self.passes) - len(has)  # the passes not yet run
            if self.stop and left:
                _, top, other = self._groups(has, obs)
                settled |= (top >= agree) & (top - other > left)
        first, top, other = self._groups(has, obs)
        done = (top >= agree) & (top > other)
        out = dict(res[0][1])
        for key, val in list(out.items()):
            # a per-shot entry: one row a shot in every pass's result (the
            # passes ran on different numbers of shots)
            if not all(
                isinstance(r.get(key), np.ndarray)
                and r[key].ndim
                and len(r[key]) == len(idx)
                for idx, r in res
            ):
                continue
            rows_of = val.copy()
            for q in range(1, len(res)):
                take = np.flatnonzero(done & (first == q))
                idx, r = res[q]
                if take.size and key in r:
                    at = np.full(n, -1, dtype=np.int64)
                    at[idx] = np.arange(len(idx))
                    rows_of[take] = np.asarray(r[key])[at[take]]
            out[key] = rows_of
        out["converged"] = done
        return out

    @staticmethod
    def _groups(
        has: list[npt.NDArray[np.bool_]], obs: list[npt.NDArray[np.int64]]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """
        Compare the groups of passes that accepted a shot with equal
        observables, among the passes run so far.

        Args:
            has: per pass, bool `[n_shots]`: the pass accepted the shot.
            obs: per pass, int64 `[n_shots, n_obs]`: its observables there.

        Returns:
            Per shot: the first pass of the largest group (pass 0 where no
            pass accepted it), that group's size, and the size of the largest
            group with other observables (0 where there is none).

        """
        n = len(has[0])
        size = np.zeros((len(has), n), dtype=np.int64)
        for p in range(len(has)):
            for q in range(len(has)):
                size[p] += has[p] & has[q] & (obs[p] == obs[q]).all(axis=1)
        first = size.argmax(axis=0)
        rows = np.arange(n)
        top = size[first, rows]
        lead = np.stack(obs)[first, rows]
        other = np.zeros(n, dtype=np.int64)
        for p in range(len(has)):
            outside = has[p] & (obs[p] != lead).any(axis=1)
            other = np.maximum(other, np.where(outside, size[p], 0))
        return first, top, other

    def _obs(self, corr: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """
        Return the observables `L @ correction` of corrections `[n_shots,
        n_mech]`, int64 `[n_shots, n_obs]`.
        """
        return (np.asarray(self.L @ np.asarray(corr, dtype=np.int64).T) % 2).T

    def _obs_of(self, result: dict[str, Any], rows: Any) -> npt.NDArray[np.int64]:
        """
        Return the observables of a pass's result on its rows `rows` (a bool
        mask or a slice), int64 `[n_rows, n_obs]`: the pass's own "obs" where
        it reports them, else `L @ correction`.
        """
        if result.get("obs") is not None:
            own: npt.NDArray[np.int64] = np.asarray(result["obs"])[rows].astype(
                np.int64
            )
            return own
        return self._obs(np.asarray(result["correction"])[rows])

    @staticmethod
    def _asks(project: bool) -> dict[str, Any]:
        """
        Return the keyword that asks a pass for its observables alone, or
        none: a pass that cannot project is never handed one (`_projects`).
        """
        return {"project_obs": True} if project else {}

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode with the passes in turn. With `agree` None (or all of the
        passes) each runs on the shots every earlier pass accepted; with a
        smaller `agree` each runs on the shots not yet accepted (`_run_any`);
        with a `rule` the groups of every pass are compared (`_run_groups`).

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: `project_obs` (the passes return their observables
                and no correction), and shot-minor arrays passed to every
                pass (the wire activity), cut to its shots.

        Returns:
            Pass 0's result, "converged" True only where every pass accepted
            with the same observables; with `agree`, `_run_any`'s; with a
            `rule`, `_run_groups`'s.

        """
        project = bool(kwargs.pop("project_obs", False))
        if self.rule is not None and self.agree is not None:
            return self._run_groups(
                det_values, channel_llr, self.agree, self.rule, project, **kwargs
            )
        if self.agree is not None and self.agree < len(self.passes):
            return self._run_any(det_values, channel_llr, self.agree, project, **kwargs)
        # every pass must agree (`agree` None, or all of them asked for)
        asks = self._asks(project)
        out = self.passes[0].run(det_values, channel_llr, **kwargs, **asks)
        conv = np.asarray(out["converged"], dtype=bool).copy()
        obs = self._obs_of(out, slice(None))
        for tier in self.passes[1:]:
            idx = np.flatnonzero(conv)
            if not idx.size:
                break
            kw = {
                k: (None if v is None else np.asarray(v)[..., idx])
                for k, v in kwargs.items()
            }
            llr = None if channel_llr is None else np.asarray(channel_llr)[idx]
            r = tier.run(np.asarray(det_values)[idx], llr, **kw, **asks)
            agree = np.asarray(r["converged"], dtype=bool) & (
                self._obs_of(r, slice(None)) == obs[idx]
            ).all(axis=1)
            conv[idx[~agree]] = False
        out["converged"] = conv
        return out

    def __getattr__(self, name: str) -> Any:
        # the work counters are every pass's; any other attribute (E, ...) pass 0's
        if name in ("cost_lane_iters", "cost_real_lane_iters"):
            return sum(int(getattr(t, name, 0)) for t in self.passes)
        return getattr(self.passes[0], name)


class LatchStops:
    """
    A latched BP run in stops (knobs `stops`, `stop_piece`): `tiers[0]`'s
    iteration count on every shot, the next on the shots it left unconverged,
    ..., the full run (`tiers[-1]`) last. A latched BP keeps each lane's first
    iterate that reproduces the detector values and has no cross-shot state,
    so a shorter run converges on a subset of a longer one's lanes with the
    same corrections: the stops decode as the full run, and a lane that
    converges early never pays for the rest.

    Runs are padded to fixed widths with copies of a real lane, dropped: the
    first stop in chunks of `width`, every later stop on all of the call's
    leftovers in pieces of `piece` lanes, so a long BP graph, which caches one
    width, is not re-captured every call. The counters are this proxy's own:
    lanes run (padding included), real lanes.

    Args:
        tiers: the latched BP runs, shortest first, the full run last.
        width: the first stop's chunk, the stage's chunk.
        piece: the later stops' piece.

    """

    def __init__(
        self, tiers: Iterable[LatchedTier], width: int, piece: int = 32
    ) -> None:
        self.tiers, self.width, self.piece = list(tiers), int(width), int(piece)
        self.cost_lane_iters = self.cost_real_lane_iters = self.cost_shots = 0

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode every shot through the stops in turn, each stop on the shots the
        earlier ones left unconverged.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, the per-shot priors.
            **kwargs: shot-minor arrays passed to every run (the wire
                activity), cut to its lanes.

        Returns:
            The full run's result, as `GpuBP.run` returns it.

        """
        det_values = np.asarray(det_values)
        self.cost_shots += len(det_values)
        todo = np.arange(len(det_values))
        out = None
        for i, tier in enumerate(self.tiers):
            width = self.width if i == 0 else self.piece
            parts = [
                self._padded(
                    tier, todo[lo : lo + width], width, det_values, channel_llr, kwargs
                )
                for lo in range(0, todo.size, width)
            ]
            r = {
                k: (
                    np.concatenate([q[k] for q in parts])
                    if isinstance(v, np.ndarray) and v.ndim
                    else v
                )
                for k, v in parts[0].items()
            }
            if "n_iters_used" in r:  # the most any piece of the stop ran
                r["n_iters_used"] = max(q["n_iters_used"] for q in parts)
            if out is None:
                out = r
            else:
                for k in ("converged", "correction", "best_residual"):
                    out[k][todo] = r[k]
                if out["posterior_llr"].shape[1]:
                    out["posterior_llr"][todo] = r["posterior_llr"]
                out["n_iters_used"] = r["n_iters_used"]
            todo = todo[~np.asarray(r["converged"])]
            if not todo.size:
                break
        assert out is not None  # the first stop runs on every shot
        return out

    def _padded(
        self,
        tier: LatchedTier,
        idx: npt.NDArray[np.integer[Any]],
        width: int,
        det_values: npt.NDArray[Any],
        channel_llr: npt.ArrayLike | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Run `tier` on lanes `idx`, padded to `width`; return the real lanes'
        result.
        """
        n = idx.size
        sel = np.concatenate([idx, np.repeat(idx[:1], width - n)])
        kw = {
            k: (np.asarray(v)[..., sel] if v is not None else None)
            for k, v in kwargs.items()
        }
        llr = None if channel_llr is None else np.asarray(channel_llr)[sel]
        r = tier.run(det_values[sel], llr, **kw)
        iters = int(r.get("n_iters_used", tier.n_iters))
        self.cost_lane_iters += width * iters
        self.cost_real_lane_iters += n * iters
        return {
            k: (v[:n] if isinstance(v, np.ndarray) and v.ndim else v)
            for k, v in r.items()
        }

    def __getattr__(self, name: str) -> Any:  # E, n_iters, ... of the full run
        return getattr(self.tiers[-1], name)


@dataclass
class GpuStage:
    """
    One CUDA decoder (BP or relay BP) as a batch stage.

    The decoders count their lane-iterations over their lifetime; the stage
    reports this call's share as its work. An accept carries the weight of the
    accepted correction where the decoder reports one (relay BP).

    Attributes:
        name: the stage's name, the key of its work in a `StageOut`.
        label: the accept label of its shots (its config's `label`).
        decoder: `GpuBP` / `GpuRelayBP`, or a wrapper of one.
        chunk_size: shots per call of the decoder.
        device: "gpu".

    """

    name: str
    label: str
    decoder: Tier  # GpuBP / GpuRelayBP, or a proxy of one
    chunk_size: int
    device = "gpu"

    _COUNTERS = ("cost_lane_iters", "cost_real_lane_iters", "cost_shots")

    @property
    def takes_device_priors(self) -> bool:
        """Whether `run` takes a batch's priors on the card (`device_priors`)."""
        return device_priors(self.decoder)

    def run(self, batch: ShotBatch) -> StageOut:
        """
        Decode `batch` in chunks of `chunk_size` shots.

        Args:
            batch: the shots this stage sees; its priors on the card only
                where `takes_device_priors`, and the rejected shots' stay
                there.

        Returns:
            The accepted shots (their correction, or with `batch.project` and
            a projecting decoder their observables), the rest, and this call's
            work under `{"gpu": {name: ...}}`.

        """
        from alg_decoder.protocol import StageOut

        before = [int(getattr(self.decoder, k, 0)) for k in self._COUNTERS]
        merged = getattr(self.decoder, "merges", None)
        det_values, sids, cllr = batch.det_values, batch.shot_ids, batch.channel_llr
        wa = batch.wire_active
        # observables from a decoder that can project; corrections otherwise
        project = batch.project and _projects(self.decoder)
        acc = []
        for st in range(0, len(sids), self.chunk_size):
            en = min(st + self.chunk_size, len(sids))
            kw: dict[str, Any] = {}
            if wa is not None:
                kw = {"wire_active": wa[:, st:en]}
            if project:
                kw["project_obs"] = True
            out = self.decoder.run(det_values[st:en], cllr[st:en], **kw)
            weights = out.get("best_weight")
            # set entries a decoder names (`SplitTypes`) go on each result as
            # "set", the row's columns and values, sparing later readers a scan
            sets = None if project else _row_sets(out.get("set_entries"), en - st)
            for i in np.nonzero(np.asarray(out["converged"]))[0]:
                r = {
                    "shot_id": int(sids[st + i]),
                    "correction": None if project else out["correction"][i],
                    "accept_tier": self.label,
                    "accept_weight": (
                        float(weights[i]) if weights is not None else float("nan")
                    ),
                }
                if project:
                    r["obs"] = out["obs"][i]
                if sets is not None:
                    lo, hi = sets[0][i], sets[0][i + 1]
                    r["set"] = (sets[1][lo:hi], sets[2][lo:hi])
                acc.append(r)
        after = [int(getattr(self.decoder, k, 0)) for k in self._COUNTERS]
        work = {
            "lane_iters": after[0] - before[0],
            "real_lane_iters": after[1] - before[1],
            "shots": after[2] - before[2],
            "nnz": int(getattr(self.decoder, "E", 0)),
        }
        if merged is not None:  # a soft-merging stage (`SoftMerge`)
            work["merges"] = int(getattr(self.decoder, "merges")) - merged
        return StageOut(acc, batch.without(acc), {"gpu": {self.name: work}})


def _row_sets(
    entries: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike] | None, n_rows: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.uint8]] | None:
    """
    Sort a decoder's set entries by row.

    Args:
        entries: `(rows, columns, values)` of a correction's nonzero entries,
            in any order; None where the decoder names none.
        n_rows: the rows of the correction.

    Returns:
        `(ptr, columns, values)`: row r's entries are `[ptr[r], ptr[r + 1])`,
        its columns ascending; None for None.

    """
    if entries is None:
        return None
    rows = np.asarray(entries[0], dtype=np.int64)
    cols = np.asarray(entries[1], dtype=np.int64)
    order = np.lexsort((cols, rows))
    ptr = np.searchsorted(rows[order], np.arange(n_rows + 1)).astype(np.int64)
    return ptr, cols[order], np.asarray(entries[2], dtype=np.uint8)[order]


def _projects(tier: Tier) -> bool:
    """
    Whether `tier` can decode to observables (`project_obs`): a BP or relay BP
    decoder, bare or under wrappers that change only its inputs, or a
    `Consensus` whose every pass can. A cost veto and the stops need the
    correction.
    """
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.relay import GpuRelayBP

    while isinstance(tier, (ScaledPrior, SoftMerge, PauliJitter)):
        tier = tier.inner
    if isinstance(tier, Consensus):
        return all(_projects(p) for p in tier.passes)
    return isinstance(tier, (GpuBP, GpuRelayBP))


__all__ = [
    "Consensus",
    "CostVeto",
    "GpuStage",
    "LatchStops",
    "LatchedTier",
    "PauliJitter",
    "ScaledPrior",
    "SoftMerge",
    "Tier",
    "device_priors",
    "on_device",
]
