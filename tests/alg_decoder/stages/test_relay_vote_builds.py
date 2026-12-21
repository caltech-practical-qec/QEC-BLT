"""
What each stage of the relay-vote configs hands the decoders it builds, read on
stubs (no GPU): `build_tier` passes the relay knobs and soft tables to
`GpuRelayBP`; `_tier` passes `agree`, the group rule and the soft tables to the
consensus.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from alg_decoder import config
from alg_decoder.stages import gpu

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph

NAMES = [f"loss_relay_vote_{n}ms_2026_11" for n in (1, 2, 4, 8)]
STAGES = [(name, s.name) for name in NAMES for s in config.named(name).decoder.stages]
#: The relay knobs `build_tier` hands on in its `RelayPhase`.
PHASE_FIELDS = (
    "num_sets",
    "quorum",
    "gamma_center",
    "gamma_width",
    "leg_max_iter",
    "gamma0",
    "gamma0_iters",
    "alpha",
    "alpha_const",
)


@functools.lru_cache(maxsize=1)
def _graph() -> FactorGraph:
    """The r04 DEM's factor graph (read-only: shared by the tests)."""
    from decode_contexts import r04_dem

    from alg_decoder.loss.graph import factor_graph

    return factor_graph(r04_dem())


def _stage(name: str, stage: str) -> tuple[Any, Any, float]:
    """The config `name`'s stage `stage`, its execution and the decoder's blend."""
    cfg = config.named(name)
    (st,) = [s for s in cfg.decoder.stages if s.name == stage]
    return st, cfg.execution.stages[stage], cfg.decoder.blend_alpha


class _Relay:
    """A `GpuRelayBP` that records what it was built with."""

    def __init__(self, H: Any, channel_llr_base: Any, **kw: Any) -> None:
        self.kw = kw
        self.soft: Any = None

    def enable_soft(self, soft: Any) -> None:
        self.soft = soft


class _Pass:
    """A pass `Consensus` holds; never run here."""


def _tables_equal(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize(("name", "stage"), STAGES)
def test_build_tier_hands_the_relay_the_stage_s_knobs(
    monkeypatch: pytest.MonkeyPatch, name: str, stage: str
) -> None:
    from alg_decoder.gpu import relay

    st, execution, blend = _stage(name, stage)
    kn = st.knobs
    g = _graph()
    monkeypatch.setattr(relay, "GpuRelayBP", _Relay)
    soft = {"p1c": np.zeros(0, np.float32)}
    tier: Any = gpu.build_tier(g, kn, execution, blend_alpha=blend, soft=soft)
    assert isinstance(tier, _Relay)
    kw = tier.kw
    phase = kw["phase"]
    assert phase.priors == relay.DEFAULT_PHASE.priors
    got = {f: getattr(phase, f) for f in PHASE_FIELDS}
    assert got == {f: getattr(kn, f) for f in PHASE_FIELDS}
    assert kw["base_seed"] == kn.seed
    assert kw["K"] == min(kn.k, g.H_csr.shape[0])
    assert kw["batch_size"] == execution.batch_size
    assert kw["blend_alpha"] == blend
    for f in ("ladder_every", "latch_every", "remove_frozen", "check_order"):
        assert kw[f] == getattr(kn, f), f
    # beside a check_order, reshuffle reshuffles that cut's layers
    assert kn.check_order
    assert (kw["reshuffle"], kw["layer_shuffle"]) == (0, kn.reshuffle)
    assert kw["ladder_ctx"] is g
    assert tier.soft is soft


@pytest.mark.parametrize(("name", "stage"), STAGES)
def test_a_stage_s_consensus_gets_its_agree_rule_and_soft_tables(
    monkeypatch: pytest.MonkeyPatch, name: str, stage: str
) -> None:
    from alg_decoder.gpu.stage import Consensus, SoftMerge

    st, execution, blend = _stage(name, stage)
    kn = st.knobs
    g = _graph()
    seen: list[Any] = []

    def fake_build_tier(
        ctx: object, knobs: object, ex: object, *, blend_alpha: float, soft: Any
    ) -> _Pass:
        seen.append(soft)
        return _Pass()

    monkeypatch.setattr(gpu, "build_tier", fake_build_tier)
    tier, _ = gpu._tier(g, st, execution, blend)
    # every shipped stage merges in full, at prior scale 1: no ScaledPrior
    assert kn.soft_merge == "full" and kn.prior_scale == 1.0
    assert isinstance(tier, SoftMerge)
    cons = tier.inner
    assert isinstance(cons, Consensus)
    assert len(cons.passes) == len(seen) == kn.consensus
    assert cons.agree == kn.agree
    assert cons.rule == gpu.GROUP_KINDS.get(st.kind)
    merge = SoftMerge.merge_of(g, "full", blend)
    assert merge is not None
    want = merge.tables(g, prior_scale=kn.prior_scale)
    assert all(_tables_equal(soft, want) for soft in seen)


def test_the_configs_read_both_agree_values_and_both_rules() -> None:
    """The stages above cover agree 1 and 2, largest group and plain agree."""
    pairs = {
        (s.kind, s.knobs.agree)
        for name in NAMES
        for s in config.named(name).decoder.stages
    }
    assert pairs == {("gpu_relay_largest", 2), ("gpu_relay_agree", 1)}
