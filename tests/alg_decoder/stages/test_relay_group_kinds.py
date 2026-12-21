"""
The stage kind `gpu_relay_largest`: a `gpu_relay_agree`'s knobs, accepting by
the largest group of passes with equal observables. Also, for every relay read:
asked for observables (`project_obs`) a stage accepts the same shots with its
corrections' observables and downloads neither correction nor posterior.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from legacy_specs import stage_json

from alg_decoder import config

if TYPE_CHECKING:
    from alg_decoder.loss.graph import FactorGraph

#: A short relay: few legs, so a test builds few check orders.
SMALL = {"gamma0_iters": 6, "leg_max_iter": 4, "num_sets": 2, "quorum": 1}
#: What makes the passes differ: each on a colored cut and a layer sequence
#: of its own. The kind refuses passes without them.
DRAWS = {"check_order": -2, "reshuffle": 5, "pass_check_perm": True}


def _config(kind: str, **knobs: Any) -> config.Config:
    """A one-stage config of `kind`: the `legacy_specs` `gpu_relay`, then `knobs`."""
    st, ex = stage_json({"kind": "gpu_relay", "name": "A", "knobs": {}}, 0.0)
    st["kind"] = kind
    st["knobs"].update(knobs)
    return config.loads(
        json.dumps(
            {
                "decoder": {
                    "stages": [st],
                    "blend_alpha": 0.0,
                    "loss_model": {"correlation_patches": False},
                },
                "execution": {
                    "devices": "all",
                    "resident": "all",
                    "stages": {"A": ex},
                },
            }
        )
    )


GROUP_KINDS = ("gpu_relay_largest",)


@pytest.mark.parametrize("kind", GROUP_KINDS)
def test_its_knobs_are_the_agree_kind_s(kind: str) -> None:
    from alg_decoder.stages.gpu import RelayAgreeKnobs
    from alg_decoder.stages.registry import KINDS

    new, agree = KINDS[kind], KINDS["gpu_relay_agree"]
    assert new.knob_type is agree.knob_type is RelayAgreeKnobs
    assert new.execution_type is agree.execution_type
    assert new.check is agree.check
    cfg = _config(kind, consensus=9, agree=2, **DRAWS)
    assert cfg.decoder.stages[0].knobs.agree == 2
    # a config states every knob
    with pytest.raises(ValueError, match="agree"):
        _config(kind, consensus=9)
    # and what the agree kind refuses, this one refuses
    with pytest.raises(ValueError, match="not between 1 and"):
        _config(kind, consensus=3, agree=3, **DRAWS)
    with pytest.raises(ValueError, match="differ in their draws"):
        _config(kind, consensus=3, agree=2)


def test_the_kind_alone_tells_the_two_decoders_apart() -> None:
    # the two kinds share every knob: a decoder's identity must still differ
    kinds = ("gpu_relay_agree", *GROUP_KINDS)
    cfgs = [_config(k, consensus=9, agree=2, **DRAWS) for k in kinds]
    assert len({c.decoder.stages[0].knobs for c in cfgs}) == 1
    assert len({config.digest(c.decoder) for c in cfgs}) == 2


def _syndromes(ctx: FactorGraph, n: int) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(20261121)
    p = np.clip(2.0 / (1.0 + np.exp(ctx.channel_llr_base.astype(np.float64))), 0, 0.5)
    err = (rng.random((n, p.size)) < p).astype(np.uint8)
    det: npt.NDArray[np.uint8] = ((ctx.H_csr @ err.T).T % 2).astype(np.uint8)
    return det


def _stage(ctx: FactorGraph, cfg: config.Config) -> Any:
    """The stage as the cascade builds it (`stages.build`), on a graph."""
    from alg_decoder.stages.kind import Place
    from alg_decoder.stages.registry import KINDS

    stage = cfg.decoder.stages[0]
    return KINDS[stage.kind].build(
        ctx, stage, cfg.execution.stages[stage.name], 0.0, Place()
    )


def _tier(ctx: FactorGraph, cfg: config.Config) -> Any:
    """The stage's passes as one tier (no wrapper: `prior_scale` 1, no merge)."""
    return _stage(ctx, cfg).decoder


@pytest.mark.gpu
def test_each_kind_builds_its_passes_with_its_rule_and_the_agree_kind_with_none(
    dem_graph: FactorGraph,
) -> None:
    knobs = dict(consensus=3, agree=2, **SMALL, **DRAWS)
    for kind, rule in (("gpu_relay_largest", "largest"), ("gpu_relay_agree", None)):
        tier = _tier(dem_graph, _config(kind, **knobs))
        assert (tier.rule, tier.agree, len(tier.passes)) == (rule, 2, 3)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", GROUP_KINDS)
def test_a_stage_accepts_as_its_own_passes_groups_compare(
    dem_graph: FactorGraph, kind: str
) -> None:
    from collections import Counter

    m = int(dem_graph.H_csr.shape[0])
    layers = next(k for k in (24, 16, 12, 8, 6, 4, 3) if m % k == 0)
    knobs = dict(consensus=4, agree=2, k=layers, **SMALL, **DRAWS)
    tier = _tier(dem_graph, _config(kind, **knobs))
    det = _syndromes(dem_graph, 192)

    out = tier.run(det)

    # each pass alone, as the stage built it: its own seed, cut and sequence
    alone = [p.run(det) for p in tier.passes]
    conv = np.stack([np.asarray(r["converged"], dtype=bool) for r in alone])
    obs = [tier._obs(r["correction"]) for r in alone]
    accepted = np.asarray(out["converged"], dtype=bool)
    assert 0 < accepted.sum() < len(det), "the stage accepted all or none"
    for s in range(len(det)):
        have = [p for p in range(4) if conv[p, s]]
        groups = Counter(obs[p][s].tobytes() for p in have).most_common()
        size = groups[0][1] if groups else 0
        others = max((k for _, k in groups[1:]), default=0)
        assert accepted[s] == (size >= 2 and size > others)
        if accepted[s]:
            lead = next(p for p in have if obs[p][s].tobytes() == groups[0][0])
            assert np.array_equal(out["correction"][s], alone[lead]["correction"][s])
    found = np.asarray(out["correction"], dtype=np.uint8)[accepted]
    assert np.array_equal((dem_graph.H_csr @ found.T).T % 2, det[accepted])


@pytest.mark.gpu
@pytest.mark.parametrize("kind", GROUP_KINDS)
def test_a_shot_decodes_alike_whatever_it_is_batched_with(
    dem_graph: FactorGraph, kind: str
) -> None:
    cfg = _config(kind, consensus=4, agree=2, **SMALL, **DRAWS)
    tier = _tier(dem_graph, cfg)
    det = _syndromes(dem_graph, 96)

    whole = tier.run(det)
    parts = [tier.run(det[a:b]) for a, b in ((0, 7), (7, 40), (40, 96))]

    accepted = np.asarray(whole["converged"], dtype=bool)
    assert 0 < accepted.sum() < len(det), "the stage accepted all or none"
    for key in ("converged", "correction"):
        joined = np.concatenate([np.asarray(p[key]) for p in parts])
        got = np.asarray(whole[key])
        # an unaccepted shot's row is no decode: compare the accepted ones
        rows = slice(None) if key == "converged" else accepted
        assert np.array_equal(got[rows], joined[rows]), key


@pytest.mark.parametrize("kind", GROUP_KINDS)
def test_the_latency_model_reads_it_as_the_agree_kind(kind: str) -> None:
    import scipy.sparse as sp

    from alg_decoder import schedule_cost as SC

    rng = np.random.default_rng(3)
    H = sp.csr_matrix((rng.random((48, 120)) < 0.08).astype(np.uint8))
    reads = [
        s
        for s in config.named("loss_relay_vote_8ms_2026_11").decoder.stages
        if s.kind == kind
    ]
    assert len(reads) == 8  # every read of the tuned relay; its last stage agrees
    for new in reads:
        agree = replace(new, kind="gpu_relay_agree")
        assert asdict(new.knobs) == asdict(agree.knobs)
        c_agree = SC.stage_cost(H, agree, max_rounds=27)
        c_new = SC.stage_cost(H, new, max_rounds=27)
        # the passes run side by side either way: the same time and hardware
        assert SC.cap_iters(new) == SC.cap_iters(agree)
        assert replace(c_new, kind=c_agree.kind) == c_agree
        assert c_new.engines == agree.knobs.consensus == 9


#: every way a relay stage reads its passes: one pass, every pass agreeing,
#: the first group, the largest group
READS: dict[str, tuple[str, dict[str, Any]]] = {
    "one pass": ("gpu_relay", {}),
    "every pass": ("gpu_relay", {"consensus": 2}),
    "first group": ("gpu_relay_agree", {"consensus": 4, "agree": 2, **DRAWS}),
    "largest group": ("gpu_relay_largest", {"consensus": 4, "agree": 2, **DRAWS}),
}


@pytest.mark.gpu
@pytest.mark.parametrize("read", READS)
def test_a_stage_asked_for_observables_answers_as_its_corrections_do(
    dem_graph: FactorGraph, read: str
) -> None:
    from alg_decoder.gpu.stage import _projects

    kind, knobs = READS[read]
    tier = _tier(dem_graph, _config(kind, **SMALL, **knobs))
    det = _syndromes(dem_graph, 192)

    want = tier.run(det)
    got = tier.run(det, project_obs=True)

    assert _projects(tier)
    accepted = np.asarray(want["converged"], dtype=bool)
    assert 0 < accepted.sum() < len(det), "the stage accepted all or none"
    assert np.array_equal(got["converged"], accepted)
    # asked for observables, no correction comes off the card; a stage's relay
    # returns no posterior either way
    assert got["correction"] is None
    for out in (want, got):
        assert out["posterior_llr"].shape == (len(det), 0)
    corr = np.asarray(want["correction"], dtype=np.int64)
    obs = (np.asarray(dem_graph.L_csr @ corr.T) % 2).T != 0
    assert obs[accepted].any(), "no accepted shot flips an observable"
    for out in (want, got):
        assert np.array_equal(np.asarray(out["obs"])[accepted], obs[accepted])
    assert np.array_equal(got["best_weight"][accepted], want["best_weight"][accepted])


@pytest.mark.gpu
def test_a_relay_downloads_its_posterior_only_where_asked(
    dem_graph: FactorGraph,
) -> None:
    from alg_decoder.gpu.relay import GpuRelayBP

    tier = _tier(dem_graph, _config("gpu_relay", **SMALL))
    assert isinstance(tier, GpuRelayBP)
    assert tier.return_posterior is False  # no stage reads it
    det = _syndromes(dem_graph, 96)

    without = tier.run(det)
    tier.return_posterior = True
    with_it = tier.run(det)

    assert without["posterior_llr"].shape == (len(det), 0)
    assert with_it["posterior_llr"].shape == (len(det), tier.n)
    assert 0 < np.asarray(with_it["converged"]).sum() < len(det)
    for key in ("converged", "correction", "obs", "best_residual", "best_weight"):
        assert np.array_equal(without[key], with_it[key]), key
    # the observables are the correction's, on every row
    corr = np.asarray(with_it["correction"], dtype=np.int64)
    obs = (np.asarray(dem_graph.L_csr @ corr.T) % 2).T != 0
    assert np.array_equal(with_it["obs"], obs)
