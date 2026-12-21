"""
The `gpu_relay_agree` stage kind: a `gpu_relay`'s knobs plus `agree`; a shot is
accepted once any `agree` of its passes agree on its observables. Covers the
kind in a config, the passes a real stage builds, and the latency model.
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


def test_its_knobs_are_a_relay_s_and_agree() -> None:
    from alg_decoder.stages.gpu import RelayAgreeKnobs, RelayKnobs

    cfg = _config("gpu_relay_agree", consensus=9, agree=2, **DRAWS)
    knobs = cfg.decoder.stages[0].knobs
    assert isinstance(knobs, RelayAgreeKnobs) and knobs.agree == 2
    assert {f for f in asdict(knobs)} == {*RelayKnobs.__dataclass_fields__, "agree"}
    # a config states every knob: the kind has no default for its own
    with pytest.raises(ValueError, match="agree"):
        _config("gpu_relay_agree", consensus=9)
    # and a relay has no such knob
    with pytest.raises(ValueError, match="agree"):
        _config("gpu_relay", consensus=2, agree=2)


@pytest.mark.parametrize(
    ("knobs", "match"),
    [
        ({"consensus": 1, "agree": 1}, "two or more passes"),
        ({"consensus": 3, "agree": 0}, "not between 1 and"),
        ({"consensus": 3, "agree": 4}, "not between 1 and"),
        # all of the passes agreeing is a gpu_relay's consensus
        ({"consensus": 3, "agree": 3, **DRAWS}, "not between 1 and"),
        # passes that are not each on a cut and a sequence of their own
        ({"consensus": 3, "agree": 2}, "differ in their draws"),
        ({"consensus": 3, "agree": 2, "pass_check_perm": True}, "differ in their"),
        ({"consensus": 3, "agree": 2, "pass_gamma_center": 0.4}, "alike"),
        # a relay's own refusals hold
        ({"consensus": 3, "agree": 2, "reshuffle": 5, "pass_check_perm": True}, "drop"),
    ],
)
def test_knobs_no_group_of_passes_could_meet_are_refused(
    knobs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _config("gpu_relay_agree", **knobs)


def _syndromes(ctx: FactorGraph, n: int) -> npt.NDArray[np.uint8]:
    rng = np.random.default_rng(20261121)
    p = np.clip(2.0 / (1.0 + np.exp(ctx.channel_llr_base.astype(np.float64))), 0, 0.5)
    err = (rng.random((n, p.size)) < p).astype(np.uint8)
    det: npt.NDArray[np.uint8] = ((ctx.H_csr @ err.T).T % 2).astype(np.uint8)
    return det


def _tier(ctx: FactorGraph, cfg: config.Config) -> Any:
    from alg_decoder.stages.gpu import build_consensus

    stage = cfg.decoder.stages[0]
    return build_consensus(
        ctx, stage.knobs, cfg.execution.stages[stage.name], blend_alpha=0.0
    )


@pytest.mark.gpu
def test_a_stage_accepts_where_that_many_of_its_own_passes_agree(
    dem_graph: FactorGraph,
) -> None:
    m = int(dem_graph.H_csr.shape[0])
    layers = next(k for k in (24, 16, 12, 8, 6, 4, 3) if m % k == 0)
    cfg = _config("gpu_relay_agree", consensus=4, agree=2, k=layers, **SMALL, **DRAWS)
    tier = _tier(dem_graph, cfg)
    assert tier.agree == 2 and len(tier.passes) == 4
    det = _syndromes(dem_graph, 192)

    out = tier.run(det)

    # each pass alone, as the stage built it: its own seed, cut and sequence
    alone = [p.run(det) for p in tier.passes]
    conv = np.stack([np.asarray(r["converged"], dtype=bool) for r in alone])
    obs = [tier._obs(r["correction"]) for r in alone]
    accepted = np.asarray(out["converged"], dtype=bool)
    assert 0 < accepted.sum() < len(det), "the stage accepted all or none"
    assert len({o.tobytes() for o in obs}) > 1 or conv.all(axis=0).sum() < len(det)
    for s in range(len(det)):
        lead = -1
        for p in range(4):
            group = [
                q
                for q in range(p + 1)
                if conv[q, s] and conv[p, s] and (obs[q][s] == obs[p][s]).all()
            ]
            if len(group) >= 2:
                lead = group[0]
                break
        assert accepted[s] == (lead >= 0)
        if lead >= 0:
            assert np.array_equal(out["correction"][s], alone[lead]["correction"][s])
    found = np.asarray(out["correction"], dtype=np.uint8)[accepted]
    assert np.array_equal((dem_graph.H_csr @ found.T).T % 2, det[accepted])


@pytest.mark.gpu
def test_a_shot_decodes_alike_whatever_it_is_batched_with(
    dem_graph: FactorGraph,
) -> None:
    # the rule runs each pass on the shots not yet accepted: what a shot gets
    # must not depend on which other shots are in its call
    cfg = _config("gpu_relay_agree", consensus=4, agree=2, **SMALL, **DRAWS)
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


@pytest.mark.gpu
@pytest.mark.parametrize("quorum", [1, 2])
def test_a_pass_read_at_a_longer_cap_keeps_what_it_had_at_a_shorter_one(
    dem_graph: FactorGraph, quorum: int
) -> None:
    # stages that differ in `num_sets` alone share their first iterations, so a
    # device can run a pass once and read it at each cap
    knobs = {**SMALL, **DRAWS, "quorum": quorum}
    det = _syndromes(dem_graph, 192)
    short, long_ = (
        _tier(
            dem_graph,
            _config(
                "gpu_relay_agree", consensus=3, agree=2, **{**knobs, "num_sets": n}
            ),
        )
        for n in (2, 6)
    )
    more = False
    for p_short, p_long in zip(short.passes, long_.passes, strict=True):
        a, b = p_short.run(det), p_long.run(det)
        early = np.asarray(a["converged"], dtype=bool)
        late = np.asarray(b["converged"], dtype=bool)
        assert early.any() and late[early].all()
        more |= bool((late & ~early).any())
        assert np.array_equal(
            np.asarray(b["correction"])[early], np.asarray(a["correction"])[early]
        )
    assert more, "no pass accepted a shot past the shorter cap"
    # so the stage at the longer cap accepts every shot the shorter one did
    # (the group that accepts it may be led by another pass)
    s_acc = np.asarray(short.run(det)["converged"], dtype=bool)
    l_acc = np.asarray(long_.run(det)["converged"], dtype=bool)
    assert s_acc.any() and l_acc[s_acc].all()


def test_the_latency_model_reads_it_as_the_relay_of_its_passes() -> None:
    import scipy.sparse as sp

    from alg_decoder import schedule_cost as SC
    from alg_decoder.stages.gpu import RelayAgreeKnobs

    rng = np.random.default_rng(3)
    H = sp.csr_matrix((rng.random((48, 120)) < 0.08).astype(np.uint8))
    relay = next(
        s
        for s in config.named("loss_budget_stack_24_layers_2026_11").decoder.stages
        if s.kind == "gpu_relay" and s.knobs.consensus > 1
    )
    knobs = RelayAgreeKnobs(**asdict(relay.knobs), agree=1)
    agree = replace(relay, kind="gpu_relay_agree", knobs=knobs)
    c_relay = SC.stage_cost(H, relay, max_rounds=0)
    c_agree = SC.stage_cost(H, agree, max_rounds=0)
    assert SC.cap_iters(agree) == SC.cap_iters(relay)
    assert replace(c_agree, kind=c_relay.kind) == c_relay
    assert c_agree.engines == relay.knobs.consensus
