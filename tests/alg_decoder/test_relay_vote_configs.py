"""
The tuned relay configs `loss_relay_vote_<N>ms_2026_11` (N = 1, 2, 4, 8): one
relay of nine passes, read at a list of read points by the largest group of
agreeing passes (`gpu_relay_largest`), then the first pass with an answer.

They are one decoder stopped at four points: they agree on every read they
share and on the loss model, and each read is the same nine passes stopped
earlier or later.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from alg_decoder import config
from alg_decoder import schedule_cost as SC
from alg_decoder.loss.loss_model import LossModel

STOPS = {1: 480, 2: 960, 4: 1920, 8: 3860}
#: the fields a read may differ in from the late relay's first read of
#: `loss_budget_stack_24_layers_2026_11`, whose nine passes these are
READ_FIELDS = {"gamma0_iters", "leg_max_iter", "num_sets", "quorum", "agree"}
#: a stage note: its budget, and its read time
NOTE = re.compile(r"^(1/\d+|\d+) ms budget: .*\((\d+\.\d+) ms\)$")


def _named(ms: int) -> config.Config:
    return config.named(f"loss_relay_vote_{ms}ms_2026_11")


def _raw(ms: int) -> dict[str, Any]:
    name = f"loss_relay_vote_{ms}ms_2026_11"
    doc: dict[str, Any] = json.loads((config.CONFIG_DIR / f"{name}.json").read_text())
    return doc


@pytest.mark.parametrize("ms", sorted(STOPS))
def test_a_stop_is_the_reads_to_it_then_the_first_pass_with_an_answer(ms: int) -> None:
    cfg, longest = _named(ms), _named(8)
    stages = cfg.decoder.stages
    reads, last = stages[:-1], stages[-1]
    # every stage is the nine-pass relay; a read takes the largest group of
    # two or more, the last stage the first pass with an answer
    assert [s.kind for s in stages] == ["gpu_relay_largest"] * len(reads) + [
        "gpu_relay_agree"
    ]
    assert {s.knobs.consensus for s in stages} == {9}
    assert [s.knobs.agree for s in stages] == [2] * len(reads) + [1]
    # the caps rise from the read at 20 to the stop, and a name states its
    # stage's cap
    caps = [SC.cap_iters(s) for s in stages]
    assert caps == sorted(caps)
    assert caps[0] == 20
    assert caps[-2] == caps[-1] == STOPS[ms]
    assert [s.name for s in reads] == [
        f"L{'P' if s.knobs.num_sets == 0 else 'R'}2of9_c{c}"
        for s, c in zip(reads, caps, strict=False)
    ]
    assert last.name == f"R1of9_c{STOPS[ms]}"
    # the single-pass stage is the last read's relay with one pass taken
    assert asdict(last.knobs) == {**asdict(reads[-1].knobs), "agree": 1}
    # the stops are one decoder: the reads a stop has are the longest one's
    shared = longest.decoder.stages[: len(reads)]
    assert reads == shared
    for s in reads:
        assert cfg.execution.stages[s.name] == longest.execution.stages[s.name]
    # and one model of atom loss: correlated two-atom loss modeled exactly
    assert cfg.decoder.loss_model == longest.decoder.loss_model
    assert cfg.decoder.loss_model == LossModel(correlation_patches=True)
    assert cfg.decoder.blend_alpha == longest.decoder.blend_alpha


def test_the_four_files_differ_in_their_stage_lists_alone() -> None:
    # Arrange: the files as they are on disk, not as `config` reads them
    raw = {ms: _raw(ms) for ms in STOPS}

    def outside_the_stages(doc: dict[str, dict[str, object]]) -> dict[str, object]:
        return {
            section: {k: v for k, v in body.items() if k != "stages"}
            for section, body in doc.items()
        }

    longest = raw[8]
    for ms, doc in raw.items():
        stages = doc["decoder"]["stages"]
        reads, last = stages[:-1], stages[-1]
        # Assert: nothing outside the two stage lists differs from the 8 ms file
        assert outside_the_stages(doc) == outside_the_stages(longest)
        # its reads are the 8 ms file's first reads, entry for entry, with their
        # execution settings
        assert reads == longest["decoder"]["stages"][: len(reads)]
        for stage in reads:
            name = stage["name"]
            assert (
                doc["execution"]["stages"][name]
                == (longest["execution"]["stages"][name])
            )
        # and its last stage is its last read with one pass taken, the first
        # with an answer: the kind, the name, the label, the note and `agree`
        # differ, nothing else
        differs = {k for k in last if last[k] != reads[-1][k]}
        assert differs == {"kind", "name", "label", "note", "knobs"}
        assert (last["kind"], reads[-1]["kind"]) == (
            "gpu_relay_agree",
            "gpu_relay_largest",
        )
        knobs, before = last["knobs"], reads[-1]["knobs"]
        assert {k for k in knobs if knobs[k] != before[k]} == {"agree"}
        cap = STOPS[ms]
        assert (last["name"], last["label"]) == (f"R1of9_c{cap}", f"R1c{cap}")
        assert last["note"].startswith(f"{ms} ms budget: the same relay")
        # every stage has its execution settings and there is no entry more
        assert set(doc["execution"]["stages"]) == {s["name"] for s in stages}
        assert (
            doc["execution"]["stages"][last["name"]]
            == (
                longest["execution"]["stages"][longest["decoder"]["stages"][-1]["name"]]
            )
        )


def test_every_read_is_the_same_nine_passes_stopped_at_its_cap() -> None:
    old = config.named("loss_budget_stack_24_layers_2026_11")
    base = asdict(
        next(s for s in old.decoder.stages if s.name == "A2of9_RL_c440").knobs
    )
    stages = _named(8).decoder.stages
    relay = [s for s in stages if s.knobs.num_sets > 0]
    plain = [s for s in stages if s.knobs.num_sets == 0]
    assert plain and relay and stages == (*plain, *relay)
    for s in stages:
        knobs = asdict(s.knobs)
        # the cut, the seeds and the memory strengths are the shipped late
        # relay's: a pass differs from it in where it stops only
        assert {k for k in knobs if knobs[k] != base[k]} <= READ_FIELDS
    # one plain start and one leg length for every relay read, three legs agree
    assert len({(s.knobs.gamma0_iters, s.knobs.leg_max_iter) for s in relay}) == 1
    assert {s.knobs.quorum for s in relay} == {3}
    start = relay[0].knobs.gamma0_iters
    # a plain read is the relay's plain start read early: no legs, a pass
    # answers when it has converged, at or before the relay's first leg
    assert {s.knobs.quorum for s in plain} == {1}
    assert [s.knobs.gamma0_iters for s in plain] == [20, 40, 80]
    assert all(s.knobs.gamma0_iters <= start for s in plain)
    # no relay read before a pass whose first leg has not converged can have
    # three agreeing legs: one whose first leg has converged answered at the
    # last plain read, with the answer its legs can only repeat, so an earlier
    # relay read could accept nothing
    assert SC.cap_iters(plain[-1]) == start
    for s in relay:
        assert SC.cap_iters(s) >= start + s.knobs.quorum * s.knobs.leg_max_iter


@pytest.mark.slow
@pytest.mark.parametrize("ms", sorted(STOPS))
def test_every_read_of_a_vote_config_is_within_its_budget(ms: int) -> None:
    # Arrange: the template windows of gross [[144,12,12]], one-bit
    # teleportation every 4 rounds, 3 + 3 units
    from problems import template_plan, window_context
    from qec_atom.data.window_data import WindowKind

    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.window import ALL_KINDS

    cfg = _named(ms)
    budgets, stated = [], []
    for st in cfg.decoder.stages:
        m = NOTE.match(st.note)
        assert m, st.note
        num, _, den = m.group(1).partition("/")
        budgets.append(int(num) / int(den or 1) * 1e-3)
        stated.append(float(m.group(2)) * 1e-3)
    plan = template_plan(
        window_context("gross_144_12_12", rounds=52), commit_units=3, buffer_units=3
    )

    # Act: every stage's read on each window kind, at the model's default (a
    # relay on a colored cut at 6 clock cycles a layer)
    costs = [
        SC.graph_costs(factor_graph(c, cfg.decoder.loss_model), cfg)
        for c in plan.kind_ctxs
    ]
    reads = np.array([SC.read_seconds(c) for c in costs])

    # Assert: no read is past its budget on any window kind, the notes state
    # the BODY window's reads, the budgets never fall and end at the stop's
    assert all(c.colored for c in costs[0])
    assert (reads <= np.array(budgets)[None, :]).all()
    body = reads[ALL_KINDS.index(WindowKind.BODY)]
    np.testing.assert_allclose(body, stated, atol=6e-7)
    assert (np.diff(budgets) >= 0).all()
    assert budgets[-1] == ms * 1e-3
    # an iteration is a loss sweep of 28 clock cycles (the longest loss line has
    # 27 positions with the correlated pairs on it) and 24 layers of 6
    assert SC.usable_from(body)[-1] == pytest.approx(STOPS[ms] * 2064e-9, abs=1e-6)
