"""
A CPU stage's knobs must cover its strategy's fields, no more and no fewer.

`stages.cpu.strategy` builds the runner (`cpu.strategies`) from the knobs; a
field without a knob cannot be tuned, and a knob the runner never reads is
recorded but not decoded.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from legacy_specs import config_of, stage_json

from alg_decoder import config
from alg_decoder.cpu.strategies import P2QuorumRelay, P4RelayTable
from alg_decoder.stages.cpu import (
    CPU_KINDS,
    KNOB_TYPES,
    LADDER_KNOBS,
    MEM_KNOBS,
    strategy,
)

if TYPE_CHECKING:
    from alg_decoder.config import StageConfig

#: runner fields that are the strategy's own constants, not knobs
_FIXED = {"seed_block", "method"}


def _stage(kind: str, blend: float = 0.0, **knobs: Any) -> StageConfig:
    policy = {"loss_mode": "ladder", "blend_alpha": blend} if blend else {}
    cfg = config_of(
        [{"kind": kind, "name": "S", "knobs": {**policy, **knobs}}], blend_alpha=blend
    )
    stage: StageConfig = cfg.decoder.stages[0]
    return stage


@pytest.mark.parametrize("cls", list(CPU_KINDS))
def test_every_strategy_field_is_a_knob_and_every_knob_is_read(cls: type) -> None:
    """
    The knobs are the runner's fields, its mem relay's settings, and the
    engine's ladder settings (`cpu.engine.LossPolicy`).
    """
    runner = {f.name for f in fields(cls)} - _FIXED
    if cls is P2QuorumRelay:
        runner = (runner - {"mem"}) | set(MEM_KNOBS) | {"mem_ladder"}
    knobs = {f.name for f in fields(KNOB_TYPES[cls])}
    assert knobs == runner | set(LADDER_KNOBS)


@pytest.mark.parametrize("kind", list(CPU_KINDS.values()))
def test_a_stage_builds_its_strategy_with_every_value(kind: str) -> None:
    """
    Each runner field equals the stage's knob of that name; a strategy that
    ignored a knob would still build, so every field is compared.
    """
    st = _stage(kind, blend=1.0)
    runner = strategy(st.knobs)
    assert type(runner) is next(c for c, k in CPU_KINDS.items() if k == kind)
    for f in fields(runner):
        if f.name in _FIXED:
            continue
        if f.name == "mem":
            if cast("P2QuorumRelay", runner).mem is None:
                assert st.knobs.relay_kind == "remix"
                continue
            for m in (*MEM_KNOBS, "mem_ladder"):
                assert getattr(
                    cast("P2QuorumRelay", runner).mem, m.removeprefix("mem_")
                ) == getattr(st.knobs, m)
            continue
        got = getattr(runner, f.name)
        assert (
            list(got) == list(getattr(st.knobs, f.name))
            if isinstance(got, (list, tuple))
            else got == getattr(st.knobs, f.name)
        ), f.name


def test_a_non_default_p4_distinct_reaches_the_runner() -> None:
    """
    A non-default value pins the wiring; the table needs at least `quorum`
    variants for the distinct rule.
    """
    st = _stage(
        "cpu_relay_table",
        quorum=2,
        quorum_distinct=True,
        variants=[("a", 1.0, 0.2, 4, 10, 0.9), ("b", 1.2, 0.2, 4, 10, 0.9)],
    )
    p4 = strategy(st.knobs)
    assert isinstance(p4, P4RelayTable)
    assert (p4.quorum, p4.quorum_distinct, len(p4.variants)) == (2, True, 2)


def test_an_edit_lands_on_the_right_field() -> None:
    """Editing the quorum relay's knobs moves only the matching runner fields."""
    st = _stage("cpu_quorum_relay")
    base = cast("P2QuorumRelay", strategy(st.knobs))
    moved = cast(
        "P2QuorumRelay",
        strategy(replace(st.knobs, quorum=base.quorum + 2, stop_nconv=7)),
    )
    assert (moved.quorum, moved.stop_nconv) == (base.quorum + 2, 7)
    assert replace(moved, quorum=base.quorum, stop_nconv=base.stop_nconv) == base


def test_the_loss_policy_is_the_engines_not_a_runners() -> None:
    """The whole stack has one kernel loss policy, fixed by the decoder's blend."""
    from alg_decoder.stages.cpu import loss_policy

    for kind in CPU_KINDS.values():
        st = _stage(kind, blend=1.0)
        assert not any(hasattr(strategy(st.knobs), k) for k in ("loss_mode",))
        assert loss_policy(st.knobs, 1.0).loss_mode == "ladder"


def test_a_bare_relay_tuple_is_refused() -> None:
    """
    A relay table is a list of variants; one bare tuple would read as a
    list of scalars.
    """
    st, ex = stage_json({"kind": "cpu_relay_table", "name": "p4"}, 0.0)
    st["knobs"]["variants"] = ["r", 0.7, 0.3, 1, 2, 0.99]
    data = config.to_json(config_of([{"kind": "cpu_relay_table", "name": "p4"}]))
    data["decoder"]["stages"][0] = st
    with pytest.raises(TypeError, match="variants"):
        config.from_json(data)


def test_an_empty_relay_table_is_refused_not_a_silent_noop_tier() -> None:
    """
    An empty table would run zero relays, indistinguishable from a failed tier.
    """
    with pytest.raises(ValueError, match="empty"):
        _stage("cpu_relay_table", variants=[])


def test_the_relay_kind_is_checked() -> None:
    with pytest.raises(ValueError, match="'remix' or 'mem'"):
        _stage("cpu_quorum_relay", relay_kind="memm")
