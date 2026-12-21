"""
The sub-layer order test's decoders (`scripts.fpga_estimates.order_variant`)
and its description of the identity order's sub-layers (`order_slices`), on
the host: the configs are built and checked, nothing is decoded.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder import config
from scripts.fpga_estimates import order_slices, order_variant

SHIPPED = config.named(order_variant.CONFIG)
LETTERS = list(order_variant.ARMS)
READS = [20, 40, 80, 240, 480, 960, 1920, 3860]


@pytest.mark.parametrize("letter", LETTERS)
def test_every_arm_passes_the_decoders_own_checks(letter: str) -> None:
    cfg = order_variant.cascade(letter)  # `config.Config` runs every stage's check
    assert config.loads(config.dumps(cfg)) == cfg  # and its strict JSON reads it back
    assert {s.kind for s in cfg.decoder.stages} == {"gpu_relay"}


@pytest.mark.parametrize("letter", LETTERS)
def test_an_arm_changes_only_the_check_order_and_the_passes(letter: str) -> None:
    """
    Each stage is the shipped stage of the same position, its knobs the same
    but for `agree` (dropped), `consensus` 1, no `pass_check_perm` and the
    arm's two order knobs; the execution and the rest of the decoder are the
    shipped ones.
    """
    cfg = order_variant.cascade(letter)
    shipped = SHIPPED.decoder.stages
    assert len(cfg.decoder.stages) == len(shipped) - 1
    may_change = set(order_variant.ORDER_KNOBS) | set(order_variant.ONE_PASS)
    for s, base in zip(cfg.decoder.stages, shipped, strict=False):
        mine, theirs = dataclasses.asdict(s.knobs), dataclasses.asdict(base.knobs)
        assert set(theirs) - set(mine) == {"agree"}
        assert set(mine) <= set(theirs)
        changed = {k for k in mine if mine[k] != theirs[k]}
        assert changed <= may_change
        assert {k: mine[k] for k in order_variant.ONE_PASS} == order_variant.ONE_PASS
        assert cfg.execution.stages[s.name] == SHIPPED.execution.stages[base.name]
    assert cfg.decoder.blend_alpha == SHIPPED.decoder.blend_alpha
    assert cfg.decoder.loss_model == SHIPPED.decoder.loss_model
    assert (cfg.execution.devices, cfg.execution.resident) == (
        SHIPPED.execution.devices,
        SHIPPED.execution.resident,
    )


def test_the_arms_check_orders() -> None:
    first = SHIPPED.decoder.stages[0].knobs
    expect = {
        "A": (first.check_order, first.reshuffle),  # -2, the shipped seed
        "B": (0, first.reshuffle),
        "C": (order_variant.FIXED_SEED, 0),
        "D": (0, 0),
    }
    assert expect["A"] == (-2, 1000001)
    for letter, (order, reshuffle) in expect.items():
        for s in order_variant.cascade(letter).decoder.stages:
            assert (s.knobs.check_order, s.knobs.reshuffle) == (order, reshuffle)
    digests = {config.digest(order_variant.cascade(x).decoder) for x in LETTERS}
    assert len(digests) == len(LETTERS)


def test_the_dropped_stage_is_the_one_before_it_once_there_is_one_pass() -> None:
    last, before = SHIPPED.decoder.stages[-1], SHIPPED.decoder.stages[-2]
    assert last.kind == "gpu_relay_agree" and last.knobs.agree == 1
    for letter in LETTERS:
        a = order_variant.arm(letter)
        assert order_variant.one_pass(last.knobs, a) == order_variant.one_pass(
            before.knobs, a
        )


@pytest.mark.parametrize("letter", LETTERS)
def test_the_reads_are_the_shipped_ones(letter: str) -> None:
    cfg = order_variant.cascade(letter)
    assert order_variant.reads(cfg) == READS
    assert order_variant.labels(cfg) == [f"c{r}" for r in READS]
    # each shipped stage's name ends in the read it reaches
    for s in SHIPPED.decoder.stages:
        assert s.name.endswith(f"_c{order_variant.reach(s.knobs)}")
    assert set(order_variant.KEY_READS) <= set(READS)


@pytest.mark.parametrize("letter", ["B", "C", "D"])
def test_the_vote_stages_refuse_any_other_order(letter: str) -> None:
    """Why an arm is one pass: the shipped kinds refuse its check order."""
    a = order_variant.arm(letter)
    s = SHIPPED.decoder.stages[0]
    knobs = dataclasses.replace(s.knobs, check_order=a.check_order)
    if a.reshuffle is not None:
        knobs = dataclasses.replace(knobs, reshuffle=a.reshuffle)
    stages = (dataclasses.replace(s, knobs=knobs), *SHIPPED.decoder.stages[1:])
    with pytest.raises(ValueError):
        dataclasses.replace(
            SHIPPED, decoder=dataclasses.replace(SHIPPED.decoder, stages=stages)
        )


def test_the_relay_batch_is_execution_only() -> None:
    small = order_variant.cascade("B", relay_batch=8)
    base = order_variant.cascade("B")
    assert config.digest(small.decoder) == config.digest(base.decoder)
    assert {e.batch_size for e in small.execution.stages.values()} == {8}


def test_an_arm_is_found_by_its_letter_or_its_name() -> None:
    assert order_variant.arm("D") is order_variant.arm("time_slices")
    assert order_variant.arm("A").folder == "A_shipped"
    with pytest.raises(ValueError, match="no arm"):
        order_variant.arm("E")


def _coords(rounds: list[tuple[int, int]]) -> npt.NDArray[np.float64]:
    """Detector coordinates: per round, (detectors of type 0, of type 1)."""
    rows = []
    for t, (n0, n1) in enumerate(rounds, start=1):
        rows += [(i + 0.5, 2.0, t, 0) for i in range(n0)]
        rows += [(i + 0.5, 3.0, t, 1) for i in range(n1)]
    return np.array(rows, dtype=np.float64)


def test_slices_say_the_rounds_and_types_of_each_sub_layer() -> None:
    coords = _coords([(2, 0), (2, 2), (2, 0)])  # 8 detectors
    parts = order_slices.slices(coords, k=4)
    assert [(p["start"], p["stop"]) for p in parts] == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert [(p["rounds"], p["types"]) for p in parts] == [
        ([1], [0]), ([2], [0]), ([2], [1]), ([3], [0]),
    ]  # fmt: skip
    # three sub-layers: the slices straddle rounds and types
    three = order_slices.slices(coords, k=3)
    assert [(p["start"], p["stop"]) for p in three] == [(0, 3), (3, 6), (6, 8)]
    assert three[0]["rounds"] == [1, 2] and three[1]["types"] == [0, 1]
    assert order_slices.round_sizes(coords) == {1: (2, 0), 2: (2, 2), 3: (2, 0)}


def test_coordinates_reads_a_circuits_detectors_in_order() -> None:
    import stim

    circuit = stim.Circuit(
        "M 0 1\nDETECTOR(0.5, 2, 1, 0) rec[-1]\nDETECTOR(1.5, 3, 1, 1) rec[-2]"
    )
    got = order_slices.coordinates(circuit)
    assert got.tolist() == [[0.5, 2, 1, 0], [1.5, 3, 1, 1]]
    with pytest.raises(ValueError, match="four coordinates"):
        order_slices.coordinates(stim.Circuit("M 0\nDETECTOR(0, 1) rec[-1]"))


@pytest.mark.skipif(
    not os.environ.get("FPGA_ORDER_SHOTS"),
    reason="FPGA_ORDER_SHOTS names the prior-mismatch study's run directory",
)
def test_the_stored_slices_are_what_the_circuits_give() -> None:
    shots = Path(os.environ["FPGA_ORDER_SHOTS"])
    text = "\n".join(order_slices.report(shots)) + "\n"
    assert order_slices.OUT.read_text(encoding="utf-8") == text
