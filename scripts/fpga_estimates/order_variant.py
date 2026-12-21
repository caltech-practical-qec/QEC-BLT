"""
The four decoders the sub-layer order test compares: one pass of the tuned
relay decoder, with its check order changed and nothing else.

The tuned decoder (`CONFIG`) votes over nine passes, and its vote stages
accept no check order but the shipped one (`_check_relay_agree` in
`alg_decoder.stages.gpu`). So an arm is one pass: every stage becomes a
`gpu_relay` stage with the shipped knobs, `ONE_PASS`, and the arm's
`check_order` and `reshuffle` (`ARMS`). Arm A keeps the shipped ones, so it is
pass 0 of the shipped decoder (`build_consensus` builds pass 0 from the stage's
own knobs). The legs and reads stay the shipped ones, so a record names the read that
accepted each shot. The shipped last stage equals the one before it once there
is one pass, and is dropped.

"Each iteration" means each captured iteration: a relay captures one CUDA
graph per iteration of its first leg and one per iteration of a later leg,
which every later leg replays.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

#: The shipped config the arms are made from, by its own name.
CONFIG = "loss_relay_vote_8ms_2026_11"
#: Arm C's permutation: the first seed, not tuned.
FIXED_SEED = 1
#: The knobs every arm sets on every stage beside its check order: one pass.
ONE_PASS: dict[str, Any] = {"consensus": 1, "pass_check_perm": False}
#: The knobs an arm may change, beside `ONE_PASS`.
ORDER_KNOBS = ("check_order", "reshuffle")
#: The reads the claim is scored at: those of the 1/4 ms and 1 ms budgets.
KEY_READS = (80, 480)


@dataclass(frozen=True)
class Arm:
    """
    One check order of the test.

    Attributes:
        letter: the arm's letter, A to D.
        name: its name.
        check_order: the `check_order` of every stage; None: the shipped one.
        reshuffle: the `reshuffle` of every stage; None: the shipped one.
        what: the order, in a few words.

    """

    letter: str
    name: str
    check_order: int | None
    reshuffle: int | None
    what: str

    @property
    def folder(self) -> str:
        """Name the arm's records' directory (`order_shots.record_dir`)."""
        return f"{self.letter}_{self.name}"


ARMS = {
    a.letter: a
    for a in (
        Arm("A", "shipped", None, None, "the colored cut, in a new order each time"),
        Arm("B", "redraw", 0, None, "a new random cut every iteration"),
        Arm("C", "fixed", FIXED_SEED, 0, "one random cut, in one fixed order"),
        Arm("D", "time_slices", 0, 0, "the detector order, one check type a round"),
    )
}
#: The arm every other one is paired with.
REF = "A"


def arm(key: str) -> Arm:
    """
    Find an arm by its letter or its name.

    Raises:
        ValueError: If no arm has that letter or name.

    """
    for a in ARMS.values():
        if key in (a.letter, a.name):
            return a
    names = [f"{a.letter} ({a.name})" for a in ARMS.values()]
    raise ValueError(f"no arm {key!r}: one of {', '.join(names)}")


def reach(knobs: Any) -> int:
    """Give the iterations a relay runs to: its first leg, then its later legs."""
    return int(knobs.gamma0_iters + knobs.num_sets * knobs.leg_max_iter)


def one_pass(knobs: Any, a: Arm) -> Any:
    """
    Give one pass of a relay stage's knobs, in an arm's check order.

    Args:
        knobs: a relay stage's knobs (`RelayKnobs` or a subclass).
        a: the arm.

    Returns:
        The `gpu_relay` stage's `RelayKnobs`: the stage's, less any knob a
        `gpu_relay` has not (`agree`), with `ONE_PASS` and the arm's order.

    """
    from alg_decoder.stages.gpu import RelayKnobs

    kept = {f.name: getattr(knobs, f.name) for f in dataclasses.fields(RelayKnobs)}
    kept.update(ONE_PASS)
    if a.check_order is not None:
        kept["check_order"] = a.check_order
    if a.reshuffle is not None:
        kept["reshuffle"] = a.reshuffle
    return RelayKnobs(**kept)


def cascade(key: str, name: str = CONFIG, relay_batch: int | None = None) -> Any:
    """
    Give an arm's decoder.

    Building the `Config` runs the decoder's own checks of every stage
    (`alg_decoder.config.Config`).

    Args:
        key: the arm's letter or name.
        name: the shipped config's name.
        relay_batch: every stage's relay batch (`RelayExecution.batch_size`,
            execution only); None: the shipped stage's.

    Returns:
        The `alg_decoder.config.Config`.

    Raises:
        ValueError: If a stage of the config is not a relay, or the decoder's
            checks refuse a stage.

    """
    from alg_decoder import config
    from alg_decoder.stages.gpu import RelayKnobs

    a = arm(key)
    cfg = config.named(name)
    stages: list[Any] = []
    executions: dict[str, Any] = {}
    for s in cfg.decoder.stages:
        if not isinstance(s.knobs, RelayKnobs):
            raise ValueError(f"stage {s.name} is a {s.kind}: not a relay")
        knobs = one_pass(s.knobs, a)
        if stages and knobs == stages[-1].knobs:
            continue  # the pass before, to the same read: it accepts nothing more
        n = reach(knobs)
        stage = config.StageConfig(
            kind="gpu_relay",
            name=f"pass_c{n}",
            label=f"c{n}",
            note=f"arm {a.letter} ({a.name}): one pass of {s.name}, to {n}",
            knobs=knobs,
        )
        ex = cfg.execution.stages[s.name]
        if relay_batch is not None:
            ex = dataclasses.replace(ex, batch_size=int(relay_batch))
        stages.append(stage)
        executions[stage.name] = ex
    return config.Config(
        decoder=dataclasses.replace(cfg.decoder, stages=tuple(stages)),
        execution=dataclasses.replace(cfg.execution, stages=executions),
    )


def labels(cfg: Any) -> list[str]:
    """Give the labels a decoder's accepts carry, in read order."""
    return [s.label for s in cfg.decoder.stages]


def reads(cfg: Any) -> list[int]:
    """Give the iterations of a decoder's reads, in order."""
    return [reach(s.knobs) for s in cfg.decoder.stages]


def describe(key: str, cfg: Any) -> dict[str, Any]:
    """Say what an arm decodes with, for a record's meta."""
    a = arm(key)
    first = cfg.decoder.stages[0].knobs
    return {
        "arm": a.letter,
        "arm_name": a.name,
        "check_order": first.check_order,
        "reshuffle": first.reshuffle,
    }
