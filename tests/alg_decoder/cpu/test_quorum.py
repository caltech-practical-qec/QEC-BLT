"""
Tier-2 and tier-4 coset-quorum acceptance.

The vote pools across variants: legs within one variant are seeded from each
other's posteriors, so only a tally shared across variants approximates
independent votes. BP is scripted, so the vote arithmetic is exact.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

from alg_decoder.cpu.relay import CosetTally
from alg_decoder.cpu.strategies import P2QuorumRelay, P4RelayTable, ShotState

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine

H = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8))
L = sp.csr_matrix(np.array([[1, 0, 0, 1]], dtype=np.uint8))
PRIORS = np.full(4, 1e-3)
#: a block class of the CPU stack (`_block`)
_B = TypeVar("_B")

#: the P4RelayTable class defaults of `legacy_specs.FLAT_DEFAULTS`
P4_DEFAULTS: dict[str, Any] = {
    "tau": 5.0,
    "quorum": 1,
    "quorum_distinct": False,
    "stop_nconv": 5,
}


def _p4(**kw: Any) -> P4RelayTable:
    return P4RelayTable(**{**P4_DEFAULTS, **kw})


# `L @ e % 2`: E1/E4 are one coset, E2/E3 the other.
E1 = [1, 0, 0, 0]
E2 = [0, 1, 0, 0]
E3 = [0, 0, 1, 0]
E4 = [0, 0, 0, 1]


def _script(dec: CpuEngine, corrections: Iterable[Sequence[int] | None]) -> None:
    """Force BP to converge on `corrections` in order; None = no convergence."""
    seq = list(corrections)

    def call(
        det_values: npt.NDArray[np.uint8],
        prior: npt.NDArray[np.float32],
        iter_count: int,
        alpha: npt.NDArray[np.float32],
        seed: int,
        buffers: object,
    ) -> tuple[bool, int, npt.NDArray[np.float32]]:
        corr = seq.pop(0) if seq else None
        if corr is None:
            return False, 3, np.zeros(4, dtype=np.float32)
        llr = np.where(np.asarray(corr, bool), -1.0, 1.0).astype(np.float32)
        return True, 0, llr

    dec._call_bp = call  # type: ignore[method-assign]  # a scripted BP leg


def _relay(
    dec: CpuEngine,
    corrections: Iterable[Sequence[int] | None],
    tally: CosetTally | None,
    *,
    n_runs: int = 6,
    stop_nconv: int = 5,
) -> tuple[bool, npt.NDArray[np.uint8] | None, int, npt.NDArray[np.float32] | None]:
    """`tally`: a `CosetTally` shared across calls (variants), or None."""
    _script(dec, corrections)
    return dec._relay_bp(
        np.zeros(3, dtype=np.uint8),
        1.0,
        n_runs,
        10,
        0.9,  # type: ignore[arg-type]  # the scripted legs read no schedule
        7,
        0,
        None,  # type: ignore[arg-type]  # nor buffers
        dec.test_channel_llr.astype(np.float32),
        tally=tally,
        stop_nconv=stop_nconv,
    )


def _block(dec: CpuEngine, cls: type[_B]) -> _B:
    (b,) = [b for b in dec._stack if isinstance(b, cls)]
    return b


def _armed(**tiers: Any) -> CpuEngine:
    dec: CpuEngine = engine(H, PRIORS, tiers, L=L)
    return dec


def test_default_is_first_convergence_wins() -> None:
    """The default quorum is 1, which needs no L."""
    assert _block(engine(H, PRIORS), P2QuorumRelay).quorum == 1


@pytest.mark.parametrize("knob", ["phase2_quorum", "phase4_quorum"])
def test_quorum_without_L_raises_rather_than_degrading(knob: str) -> None:
    """A quorum without L would be recorded in the config but never applied."""
    with pytest.raises(ValueError, match="needs the logical matrix L"):
        engine(H, PRIORS, {knob: 3})


def test_quorum_on_explicit_stack_without_L_raises() -> None:
    """The check inspects the built stack, so an explicit `stack=` is covered."""
    with pytest.raises(ValueError, match="needs the logical matrix L"):
        engine(
            H,
            PRIORS,
            stack=[_p4(variants=[("a", 1.0, 0.0, 3, 10, 0.9)], quorum=2)],
        )


def test_votes_pool_across_variants() -> None:
    """
    Two legs in variant A plus one in variant B reach quorum=3; the same three
    legs split into per-variant tallies do not.
    """
    dec = _armed(phase2_quorum=3)
    shared = CosetTally(3)
    conv_a, _, _, _ = _relay(dec, [E1, E4, None], shared)  # 2 votes, coset 1
    assert not conv_a, "two legs must not satisfy a quorum of three"
    conv_b, corr_b, _, _ = _relay(dec, [E1], shared)  # the third vote
    assert conv_b, "a vote from a second variant must complete the quorum"
    np.testing.assert_array_equal(corr_b, np.array(E1, dtype=np.uint8))

    # same legs, tallies not shared: no acceptance
    dec2 = _armed(phase2_quorum=3)
    assert not _relay(dec2, [E1, E4, None], CosetTally(3))[0]
    assert not _relay(dec2, [E1], CosetTally(3))[0]


def test_disagreeing_legs_escalate_instead_of_guessing() -> None:
    """Legs converging into different cosets leave the shot unconverged."""
    dec = _armed(phase2_quorum=3)
    conv, corr, _, best_llr = _relay(dec, [E1, E2, E3, E4], CosetTally(3))
    assert not conv and corr is None
    assert best_llr is not None, "the IP still needs a posterior hint"


def test_stop_nconv_caps_one_variant_share_of_the_vote() -> None:
    """Without the cap one variant could reach quorum alone on correlated legs."""
    dec = _armed(phase2_quorum=3)
    tally = CosetTally(3)
    conv, _, _, _ = _relay(dec, [E1, E2, E1, E2, E1, E2], tally, n_runs=6, stop_nconv=2)
    assert not conv
    assert sum(tally.votes.values()) == 2, "must stop after stop_nconv converged legs"


def test_quorum_one_and_default_decode_identically() -> None:
    """
    Both knobs at 1 decode bit-identically to no knobs, with real BP on a toy
    code where shots are accepted at both p2 and p4.
    """
    from test_decode_counts import SMALL_TIERS, toy_problem

    gH, gL, priors, det_values = toy_problem()
    a = decode_batch(engine(gH, priors, SMALL_TIERS), det_values, n_threads=2)
    assert {"bp_p2", "bp_p4"} <= set(map(str, a.methods)), set(a.methods)
    knobs = {**SMALL_TIERS, "phase2_quorum": 1, "phase4_quorum": 1}
    b = decode_batch(engine(gH, priors, knobs, L=gL), det_values, n_threads=2)
    np.testing.assert_array_equal(a.preds, b.preds)
    np.testing.assert_array_equal(a.converged, b.converged)
    np.testing.assert_array_equal(a.methods, b.methods)


# Tier 4: the same rule, wired through P4RelayTable.run; the block's own
# `quorum` field is what counts.


def _p4_shot() -> ShotState:
    return ShotState(
        det_values=np.zeros(H.shape[0], dtype=np.uint8),
        channel_llr=np.ones(H.shape[1], dtype=np.float32),
        key=0,
        buffers=None,  # type: ignore[arg-type]  # the scripted legs read none
        num_mech=H.shape[1],
    )


def test_p4_default_stays_first_convergence_wins() -> None:
    dec = engine(H, PRIORS)
    assert _block(dec, P4RelayTable).quorum == 1
    _script(dec, [E1])
    hit = _p4(variants=[("a", 1.0, 0.0, 3, 10, 0.9)]).run(dec, _p4_shot())
    assert hit is not None
    np.testing.assert_array_equal(hit, np.array(E1, dtype=np.uint8))


def test_p4_votes_pool_across_variants() -> None:
    """
    Two agreeing legs in variant A plus one in variant B reach quorum=3;
    the accepted correction is the completing variant's own leg.
    """
    dec = _armed()
    # variant A: 2 votes for coset 1; B: the third
    _script(dec, [E1, E4, None, E1])
    p4 = _p4(
        variants=[("a", 1.0, 0.0, 3, 10, 0.9), ("b", 1.0, 0.0, 1, 10, 0.9)],
        quorum=3,
    )
    hit = p4.run(dec, _p4_shot())
    assert hit is not None, "a vote from a second variant must complete the quorum"
    np.testing.assert_array_equal(hit, np.array(E1, dtype=np.uint8))


def test_p4_disagreeing_legs_escalate_instead_of_guessing() -> None:
    """Converged legs in different cosets never reach quorum."""
    dec = _armed()
    _script(dec, [E1, E2, None])
    p4 = _p4(variants=[("a", 1.0, 0.0, 3, 10, 0.9)], quorum=2)
    assert p4.run(dec, _p4_shot()) is None


# Tier 4, distinct-variant quorum (phase4_quorum_distinct): repeat votes from
# one variant count once, so only agreement across variants accepts.


def test_p4_distinct_blocks_single_variant_self_confirmation() -> None:
    """
    One variant converging into the same coset repeatedly never reaches a
    distinct quorum of 2.
    """
    variants = [("a", 1.0, 0.0, 4, 10, 0.9), ("b", 1.0, 0.0, 1, 10, 0.9)]
    dec = _armed()
    # variant a: 4 votes, all coset 1; variant b never converges
    _script(dec, [E1, E4, E1, E4, None])
    p4 = _p4(variants=variants, quorum=2, quorum_distinct=True)
    assert p4.run(dec, _p4_shot()) is None
    # the same legs under plain vote counting do accept
    dec2 = _armed()
    _script(dec2, [E1, E4, E1, E4, None])
    p4_plain = _p4(variants=variants, quorum=2)
    assert p4_plain.run(dec2, _p4_shot()) is not None


def test_p4_distinct_accepts_cross_variant_agreement() -> None:
    """
    Two variants agreeing on one coset reach distinct-quorum 2; the accepted
    correction is (as with plain quorum) the completing variant's own leg.
    """
    dec = _armed()
    # variant a: coset 1 twice; variant b: coset 1
    _script(dec, [E1, E1, None, E4])
    p4 = _p4(
        variants=[("a", 1.0, 0.0, 3, 10, 0.9), ("b", 1.0, 0.0, 1, 10, 0.9)],
        quorum=2,
        quorum_distinct=True,
    )
    hit = p4.run(dec, _p4_shot())
    assert hit is not None, "a second distinct variant must complete the quorum"
    np.testing.assert_array_equal(hit, np.array(E4, dtype=np.uint8))


def test_p4_distinct_without_quorum_raises() -> None:
    """Distinct with quorum <= 1 would be a no-op, so it is refused."""
    with pytest.raises(ValueError, match="no-op"):
        _p4(variants=[("a", 1.0, 0.0, 3, 10, 0.9)], quorum_distinct=True)
    with pytest.raises(ValueError, match="no-op"):
        engine(H, PRIORS, {"phase4_quorum_distinct": True}, L=L)


def test_p4_distinct_quorum_beyond_variant_count_raises() -> None:
    """
    Each variant gives at most one distinct vote per coset, so a quorum larger
    than the variant table can never accept.
    """
    with pytest.raises(ValueError, match="distinct variants to ever accept"):
        _p4(variants=[("a", 1.0, 0.0, 3, 10, 0.9)], quorum=2, quorum_distinct=True)
    with pytest.raises(ValueError, match="distinct variants to ever accept"):
        # the default relay table has one variant
        engine(
            H,
            PRIORS,
            {"phase4_quorum": 2, "phase4_quorum_distinct": True},
            L=L,
        )
