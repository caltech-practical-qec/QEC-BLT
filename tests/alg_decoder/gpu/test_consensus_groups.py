"""
`gpu.stage.Consensus` with `agree` and the rule "largest" (a `gpu_relay_largest`
stage).

A shot is accepted where the largest group of passes with equal observables has
at least `agree` passes and more than every other group. A shot leaves once no
pass not yet run could change its largest group (`stop`), with the accepts and
rows of every pass on every shot. Passes that report observables (`project_obs`)
are read as their corrections are.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

from alg_decoder.gpu.stage import GROUP_RULES, Consensus

#: two observables on three mechanisms: a correction's observables are its
#: first two entries
L = sp.csr_matrix(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.uint8))
#: corrections by the answer they give
A, B, C, NONE = (1, 0, 0), (0, 1, 0), (1, 1, 0), None


class _Pass:
    """
    A pass that accepts fixed shots with fixed corrections (the shot id
    rides in detector column 0) and records the shots, priors and wire masks
    it was run with.
    """

    def __init__(self, converged: npt.ArrayLike, correction: npt.ArrayLike) -> None:
        self.converged = np.asarray(converged, dtype=bool)
        self.correction = np.asarray(correction)
        self.seen: list[npt.NDArray[np.int64]] = []
        self.masks: list[npt.NDArray[Any]] = []
        self.priors: list[npt.NDArray[Any]] = []

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kw: Any,
    ) -> dict[str, npt.NDArray[Any]]:
        idx = np.asarray(det_values)[:, 0].astype(np.int64)
        self.seen.append(idx)
        if channel_llr is not None:
            self.priors.append(np.asarray(channel_llr))
        if "wire_active" in kw:
            self.masks.append(np.asarray(kw["wire_active"]))
        corr = self.correction[idx].copy()
        return {
            "converged": self.converged[idx].copy(),
            "correction": corr,
            "best_weight": corr.sum(axis=1).astype(np.float64),
        }


def _ids(n: int) -> npt.NDArray[np.int64]:
    det_values = np.zeros((n, 3), dtype=np.int64)
    det_values[:, 0] = np.arange(n)
    return det_values


def _one_shot(
    answers: list[tuple[int, int, int] | None], agree: int, rule: str
) -> tuple[bool, list[int]]:
    """Whether the one shot is accepted when pass p answers `answers[p]`; its row."""
    passes = [
        _Pass([a is not None], [a if a is not None else (0, 0, 0)]) for a in answers
    ]
    out = Consensus(passes, L, agree, rule=rule).run(_ids(1), np.zeros((1, 3)))
    return bool(out["converged"][0]), out["correction"][0].tolist()


@pytest.mark.parametrize(
    ("answers", "agree", "largest"),
    [
        # two passes agree and no pass disagrees
        ([A, A, NONE], 2, True),
        ([NONE, A, NONE, A], 2, True),
        ([A, A, A], 2, True),
        # two against one, three against one: the largest group is taken
        ([A, A, B], 2, True),
        ([A, B, A, A], 2, True),
        ([B, A, A, A], 3, True),
        # three against two: the largest group; with `agree` 4 it is too small
        ([A, B, A, B, A], 2, True),
        ([A, B, A, B, A], 4, False),
        # two groups of equal size are declined
        ([A, A, B, B], 2, False),
        ([A, B, C], 1, False),
        ([A, B], 1, False),
        # two against two against one
        ([A, A, B, B, C], 2, False),
        # one pass alone: accepted at `agree` 1, not at 2
        ([NONE, A, NONE], 1, True),
        ([NONE, A, NONE], 2, False),
        # one pass against a pair
        ([B, A, A], 1, True),
        ([A, A, B], 1, True),
        # no pass has an answer
        ([NONE, NONE, NONE], 1, False),
        ([NONE, NONE, NONE], 2, False),
    ],
)
def test_the_named_cases(
    answers: list[tuple[int, int, int] | None], agree: int, largest: bool
) -> None:
    assert _one_shot(answers, agree, "largest")[0] is largest


def test_an_accepted_shot_takes_its_largest_group_s_first_pass() -> None:
    # the minority answers first: the row is the majority's first pass's
    accepted, row = _one_shot([B, A, NONE, A, A], 2, "largest")
    assert accepted and row == list(A)
    # two corrections with the same observables: the first pass's is kept
    a1, a2 = (1, 0, 1), (1, 0, 0)
    assert _one_shot([NONE, a1, a2], 2, "largest") == (True, list(a1))


def _by_definition(
    conv: npt.NDArray[np.bool_],
    corr: npt.NDArray[np.uint8],
    obs_of: sp.csr_matrix,
    agree: int,
    rule: str,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """A shot's groups of passes with equal observables, compared by `rule`."""
    n_pass, n = conv.shape
    obs = [np.asarray(obs_of @ corr[p].T % 2).T for p in range(n_pass)]
    accepted, lead = np.zeros(n, dtype=bool), np.full(n, -1, dtype=np.int64)
    for s in range(n):
        groups = Counter(obs[p][s].tobytes() for p in range(n_pass) if conv[p, s])
        if not groups:
            continue
        (top, size), *rest = groups.most_common()
        others = max((k for _, k in rest), default=0)
        ok = size >= agree and size > others
        if ok:
            accepted[s] = True
            lead[s] = next(
                p for p in range(n_pass) if conv[p, s] and obs[p][s].tobytes() == top
            )
    return accepted, lead


def _settled(
    conv: npt.NDArray[np.bool_],
    obs: list[npt.NDArray[np.int64]],
    agree: int,
    n_pass: int,
) -> npt.NDArray[np.bool_]:
    """
    The shots whose largest group, among the first passes `conv` and `obs` hold,
    has `agree` passes and leads every other group by more than the number of
    passes not yet run (checked after each pass, as the stage does).
    """
    n = conv.shape[1]
    out = np.zeros(n, dtype=bool)
    for m in range(1, len(conv) + 1):
        for s in range(n):
            groups = Counter(obs[p][s].tobytes() for p in range(m) if conv[p, s])
            sizes = sorted(groups.values(), reverse=True) + [0, 0]
            out[s] |= sizes[0] >= agree and sizes[0] - sizes[1] > n_pass - m
    return out


@pytest.mark.parametrize(
    ("answers", "agree", "runs"),
    [
        # five of nine agree: no four later passes can overtake them
        ([A] * 9, 2, [1, 1, 1, 1, 1, 0, 0, 0, 0]),
        # two agree, then one disagrees: the shot does not leave early
        ([A, A, B, A, A, A, A, A, A], 2, [1, 1, 1, 1, 1, 1, 0, 0, 0]),
        # four against four with one pass left: it is run, and decides
        ([A, B, A, B, A, B, A, B, A], 2, [1] * 9),
        # a tie at the end is run to the end
        ([A, B, A, B], 2, [1] * 4),
        # `agree` 3 of three passes: every pass is needed
        ([A, A, A], 3, [1, 1, 1]),
        # `agree` 3 of nine: five agreeing passes, as above
        ([A] * 9, 3, [1, 1, 1, 1, 1, 0, 0, 0, 0]),
        # a pass without an answer does not count: six passes for five answers
        ([A, NONE, A, A, A, A, A, A, A], 2, [1, 1, 1, 1, 1, 1, 0, 0, 0]),
        # no pass has an answer: all of them are run
        ([NONE] * 4, 2, [1] * 4),
    ],
)
def test_a_shot_leaves_once_its_largest_group_cannot_be_overtaken(
    answers: list[tuple[int, int, int] | None], agree: int, runs: list[int]
) -> None:
    def build() -> list[_Pass]:
        return [
            _Pass([a is not None], [a if a is not None else (0, 0, 0)]) for a in answers
        ]

    passes, every = build(), build()
    out = Consensus(passes, L, agree, rule="largest").run(_ids(1), np.zeros((1, 3)))
    ref = Consensus(every, L, agree, rule="largest", stop=False).run(
        _ids(1), np.zeros((1, 3))
    )
    # pass 0 runs on any call; a later pass runs only on a shot still open
    assert [sum(len(x) for x in p.seen) for p in passes] == runs
    assert [sum(len(x) for x in p.seen) for p in every] == [1] * len(answers)
    assert bool(out["converged"][0]) is bool(ref["converged"][0])
    assert np.array_equal(out["correction"], ref["correction"])


def test_a_tie_at_the_end_is_declined_with_the_stop_too() -> None:
    assert _one_shot([A, B, A, B], 2, "largest")[0] is False
    assert _one_shot([A, B, A, B, A, B, A, B, NONE], 2, "largest")[0] is False
    assert _one_shot([A, B, A, B, A, B, A, B, A], 2, "largest") == (True, list(A))


@pytest.mark.parametrize(("n_pass", "agree"), [(9, 2), (9, 3), (5, 2), (4, 1)])
def test_the_stop_changes_no_accept_and_no_row(n_pass: int, agree: int) -> None:
    # passes that mostly agree (shots leave early) and passes that mostly
    # differ (shots stay to the end), with every pass on every shot beside
    for share, p_conv in ((0.95, 0.9), (0.6, 0.6), (0.2, 0.4)):
        rng = np.random.default_rng(int(1000 * share) + 10 * n_pass + agree)
        n = 3000
        obs_of = sp.csr_matrix(rng.integers(0, 2, (2, 6), dtype=np.uint8))
        conv = rng.random((n_pass, n)) < p_conv
        base = rng.integers(0, 2, (1, n, 6))
        own = rng.integers(0, 2, (n_pass, n, 6))
        corr = np.where(rng.random((n_pass, n, 1)) < share, base, own).astype(np.uint8)
        passes = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
        every = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
        out = Consensus(passes, obs_of, agree, rule="largest").run(
            _ids(n), np.zeros((n, 6))
        )
        ref = Consensus(every, obs_of, agree, rule="largest", stop=False).run(
            _ids(n), np.zeros((n, 6))
        )
        accepted, lead = _by_definition(conv, corr, obs_of, agree, "largest")
        assert np.array_equal(out["converged"], accepted)
        for key in ("converged", "correction", "best_weight"):
            assert np.array_equal(out[key], ref[key])
        for s in np.flatnonzero(accepted)[:200]:
            assert np.array_equal(out["correction"][s], corr[lead[s], s])


@pytest.mark.parametrize(
    ("rule", "n_pass", "agree"),
    [
        (r, n, k)
        for r, n, k in itertools.product(GROUP_RULES, (2, 3, 5, 9), (1, 2, 3))
        if k < n
    ],
)
def test_a_shot_is_accepted_as_its_groups_compare(
    rule: str, n_pass: int, agree: int
) -> None:
    rng = np.random.default_rng(100 * n_pass + agree)
    n = 400
    obs_of = sp.csr_matrix(rng.integers(0, 2, (2, 6), dtype=np.uint8))
    conv = rng.random((n_pass, n)) < 0.5
    # one correction a shot for most passes, so that passes often all agree
    base = rng.integers(0, 2, (1, n, 6))
    own = rng.integers(0, 2, (n_pass, n, 6))
    corr = np.where(rng.random((n_pass, n, 1)) < 0.85, base, own).astype(np.uint8)
    passes = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
    wire = np.arange(n)[None, :].repeat(2, axis=0)
    llr = np.arange(n * 6, dtype=np.float64).reshape(n, 6)  # one row a shot

    tier = Consensus(passes, obs_of, agree, rule=rule)
    out = tier.run(_ids(n), llr, wire_active=wire)

    accepted, lead = _by_definition(conv, corr, obs_of, agree, rule)
    assert np.array_equal(out["converged"], accepted)
    assert accepted.any() and not accepted.all()
    for s in np.flatnonzero(accepted):
        # every row of an accepted shot is its largest group's first pass's
        assert np.array_equal(out["correction"][s], corr[lead[s], s])
        assert out["best_weight"][s] == corr[lead[s], s].sum()
    # a pair does not stop the later passes: a pass skips only the shots whose
    # largest group the passes not yet run cannot change, with their priors
    # and masks
    obs = [np.asarray(obs_of @ corr[p].T % 2).T for p in range(n_pass)]
    for p in range(n_pass):
        seen = ~_settled(conv[:p], obs[:p], agree, n_pass)
        assert np.array_equal(passes[p].seen[0], np.flatnonzero(seen))
        assert np.array_equal(passes[p].priors[0], llr[seen])
        assert np.array_equal(passes[p].masks[0], wire[:, seen])
    # and with every pass on every shot (`stop` False) the same accepts and rows
    every = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
    ref = Consensus(every, obs_of, agree, rule=rule, stop=False).run(
        _ids(n), np.zeros((n, 6)), wire_active=wire
    )
    assert all(np.array_equal(q.seen[0], np.arange(n)) for q in every)
    for key in ("converged", "correction", "best_weight"):
        assert np.array_equal(out[key], ref[key])
    assert sum(len(q.seen[0]) for q in passes) < n_pass * n or n_pass == 2


class _ObsPass(_Pass):
    """
    A pass that reports its observables as a relay does (`GpuRelayBP.run`):
    "obs" on every call and, asked for them alone (`project_obs`), no
    correction.
    """

    def __init__(
        self, converged: npt.ArrayLike, correction: npt.ArrayLike, obs_of: Any
    ) -> None:
        super().__init__(converged, correction)
        self.obs_of = obs_of
        self.asked: list[bool] = []

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        project = bool(kw.pop("project_obs", False))
        self.asked.append(project)
        out: dict[str, Any] = super().run(det_values, channel_llr, **kw)
        corr = np.asarray(out["correction"], dtype=np.int64)
        out["obs"] = (np.asarray(self.obs_of @ corr.T) % 2).T != 0
        if project:
            out["correction"] = None
        return out


@pytest.mark.parametrize(
    ("n_pass", "agree", "rule"),
    [(9, 2, "largest"), (5, 3, "largest"), (9, 2, None), (4, 1, None), (3, None, None)],
)
def test_passes_asked_for_observables_are_read_as_their_corrections_are(
    n_pass: int, agree: int | None, rule: str | None
) -> None:
    # the three readings (largest group, first group, every pass), each on
    # passes that mostly agree and on passes that mostly differ
    partly = False  # some case accepts a part of its shots, not all of them
    for share, p_conv in ((0.95, 0.9), (0.6, 0.6), (0.2, 0.4)):
        rng = np.random.default_rng(int(1000 * share) + 10 * n_pass + (agree or 0))
        n = 2000
        obs_of = sp.csr_matrix(rng.integers(0, 2, (2, 6), dtype=np.uint8))
        conv = rng.random((n_pass, n)) < p_conv
        base = rng.integers(0, 2, (1, n, 6))
        own = rng.integers(0, 2, (n_pass, n, 6))
        corr = np.where(rng.random((n_pass, n, 1)) < share, base, own).astype(np.uint8)
        wires = rng.integers(0, 2, (3, n), dtype=np.uint8)

        plain = [_Pass(conv[p], corr[p]) for p in range(n_pass)]
        want = Consensus(plain, obs_of, agree, rule=rule).run(
            _ids(n), np.zeros((n, 6)), wire_active=wires
        )
        # the passes' own "obs" are read, beside their corrections ...
        with_obs = [_ObsPass(conv[p], corr[p], obs_of) for p in range(n_pass)]
        kept = Consensus(with_obs, obs_of, agree, rule=rule).run(
            _ids(n), np.zeros((n, 6)), wire_active=wires
        )
        # ... and alone
        asked = [_ObsPass(conv[p], corr[p], obs_of) for p in range(n_pass)]
        got = Consensus(asked, obs_of, agree, rule=rule).run(
            _ids(n), np.zeros((n, 6)), wire_active=wires, project_obs=True
        )

        accepted = np.asarray(want["converged"], dtype=bool)
        assert accepted.any(), "none accepted"
        partly = partly or not accepted.all()
        for key in ("converged", "correction", "best_weight"):
            assert np.array_equal(kept[key], want[key]), key
        assert np.array_equal(got["converged"], accepted)
        for key in ("converged", "best_weight"):
            assert np.array_equal(got[key][accepted], want[key][accepted]), key
        assert got["correction"] is None
        obs = (np.asarray(obs_of @ want["correction"].astype(np.int64).T) % 2).T != 0
        assert np.array_equal(got["obs"][accepted], obs[accepted])
        assert np.array_equal(kept["obs"][accepted], obs[accepted])
        # every pass was asked, and ran on the shots it runs on without
        for a, b, c in zip(asked, with_obs, plain):
            assert all(a.asked) and not any(b.asked)
            assert all(np.array_equal(x, y) for x, y in zip(a.seen, c.seen))
            assert all(np.array_equal(x, y) for x, y in zip(a.masks, c.masks))
            assert len(a.seen) == len(c.seen)
    assert partly, "every case accepted every shot"


def test_an_empty_call_returns_pass_0_s_empty_result() -> None:
    for rule in GROUP_RULES:
        passes = [
            _Pass(np.zeros(0, bool), np.zeros((0, 3), np.uint8)) for _ in range(3)
        ]
        out = Consensus(passes, L, 2, rule=rule).run(_ids(0), np.zeros((0, 3)))
        assert out["converged"].shape == (0,)
        assert [len(p.seen) for p in passes] == [1, 0, 0]


def test_a_rule_reads_the_passes_agree_counts() -> None:
    passes = [_Pass([True], [A]) for _ in range(3)]
    with pytest.raises(ValueError, match="set agree"):
        Consensus(passes, L, None, rule="largest")
    with pytest.raises(ValueError, match="not None or one of"):
        Consensus(passes, L, 2, rule="veto")
    # without a rule the tier is the agree rule's: the first pair is taken
    # whatever a later pass says
    out = Consensus(
        [_Pass([True], [A]), _Pass([True], [A]), _Pass([True], [B])], L, 2
    ).run(_ids(1), np.zeros((1, 3)))
    assert bool(out["converged"][0])
