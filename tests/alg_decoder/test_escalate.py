"""
`decoder.escalate`: the cascade's loop, its batch and its result.

On test doubles and a toy graph, with no GPU: which stage answers each shot,
what the result and the record carry, and what a stage may hand back.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.decoder import escalate
from alg_decoder.protocol import ShotBatch, StageOut

if TYPE_CHECKING:
    from alg_decoder.cpu.stage import ShotCarry
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

N_AUG = 7


def _batch(ids: npt.ArrayLike, n_aug: int = N_AUG) -> ShotBatch:
    ids = np.asarray(ids, dtype=np.int64)
    return ShotBatch(
        det_values=np.zeros((len(ids), 3), dtype=np.uint8),
        channel_llr=np.zeros((len(ids), n_aug), dtype=np.float32),
        shot_ids=ids,
    )


class Fake:
    """
    The one stage double: accepts the shot ids in `mine` with correction
    id + 1, labeled `label` (default its name upper-cased) and, with
    `weight`, weighed id + 0.5; passes the rest on, or, as the cascade's
    `terminal` stage, consumes them failed with a hint. `split` replaces what
    it hands back, for the refusals.
    """

    def __init__(
        self,
        name: str,
        mine: Iterable[int] = (),
        *,
        device: str = "gpu",
        label: str | None = None,
        weight: bool = False,
        terminal: bool = False,
        split: Callable[[ShotBatch, list[dict[str, Any]]], StageOut] | None = None,
    ) -> None:
        self.name, self.mine, self.device = name, set(mine), device
        self.label, self.weight = label or name.upper(), weight
        self.terminal, self.split = terminal, split

    def run(self, batch: ShotBatch) -> StageOut:
        acc = [
            {
                "shot_id": int(s),
                "correction": np.full(N_AUG, int(s) + 1, np.int32),
                "accept_tier": self.label,
                **({"accept_weight": int(s) + 0.5} if self.weight else {}),
            }
            for s in batch.shot_ids
            if int(s) in self.mine
        ]
        if self.split is not None:
            return self.split(batch, acc)
        if self.terminal:
            acc += [
                {"shot_id": int(s), "correction": None, "hint": (None, b"h")}
                for s in batch.shot_ids
                if int(s) not in self.mine
            ]
            return StageOut(acc, batch.select([]))
        return StageOut(acc, batch.without(acc))


def test_the_first_stage_to_accept_a_shot_wins_and_the_unsolved_zero_fill() -> None:
    stages = [Fake("t1", {0, 2}), Fake("t2", {1, 2, 3})]
    res = escalate(stages, _batch([0, 1, 2, 3, 4]), N_AUG)
    corr = res.corrections
    assert corr[0, 0] == 1 and corr[2, 0] == 3  # t1's (correction = id + 1)
    assert corr[1, 0] == 2 and corr[3, 0] == 4  # t2's (2 already taken by t1)
    assert (corr[4] == 0).all() and res.failed.tolist() == [0, 0, 0, 0, 1]
    assert res.accept_tier.tolist() == ["T1", "T2", "T1", "T2", "none"]
    t = res.timing()
    assert t["t1_shots"] == 5 and t["t2_shots"] == 3


def test_the_result_aligns_to_the_batch_and_names_what_reached_each_stage() -> None:
    """
    Rows follow the batch's order whatever the shot ids; only a shot
    NOTHING accepted is "none"; failed = nothing accepted, with the terminal
    stage's hints for those.
    """
    stages = [
        Fake("t1", {0, 4}),
        Fake("t2", {2}, weight=True),
        Fake("p2", {3}, device="cpu", terminal=True, label="bp_p2"),
    ]
    res = escalate(stages, _batch([0, 1, 2, 3, 4, 5]), N_AUG)
    assert res.accept_tier.tolist() == ["T1", "none", "T2", "bp_p2", "T1", "none"]
    assert np.isnan(res.accept_weight[[0, 1, 3, 4, 5]]).all()
    assert res.accept_weight[2] == np.float32(2.5)
    assert res.failed.tolist() == [False, True, False, False, False, True]
    assert sorted(res.hints) == [1, 5]
    assert res.reached["p2"].tolist() == [False, True, False, True, False, True]
    t = res.timing()
    assert (t["t1_shots"], t["t2_shots"], t["p2_shots"]) == (6, 4, 3)
    shuffled = escalate(stages, _batch([5, 3, 0]), N_AUG)
    assert shuffled.accept_tier.tolist() == ["none", "bp_p2", "T1"]


def test_a_second_run_reports_only_its_own_shots() -> None:
    """Nothing accumulates on the stages between calls."""
    stages = [Fake("t1", {0}), Fake("p0", device="cpu", terminal=True)]
    escalate(stages, _batch(range(6)), N_AUG)
    t = escalate(stages, _batch([0, 1]), N_AUG).timing()
    assert (t["t1_shots"], t["p0_shots"]) == (2, 1)


def test_an_empty_batch_runs_no_stage() -> None:
    stages = [Fake("t1", {0}), Fake("p0", device="cpu", terminal=True)]
    res = escalate(stages, _batch([]), N_AUG)
    assert res.corrections.shape == (0, N_AUG) and res.failed.shape == (0,)
    assert res.stats == [] and res.reached == {} and res.timing() == {}


def test_stages_are_droppable_and_reorderable() -> None:
    a, b = Fake("t1", {0}), Fake("t2", {0, 1})
    only_b = escalate([b], _batch([0, 1]), N_AUG).corrections
    assert only_b[0, 0] == 1 and only_b[1, 0] == 2  # b claims both
    swapped = escalate([b, a], _batch([0, 1]), N_AUG).corrections
    assert swapped[0, 0] == 1  # b first now claims 0
    # who answers changed with order; whether someone answers did not
    assert (swapped != 0).any(axis=1).sum() == 2


def test_select_reindexes_the_ladder_masks() -> None:
    """`select` reindexes the masks (shot axis 1) with the data (shot axis 0)."""
    ids = np.array([10, 11, 12], dtype=np.int64)
    b = ShotBatch(
        det_values=np.zeros((3, 2), dtype=np.uint8),
        channel_llr=np.zeros((3, N_AUG), dtype=np.float32),
        shot_ids=ids,
        wire_active=np.array([[1, 2, 3], [4, 5, 6]]),
        # strings stand in for the per-shot carries, which select only reorders
        carry=cast("list[ShotCarry]", ["c10", "c11", "c12"]),
    )
    b.channel_llr[2, 0] = 9.0
    surv = b.select([2, 0])
    assert list(surv.shot_ids) == [12, 10]
    assert surv.wire_active is not None
    assert (surv.wire_active == [[3, 1], [6, 4]]).all()
    assert cast(object, surv.carry) == ["c12", "c10"]
    assert surv.channel_llr[0, 0] == 9.0 and surv.det_values.shape == (2, 2)
    assert b.without([{"shot_id": 11}]).shot_ids.tolist() == [10, 12]


@pytest.mark.parametrize(
    "split",
    [
        # drops a shot it neither answers nor passes on
        lambda batch, acc: StageOut(acc, batch.without(acc).select([])),
        # answers a shot and passes it on too
        lambda batch, acc: StageOut(acc, batch),
        # answers a shot it was never given
        lambda batch, acc: StageOut([*acc, {"shot_id": 99}], batch.without(acc)),
    ],
)
def test_a_stage_must_answer_or_pass_on_each_shot_exactly_once(
    split: Callable[[ShotBatch, list[dict[str, Any]]], StageOut],
) -> None:
    stages = [Fake("a", {0}, split=split), Fake("b", {1, 2})]
    with pytest.raises(RuntimeError, match="exactly once"):
        escalate(stages, _batch([0, 1, 2]), N_AUG)


def test_a_batch_with_repeated_shot_ids_is_refused() -> None:
    with pytest.raises(ValueError, match="shot ids repeat"):
        escalate([Fake("a", {0})], _batch([0, 1, 1]), N_AUG)


def test_loss_flags_need_one_row_per_shot() -> None:
    from alg_decoder.decoder import prepare_loss_batch

    det = np.zeros((3, 2), np.uint8)
    with pytest.raises(ValueError, match="each shot needs its own row"):
        prepare_loss_batch(
            cast("FactorGraph", SimpleNamespace()),
            det,
            np.zeros((2, 5), bool),
            blend_alpha=0,
        )


def _toy_context(seed: int = 1, n_det: int = 12, n_mech: int = 30) -> DemContext:
    """A random lossless DEM, densities 0.2 (H) and 0.3 (L)."""
    import scipy.sparse as sp

    from alg_decoder.dem_tools.map_to_context import lossless_context

    rng = np.random.default_rng(seed)
    H = sp.csr_matrix((rng.random((n_det, n_mech)) < 0.2).astype(np.uint8))
    L = sp.csr_matrix((rng.random((1, n_mech)) < 0.3).astype(np.uint8))
    return lossless_context(H, L, np.full(n_mech, 1e-2))


def test_an_ip_stage_is_recorded_as_the_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An in-cascade ip stage's accepts are labeled "ip" and recorded as "ip_ok";
    whether each was proven reaches the result, and a shot it leaves unsolved
    keeps the CPU stages' posterior as its hint.
    """
    from legacy_specs import config_of

    from alg_decoder import ip as ip_mod
    from alg_decoder.decoder import Decoder
    from alg_decoder.protocol import shot_labels

    seen: dict[str, Any] = {}

    def fake_ip(
        H: Any,
        det_values: npt.NDArray[np.uint8],
        priors: npt.NDArray[np.float64],
        *,
        hints: Any = None,
        return_optimal: bool = False,
        **kw: Any,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        F = det_values.shape[0]
        seen["hints"] = hints
        ok = np.arange(F) % 3 != 2
        return np.zeros((F, H.shape[1]), np.uint8), ok, np.arange(F) % 3 == 0

    monkeypatch.setattr(ip_mod, "ip_rescue", fake_ip)
    ctx = _toy_context()
    cascade = [
        {"kind": "cpu_sweep", "name": "p0", "knobs": {"threads": 1}},
        {"kind": "ip", "name": "exact_rescue"},
    ]
    dec = Decoder(config_of(cascade), ctx)
    det = np.random.default_rng(2).integers(0, 2, (24, ctx.num_detectors), np.uint8)
    res = dec.decode(det, project=False).result
    ip = np.isin(np.arange(24), list(res.ip_optimal))
    labels, counts = shot_labels(np.ones(24, bool), res.failed, has_gpu=False, ip=ip)

    to_ip = np.flatnonzero(res.reached["exact_rescue"])
    assert 3 <= to_ip.size < 24, "the toy needs shots on both sides of the CPU stage"
    assert all(h is not None for h in seen["hints"])  # warm from the carry
    solved, unsolved = to_ip[np.arange(to_ip.size) % 3 != 2], to_ip[2::3]
    assert set(res.accept_tier[solved]) == {"ip"}
    assert set(res.accept_tier[unsolved]) == {"none"}
    methods = np.asarray(labels)
    assert set(methods[solved]) == {"ip_ok"} and set(methods[unsolved]) == {"cpu_fail"}
    cpu_ok = np.setdiff1d(np.arange(24), to_ip)
    assert set(methods[cpu_ok]) == {"cpu_ok"}
    assert counts == {"t3_ours": 24, "t3_ours_converged": cpu_ok.size}
    assert {int(r): bool(v) for r, v in res.ip_optimal.items()} == {
        int(r): bool(k % 3 == 0) for k, r in enumerate(to_ip) if k % 3 != 2
    }
    assert res.failed.tolist() == np.isin(np.arange(24), unsolved).tolist()
    assert sorted(res.hints) == unsolved.tolist()


def test_an_ip_stages_label_is_fixed() -> None:
    from legacy_specs import config_of

    from alg_decoder import config

    cfg = config_of([{"kind": "ip", "name": "exact_rescue_60s"}])  # > 8 chars
    (stage,) = cfg.decoder.stages
    assert stage.label == "ip"
    data = config.to_json(cfg)
    data["decoder"]["stages"][0]["label"] = "IP0"
    with pytest.raises(ValueError, match="recorded as 'ip'"):
        config.from_json(data)


def test_a_record_refuses_an_ip_proof_for_a_failed_row() -> None:
    from alg_decoder.protocol import BatchRecord, shot_labels

    obs = np.zeros((2, 1), bool)
    BatchRecord.of(obs, ["ip_ok", "cpu_fail"], [False, True], ip_optimal={0: True})
    with pytest.raises(ValueError, match="no ip stage accepted"):
        BatchRecord.of(obs, ["ip_ok", "cpu_fail"], [False, True], ip_optimal={1: 0})
    with pytest.raises(ValueError, match="cannot have failed"):
        shot_labels([True, True], [False, True], ip=[False, True])


def _sparse(named: bool) -> Callable[[ShotBatch, list[dict[str, Any]]], StageOut]:
    """
    A `Fake` split: each accepted shot's correction becomes a sparse 0/1 row
    of its id's, and with `named` the result names the row's set entries
    ("set": the columns, ascending, and their values), as a GPU stage does for
    a tier that returns them.
    """

    def split(batch: ShotBatch, acc: list[dict[str, Any]]) -> StageOut:
        for r in acc:
            cols = np.flatnonzero((np.arange(N_AUG) * (r["shot_id"] + 1)) % 3 == 1)
            row = np.zeros(N_AUG, dtype=np.uint8)
            row[cols] = 1
            r["correction"] = row
            if named:
                r["set"] = (cols.astype(np.int64), row[cols])
        return StageOut(acc, batch.without(acc))

    return split


def test_rows_are_written_from_set_entries_and_the_batch_s_are_kept() -> None:
    """
    Set entries give the rows dense corrections give. Where every answering
    stage names them, the result carries the batch's (`CascadeResult.entries`,
    in `np.nonzero(corrections)` order, with the values); otherwise none.
    """
    ids = [4, 0, 2, 5, 1, 3]

    def run(*named: bool) -> Any:
        stages = [
            Fake("t1", {0, 5}, split=_sparse(named[0])),
            Fake("t2", {1, 2, 4}, split=_sparse(named[1])),
        ]
        return escalate(stages, _batch(ids), N_AUG)

    dense, sparse, mixed = run(False, False), run(True, True), run(True, False)
    assert dense.corrections.any() and not dense.corrections[5].any()  # shot 3
    for res in (sparse, mixed):
        assert res.corrections.tobytes() == dense.corrections.tobytes()
        assert res.failed.tolist() == dense.failed.tolist()
    assert dense.entries is None and mixed.entries is None
    rows, cols = np.nonzero(dense.corrections)
    assert sparse.entries is not None
    assert sparse.entries[0].tolist() == rows.tolist()
    assert sparse.entries[1].tolist() == cols.tolist()
    assert sparse.entries[2].tolist() == dense.corrections[rows, cols].tolist()
    # no shot answered: no entry, and still the batch's own
    none = escalate([Fake("t1", split=_sparse(True))], _batch(ids), N_AUG)
    assert none.entries is not None and none.entries[0].size == 0
