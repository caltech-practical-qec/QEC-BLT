"""
`alg_decoder.stages`: the kind registry, what a stage refuses, the options.

Covers what a kind's check refuses, the cascade's own rules, which stages run
the ladder, and the stage options (prior scale, the pass-on CPU stack, the
in-process IP) on test doubles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import local_configs
import numpy as np
import numpy.typing as npt
import pytest
from legacy_specs import CPU_KINDS, config_of, cpu, cpu_loss_policy, stage_json

from alg_decoder import config

if TYPE_CHECKING:
    from alg_decoder.cpu.engine import CpuEngine
    from alg_decoder.cpu.stage import CpuStage, ShotCarry
    from alg_decoder.cpu.strategies import Strategy
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

_MODEL = {"correlation_patches": False}


def _data(
    *pairs: tuple[dict[str, Any], dict[str, Any]], blend: float = 0.0
) -> dict[str, Any]:
    """A config's JSON data of `(stage, execution)` pairs."""
    return {
        "decoder": {
            "stages": [st for st, _ in pairs],
            "blend_alpha": blend,
            "loss_model": dict(_MODEL),
        },
        "execution": {
            "devices": "all",
            "resident": "all",
            "stages": {st["name"]: ex for st, ex in pairs},
        },
    }


def _stage(
    kind: str,
    *,
    blend: float = 0.0,
    name: str = "S",
    label: str | None = None,
    knobs: dict[str, Any] | None = None,
    execution: dict[str, Any] | None = None,
    **top: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A full stage of `kind` (the `legacy_specs` defaults), then the changes."""
    base = "gpu_bp" if kind == "t4" else kind
    policy = cpu_loss_policy(blend) if base in CPU_KINDS.values() else {}
    st, ex = stage_json({"kind": base, "name": "S", "knobs": policy}, blend)
    st["kind"], st["name"] = kind, name
    if label is not None:
        st["label"] = label
    st["knobs"].update(knobs or {})
    ex.update(execution or {})
    st.update(top)
    return st, ex


@pytest.mark.parametrize(
    "kind, change, match",
    [
        ("t4", {}, "kind must be"),
        ("gpu_bp", {"name": "none"}, "stage name"),
        ("gpu_bp", {"name": "x" * 25}, "stage name"),
        ("gpu_bp", {"name": "a-b"}, "stage name"),
        # x_cpu's timing key x_cpu_s is stage x's CPU seconds
        ("gpu_bp", {"name": "x_cpu"}, "timing key"),
        ("cpu_sweep", {"name": "p0_SHOTS"}, "timing key"),
        ("gpu_bp", {"label": "nine_char"}, "label"),
        ("ip", {"label": "IP"}, "recorded as 'ip'"),
        ("gpu_bp", {"label": "ip"}, "is the ip kind's"),
        ("cpu_sweep", {"label": "ip"}, "is the ip kind's"),
        ("gpu_bp", {"knobs": {"quorum": 2}}, r"unknown \['quorum'\]"),
        ("gpu_relay", {"knobs": {"iters": 30}}, r"unknown \['iters'\]"),
        ("gpu_relay", {"execution": {"threads": 4}}, r"unknown \['threads'\]"),
        ("gpu_bp", {"blocks": ["P0Sweep"]}, r"unknown \['blocks'\]"),
        ("cpu_sweep", {"knobs": {"bogus": 1}}, "unknown"),
        ("cpu_sweep", {"knobs": {"prior_scale": 0.7}}, "unknown"),
        ("cpu_sweep", {"knobs": {"quorum": 2}}, "unknown"),
        # the loss policy is the decoder's blend, never a stage's knob
        ("cpu_sweep", {"knobs": {"loss_mode": "ladder"}}, r"unknown \['loss_mode'\]"),
        ("cpu_sweep", {"knobs": {"blend_alpha": 0.5}}, r"unknown \['blend_alpha'\]"),
        # a knob nothing would read must be None, one that would be read set:
        # a ladder setting at blend 0, a mem gamma under the remix relay
        ("cpu_sweep", {"knobs": {"ladder_every": 2}}, "ladder's settings"),
        ("cpu_sweep", {"blend": 1.0, "knobs": {"loss_damping": None}}, "ladder's"),
        (
            "cpu_quorum_relay",
            {"knobs": {"relay_kind": "remix", "gamma0": 0.5}},
            "mem relay's settings",
        ),
        (
            "cpu_quorum_relay",
            {"knobs": {"relay_kind": "mem", "gamma0": None}},
            "mem relay's settings",
        ),
        ("cpu_quorum_relay", {"knobs": {"mem_ladder": True}}, "mem_ladder"),
        (
            "cpu_quorum_relay",
            {
                "blend": 1.0,
                "knobs": {
                    "relay_kind": "remix",
                    "mem_ladder": True,
                    **dict.fromkeys(
                        ("gamma0", "gamma0_iters", "gamma_center", "gamma_width")
                    ),
                },
            },
            "mem_ladder",
        ),
        ("cpu_sweep", {"execution": {"threads": 0}}, "threads"),
        ("cpu_sweep", {"knobs": {"consensus": 9}}, "consensus"),
        ("gpu_bp", {"knobs": {"prior_scale": 0.0}}, "outside"),
        ("gpu_bp", {"execution": {"stops": [5]}}, "latched"),
        (
            "gpu_bp",
            {"knobs": {"latch_every": 2, "iters": 20}, "execution": {"stops": [5]}},
            "multiple",
        ),
        (
            "gpu_bp",
            {"knobs": {"latch_every": 1}, "execution": {"stops": [10]}},
            "increasing",
        ),
        ("gpu_bp", {"execution": {"stop_piece": 8}}, "stop_piece"),
        ("gpu_bp", {"knobs": {"jitter_seed": 7}}, "jitter"),
        ("gpu_bp", {"knobs": {"pauli_jitter": 0.1}}, "jitter"),
        ("gpu_relay", {"knobs": {"pass_check_perm": True}}, "consensus > 1"),
        ("gpu_relay", {"knobs": {"pass_gamma_center": 0.4}}, "consensus > 1"),
        (
            "gpu_relay",
            {"knobs": {"reshuffle": 1, "consensus": 2, "pass_check_perm": True}},
            "reshuffle",
        ),
        ("ip", {"knobs": {"time_limit": 0.0}}, "time_limit"),
        ("ip", {"knobs": {"work_limit": -1.0}}, "work_limit"),
        ("ip", {"knobs": {"sessions": 0}}, "sessions"),
    ],
)
def test_stages_that_would_decode_something_else_are_refused(
    kind: str, change: dict[str, Any], match: str
) -> None:
    change = dict(change)
    blend = change.pop("blend", 0.0)
    data = _data(_stage(kind, blend=blend, **change), blend=blend)
    with pytest.raises((ValueError, TypeError), match=match):
        config.from_json(data)


def test_terminal_stages_end_the_cascade() -> None:
    ip, bp = _stage("ip", name="ip"), _stage("gpu_bp", name="t1")
    with pytest.raises(ValueError, match="last stage"):
        config.from_json(_data(ip, bp))
    with pytest.raises(ValueError, match="repeat"):
        config.from_json(
            _data(_stage("gpu_bp", name="t2"), _stage("gpu_relay", name="T2"))
        )
    with pytest.raises(ValueError, match="at least one stage"):
        config.from_json(_data())  # every shot would fail with a zero correction


def test_the_last_cpu_strategy_records_failures_even_before_an_ip_stage() -> None:
    """
    A failed shot's CPU work is recorded once, by the last CPU strategy stage;
    an ip stage after it is on the cpu device but carries no CPU tally.
    """
    import scipy.sparse as sp

    from alg_decoder.dem_tools.map_to_context import lossless_context
    from alg_decoder.stages.build import build_stages

    rng = np.random.default_rng(1)
    H = sp.csr_matrix((rng.random((12, 30)) < 0.2).astype(np.uint8))
    L = sp.csr_matrix((rng.random((1, 30)) < 0.3).astype(np.uint8))
    ctx = lossless_context(H, L, np.full(30, 1e-2))
    cfg = config_of([*cpu(), {"kind": "ip", "name": "ip"}])
    stages = build_stages(ctx, cfg)
    flags = [
        (s.name, s.last_cpu, s.terminal) for s in cast("list[CpuStage]", stages[:-1])
    ]
    assert flags[-1] == ("p4", True, False)
    assert not any(last for _, last, _ in flags[:-1])


def test_a_config_validated_where_written_validates_where_built() -> None:
    """
    A config is checked where it is written and again where it is built (a
    driver and a container): its JSON form loads back to itself.
    """
    from legacy_specs import production

    cfg = config_of([*production({"t2_quorum": 2}), {"kind": "ip", "name": "ip"}])
    assert config.from_json(config.to_json(cfg)) == cfg
    assert config.loads(config.dumps(cfg)) == cfg


def test_a_prior_scaled_stage_scales_only_what_it_decodes() -> None:
    from alg_decoder.gpu.stage import ScaledPrior
    from alg_decoder.loss.masking import BIG_LLR

    seen: list[npt.NDArray[np.float32]] = []

    class Tier:
        E = 7

        def run(
            self,
            det_values: npt.NDArray[np.uint8],
            channel_llr: npt.NDArray[np.float32],
            **kw: Any,
        ) -> dict[str, npt.NDArray[np.bool_]]:
            seen.append(channel_llr.copy())
            return {"converged": np.zeros(len(det_values), bool)}

    llr = np.array([[2.0, -4.0, BIG_LLR]], dtype=np.float32)
    proxy = ScaledPrior(Tier(), 0.5)
    proxy.run(np.zeros((1, 3), np.uint8), llr)
    assert seen[0].tolist() == [[1.0, -2.0, BIG_LLR]]  # frozen mechanism untouched
    assert llr.tolist() == [[2.0, -4.0, BIG_LLR]]  # the caller's priors unchanged
    assert proxy.E == 7  # counters pass through


def test_prior_scaling_never_freezes_a_live_column() -> None:
    from alg_decoder.gpu.stage import ScaledPrior
    from alg_decoder.loss.masking import FROZEN_THR

    seen: list[npt.NDArray[np.float32]] = []

    class Tier:
        def run(
            self,
            det_values: npt.NDArray[np.uint8],
            channel_llr: npt.NDArray[np.float32],
            **kw: Any,
        ) -> None:
            seen.append(channel_llr.copy())

    llr = np.array([[9.2, -12.0, FROZEN_THR + 2]], dtype=np.float32)
    ScaledPrior(Tier(), 2.0).run(np.zeros((1, 3), np.uint8), llr)
    live = seen[0][0, :2]
    assert np.all(np.abs(live) < FROZEN_THR) and seen[0][0, 2] == FROZEN_THR + 2


def test_a_gpu_stage_labels_and_weighs_its_accepts() -> None:
    """
    A GPU stage accepts the converged lanes with its label and the tier's
    accepted-correction weight, and passes the rest on with their own priors.
    """
    from alg_decoder.gpu.stage import GpuStage
    from alg_decoder.protocol import ShotBatch

    class Tier:
        E = 3

        def run(
            self,
            det_values: npt.NDArray[np.uint8],
            channel_llr: npt.NDArray[np.float32],
            **kw: Any,
        ) -> dict[str, npt.NDArray[Any]]:
            n = len(det_values)
            conv = np.arange(n) % 2 == 1
            return {
                "converged": conv,
                "correction": np.ones((n, 4), np.uint8),
                "best_weight": np.arange(n, dtype=np.float32),
            }

    llr = np.arange(20, dtype=np.float32).reshape(5, 4)
    batch = ShotBatch(
        det_values=np.zeros((5, 3), np.uint8),
        channel_llr=llr,
        shot_ids=np.arange(10, 15),
    )
    out = GpuStage("t2", "T2", Tier(), chunk_size=2).run(batch)
    assert [r["shot_id"] for r in out.results] == [11, 13]
    assert {r["accept_tier"] for r in out.results} == {"T2"}
    # chunks of 2: the second chunk's lane 1 is shot 13, weight 1
    assert [r["accept_weight"] for r in out.results] == [1.0, 1.0]
    assert out.rest.shot_ids.tolist() == [10, 12, 14]
    assert np.array_equal(out.rest.channel_llr, llr[[0, 2, 4]])


def test_a_cpu_stage_passes_on_what_it_fails() -> None:
    """
    A CPU stage that is not the cascade's last hands the shots it fails,
    with their priors and carry, to the next stage (a later CPU stage or the
    IP), and labels its accepts with its own label. The last one consumes
    them, each with its IP warm start.
    """
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.decoder import escalate
    from alg_decoder.protocol import ShotBatch, StageOut, unpack_hint

    class Engine:
        """
        Accepts the shots whose detector values start with 1; a failed shot's
        best posterior is its row index.
        """

        num_mech, num_detectors, nnz, bp_wall_budget_s = 4, 3, 8, None

        def run_block(
            self,
            block: object,
            det_values: npt.NDArray[np.uint8],
            channel_llr: npt.NDArray[np.float32],
            carry: ShotCarry,
        ) -> npt.NDArray[np.uint8] | None:
            if det_values[0]:
                return np.ones(4, np.uint8)
            carry.best_llr = np.full(4, -float(channel_llr[0]), np.float32)
            return None

    class Block:
        method = "bp_p0"

    seen: dict[str, Any] = {}

    class Next:
        name = "IP"
        device = "cpu"

        def run(self, batch: ShotBatch) -> StageOut:
            seen["ids"] = batch.shot_ids.tolist()
            seen["llr"] = batch.channel_llr.copy()
            seen["carry"] = batch.carry
            out = [
                {
                    "shot_id": int(s),
                    "correction": np.zeros(4, np.uint8),
                    "accept_tier": "IP",
                }
                for s in batch.shot_ids
            ]
            return StageOut(out, batch.select([]))

    det_values = np.array(
        [[1, 1, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 1]], np.uint8
    )
    llr = np.arange(20, dtype=np.float32).reshape(5, 4)
    batch = ShotBatch(det_values=det_values, channel_llr=llr, shot_ids=np.arange(5))
    stage = CpuStage(
        cast("CpuEngine", Engine()),
        cast("Strategy", Block()),
        "p0",
        "P0X",
        threads=1,
        terminal=False,
    )
    res = escalate([stage, Next()], batch, 4)
    assert seen["ids"] == [1, 3] and np.array_equal(seen["llr"], llr[[1, 3]])
    assert [c.best_llr[0] for c in seen["carry"]] == [-4.0, -12.0]
    assert res.accept_tier.tolist() == ["P0X", "IP", "P0X", "IP", "P0X"]
    assert res.reached["IP"].tolist() == [False, True, False, True, False]
    assert res.corrections[0].tolist() == [1, 1, 1, 1]
    # as the cascade's last stage it consumes the failures, with their hints
    last = CpuStage(
        cast("CpuEngine", Engine()), cast("Strategy", Block()), "p0", "P0X", threads=1
    )
    res = escalate([last], batch, 4)
    assert res.failed.tolist() == [False, True, False, True, False]
    assert sorted(res.hints) == [1, 3]
    # a hint is the hard decision of the best posterior: its negative LLRs are 1
    for i in (1, 3):
        assert unpack_hint(res.hints[i], 4).tolist() == [1, 1, 1, 1]


def test_the_ip_stage_solves_what_it_is_handed() -> None:
    """
    A toy repetition-like graph: the IP returns a minimum-weight correction
    consistent with the detector values and labels it with the stage label.
    """
    pytest.importorskip("gurobipy")  # the `gurobi` extra is optional
    import scipy.sparse as sp

    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.ip import IpStage

    H = sp.csr_matrix(
        np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    )
    det_values = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    llr = np.full((2, 4), np.log(999.0), dtype=np.float32)
    batch = ShotBatch(det_values=det_values, channel_llr=llr, shot_ids=np.array([7, 9]))
    results, rest, _ = IpStage(H, "ip", "IP", 10.0, 1).run(batch)
    assert len(rest) == 0 and [r["accept_tier"] for r in results] == ["IP", "IP"]
    for r, s in zip(results, det_values, strict=True):
        assert np.array_equal(H @ r["correction"] % 2, s)
    assert results[0]["correction"].sum() == 1  # weight-1 explanation


def test_the_ip_stages_work_limit_is_none_unless_given_and_reaches_gurobi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `work_limit` (Gurobi's deterministic WorkLimit) is off at None and,
    given, reaches every solve.
    """
    pytest.importorskip("gurobipy")  # the `gurobi` extra is optional
    import scipy.sparse as sp

    from alg_decoder import ip as ip_mod
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.build import build_stage

    seen: list[float | None] = []
    real = ip_mod._solve_one

    def spy(*a: Any, **kw: Any) -> Any:
        seen.append(kw.get("work_limit"))
        return real(*a, **kw)

    monkeypatch.setattr(ip_mod, "_solve_one", spy)
    H = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    batch = ShotBatch(
        det_values=np.array([[1, 0]], np.uint8),
        channel_llr=np.full((1, 3), 5.0, dtype=np.float32),
        shot_ids=np.array([0]),
    )

    class Ctx:
        H_csr = H

    for knobs, want in (({}, None), ({"work_limit": 2.5}, 2.5)):
        cfg = config_of([{"kind": "ip", "name": "ip", "knobs": knobs}])
        (stage,) = cfg.decoder.stages
        assert (stage.knobs.time_limit, stage.knobs.threads) == (60.0, 4)
        ex = cfg.execution.stages["ip"]
        (r,) = (
            build_stage(cast("FactorGraph", Ctx()), stage, ex, blend_alpha=0.0)
            .run(batch)
            .results
        )
        assert r["accept_tier"] == "ip" and seen[-1] == want


def test_the_ip_stages_sessions_knob_reaches_the_rescue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `sessions` is how many license sessions one call opens: 2 unless the config
    says otherwise, and the stage hands the rescue its knob.
    """
    import scipy.sparse as sp

    from alg_decoder import ip as ip_mod
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.build import build_stage

    # Arrange
    seen: list[int] = []

    def rescue(H: Any, det_values: Any, priors: Any, **kw: Any) -> Any:
        seen.append(kw["sessions"])
        shots = len(det_values)
        zeros = np.zeros((shots, H.shape[1]), np.uint8)
        return zeros, np.zeros(shots, bool), np.zeros(shots, bool)

    monkeypatch.setattr(ip_mod, "ip_rescue", rescue)
    H = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    batch = ShotBatch(
        det_values=np.array([[1, 0]], np.uint8),
        channel_llr=np.full((1, 3), 5.0, dtype=np.float32),
        shot_ids=np.array([0]),
    )

    class Ctx:
        H_csr = H

    for knobs, want in (({}, 2), ({"sessions": 1}, 1)):
        cfg = config_of([{"kind": "ip", "name": "ip", "knobs": knobs}])
        (stage,) = cfg.decoder.stages
        ex = cfg.execution.stages["ip"]
        # Act
        build_stage(cast("FactorGraph", Ctx()), stage, ex, blend_alpha=0.0).run(batch)
        # Assert
        assert stage.knobs.sessions == want and seen[-1] == want


def test_the_ip_stage_hands_the_rescue_its_limits_and_each_carry_s_hard_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The stage hands `ip_rescue` its `time_limit` and `threads`, and each
    shot's warm start is its carried posterior hard-decided (a negative LLR is
    a 1; no posterior, no start). A shot left unsolved keeps that posterior's
    hard decision as its hint.
    """
    import scipy.sparse as sp

    from alg_decoder import ip as ip_mod
    from alg_decoder.cpu.stage import ShotCarry
    from alg_decoder.protocol import ShotBatch, unpack_hint
    from alg_decoder.stages.ip import IpStage

    # Arrange
    seen: dict[str, Any] = {}

    def rescue(H: Any, det_values: Any, priors: Any, **kw: Any) -> Any:
        seen.update(kw)
        shots = len(det_values)
        zeros = np.zeros((shots, H.shape[1]), np.uint8)
        return zeros, np.zeros(shots, bool), np.zeros(shots, bool)

    monkeypatch.setattr(ip_mod, "ip_rescue", rescue)
    H = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    posterior = np.array([-2.0, 3.0, -0.5], np.float32)
    batch = ShotBatch(
        det_values=np.array([[1, 0], [0, 1]], np.uint8),
        channel_llr=np.full((2, 3), 5.0, dtype=np.float32),
        shot_ids=np.array([0, 1]),
        carry=[ShotCarry(key=0, best_res=1, best_llr=posterior), ShotCarry(1, 2)],
    )
    # Act
    results, _, _ = IpStage(H, "ip", "IP", time_limit=7.5, threads=3).run(batch)
    # Assert
    assert (seen["time_limit"], seen["threads"]) == (7.5, 3)
    start, none = seen["hints"]
    assert start.tolist() == [1, 0, 1] and none is None
    assert unpack_hint(results[0]["hint"], 3).tolist() == [1, 0, 1]
    assert "hint" not in results[1]


def test_an_ip_stage_from_knobs_is_the_kinds() -> None:
    """
    `IpStage.from_knobs` checks the kind's knobs, so an IP built outside a
    cascade (a window rescue) is refused as one in a cascade would be.
    """
    from alg_decoder.stages.ip import IpKnobs, IpStage

    st = IpStage.from_knobs("H", "IP0", "IP0", IpKnobs(60.0, 4, None, 2))
    assert (st.name, st.label, st.time_limit, st.threads, st.work_limit) == (
        "IP0",
        "IP0",
        60.0,
        4,
        None,
    )
    assert IpStage.from_knobs("H", "a", "b", IpKnobs(60.0, 4, 2.5, 2)).work_limit == 2.5
    with pytest.raises(ValueError, match="threads"):
        IpStage.from_knobs("H", "a", "b", IpKnobs(60.0, 0, None, 2))


def test_the_ip_stage_never_uses_a_frozen_column() -> None:
    """
    A frozen mechanism (llr >= FROZEN_THR) is impossible for this shot, so the
    exact solver must not take it even where it would be the cheapest fix.
    """
    pytest.importorskip("gurobipy")  # the `gurobi` extra is optional
    import scipy.sparse as sp

    from alg_decoder.loss.masking import BIG_LLR
    from alg_decoder.protocol import ShotBatch
    from alg_decoder.stages.ip import IpStage

    # mechanism 0 alone explains the detector values (weight ~20 if priced);
    # mechanisms 1 + 2 do it at weight 2 x 15 = 30, so a priced frozen
    # mechanism would win
    H = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8))
    llr = np.array([[BIG_LLR, 15.0, 15.0]], dtype=np.float32)
    batch = ShotBatch(
        det_values=np.array([[1, 1]], np.uint8), channel_llr=llr, shot_ids=np.array([0])
    )
    (r,) = IpStage(H, "ip", "IP", 10.0, 1).run(batch).results
    assert r["accept_tier"] == "IP" and r["correction"].tolist() == [0, 1, 1]


def test_a_loss_model_no_stage_would_read_is_refused(patched_ctx: FactorGraph) -> None:
    """
    A factor graph built under correlation patches carries its pairs; a
    cascade whose stages all mask would ignore them.
    """
    from alg_decoder.stages.build import build_stages

    assert patched_ctx.corr is not None
    with pytest.raises(ValueError, match="never runs the ladder"):
        build_stages(patched_ctx, config_of(cpu()))


def test_a_quorum_relay_runs_the_ladder_only_where_its_relay_does() -> None:
    """
    P2's mem relay masks the loss mechanisms unless `mem_ladder` is on, so a
    loss model or a ladder-only refusal must not count it as ladder-running.
    """
    from alg_decoder.stages.registry import runs_ladder

    def runs(kind: str, blend: float = 1.0, **knobs: Any) -> bool:
        if kind in CPU_KINDS.values():
            knobs = {**cpu_loss_policy(blend), **knobs}
        cfg = config_of(
            [{"kind": kind, "name": "A", "knobs": knobs}], blend_alpha=blend
        )
        return runs_ladder(cfg.decoder.stages[0], blend)

    assert runs("cpu_sweep")
    assert not runs("cpu_sweep", blend=0.0)
    assert not runs("cpu_quorum_relay")  # relay_kind mem by default
    assert runs("cpu_quorum_relay", mem_ladder=True)
    assert runs("cpu_quorum_relay", relay_kind="remix")
    assert runs("gpu_bp") and not runs("gpu_bp", blend=0.0)


def test_the_decoders_blend_is_every_cpu_stages_loss_policy() -> None:
    """
    One blend drives the masking and every CPU stage's loss policy: the mask
    at 0, the ladder at that blend above it.
    """
    from alg_decoder.stages.cpu import loss_policy

    for blend in (0.0, 0.5, 1.0):
        cfg = config_of(cpu(cpu_loss_policy(blend)), blend_alpha=blend)
        policies = {loss_policy(s.knobs, blend) for s in cfg.decoder.stages}
        (policy,) = policies
        if blend:
            assert (policy.loss_mode, policy.blend_alpha) == ("ladder", blend)
        else:
            assert policy.loss_mode == "mask" and policy.blend_alpha is None


def test_no_shipped_config_gives_a_cpu_engine_a_wall_budget(
    dem_ctx: DemContext,
) -> None:
    """
    Every shipped config's CPU stages build their engine with no BP wall
    budget, which would make the CPU stages' decodes depend on timing.
    """
    from alg_decoder.cpu.stage import CpuStage
    from alg_decoder.stages.build import build_stages

    with_cpu = set()
    for name in [*config.names(), *local_configs.names()]:
        stages = build_stages(dem_ctx, local_configs.named(name), devices={"cpu"})
        for s in stages:
            if isinstance(s, CpuStage):
                assert s.engine.bp_wall_budget_s is None, (name, s.name)
                with_cpu.add(name)
    assert "loss_fallback_cpu_ip_2026_11" in with_cpu


def test_every_shipped_config_loads_at_its_blend() -> None:
    """
    Each shipped config passes every kind's check at its own blend: 0 for the
    lossless configs, 1 for the loss configs.
    """
    blends = {
        "lossfree_items_2026_10_q3": 0.0,
        "loss_reliable_first_2026_11": 1.0,
        "sandbox_joint_t1d": 1.0,
        "loss_fallback_cpu_ip_2026_11": 1.0,
        "loss_staircase_passes_2026_11": 1.0,
        "loss_budget_stack_2026_11": 1.0,
        "loss_budget_stack_24_layers_2026_11": 1.0,
        "loss_relay_vote_1ms_2026_11": 1.0,
        "loss_relay_vote_2ms_2026_11": 1.0,
        "loss_relay_vote_4ms_2026_11": 1.0,
        "loss_relay_vote_8ms_2026_11": 1.0,
    }
    assert set(blends) == {*config.names(), *local_configs.names()}
    for name, blend in blends.items():
        assert local_configs.named(name).decoder.blend_alpha == blend
