"""
Expand compact stage specs and flat CPU-stack keys into full decoder configs.

The decoder's configs state every knob. Many tests are written in two compact
forms that this module expands:

- A sparse stage spec is a dict `{"kind", "name", "knobs"}` with optional
  `"label"` and `"note"`; a knob left out takes its kind's default (`KINDS`).
- The CPU stack's flat keys (`phase<k>_*`) sit over the strategies' defaults
  (`FLAT_DEFAULTS`).

Tests that compare against recorded counts depend on these default tables, so
they must not change. Entry points:

- `config_of`: sparse specs -> a `config.Config`, with knobs nothing reads
  nulled as `config` requires.
- `cpu_specs`, `production`: the CPU strategies as sparse specs from flat keys,
  and a T1, T2, P0..P4 cascade.
- `engine`: a `CpuEngine` from flat keys (`stack_of`, `policy_of`), with
  `priors` as `cpu_batch.decode_batch`'s default channel LLRs.
- `tier_of`, `built_stage_of`, `stages_of`, `decoder_of`: a tier, a stage, a
  cascade's stages, and a decoder (a `Decoder` on a DEM, a
  `problems.PlanDecoder` on a window plan) built from sparse specs.
"""

from __future__ import annotations

import types
import typing
from collections.abc import Iterable
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from problems import PlanDecoder

    from alg_decoder.config import Config, StageConfig
    from alg_decoder.cpu.engine import CpuEngine, LossPolicy
    from alg_decoder.decoder import Decoder
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.dem_tools.windows.plan import WindowPlan
    from alg_decoder.gpu.bp import GpuBP
    from alg_decoder.gpu.relay import GpuRelayBP
    from alg_decoder.loss.graph import FactorGraph

#: kind -> its device, every knob it read -> its default (None: absent unless
#: given), its execution knobs, its fixed label
KINDS: dict[str, dict[str, Any]] = {
    "gpu_bp": {
        "device": "gpu",
        "knobs": {
            "iters": 10,
            "k": 224,
            "algorithm": "hybrid",
            "hybrid_sp_iters": 5,
            "alpha_max": 0.95,
            "alpha_tau": 4.0,
            "offset": 0.0,
            "latch_every": 0,
            "check_order": 0,
            "remove_frozen": False,
            "cost_veto": None,
            "pauli_jitter": 0.0,
            "jitter_seed": 20261001,
            "soft_merge": None,
            "ladder_every": 1,
            "prior_scale": 1.0,
            "chunk_size": 512,
            "chunk_scale": 1,
            "stops": None,
            "stop_piece": None,
            "graph_segment": 0,
            "exit_every": 0,
        },
        "execution": (
            "chunk_scale",
            "chunk_size",
            "exit_every",
            "graph_segment",
            "stop_piece",
            "stops",
        ),
        "label": None,
    },
    "gpu_relay": {
        "device": "gpu",
        "knobs": {
            "k": 16,
            "num_sets": 40,
            "quorum": 3,
            "gamma_center": 0.15,
            "gamma_width": 0.9,
            "leg_max_iter": 60,
            "gamma0": 0.1,
            "gamma0_iters": 120,
            "alpha": 1.0,
            "alpha_const": True,
            "latch_every": 0,
            "remove_frozen": False,
            "check_order": 0,
            "reshuffle": 0,
            "seed": 12345,
            "consensus": 1,
            "pass_check_perm": False,
            "pass_gamma_center": None,
            "soft_merge": None,
            "batch_size": 512,
            "ladder_every": 1,
            "prior_scale": 1.0,
            "chunk_size": 512,
        },
        "execution": ("batch_size", "chunk_size"),
        "label": None,
    },
    "cpu_sweep": {
        "device": "cpu",
        "knobs": {
            "variants": [
                ("std", 1.0, 0.0, 0),
                ("rnd", 1.0, 0.0, 1000000),
                ("opt", 0.8, 0.0, 100000),
                ("pes", 1.2, 0.0, 200000),
                ("thm", 1.0, 0.2, 300000),
            ],
            "iters": 100,
            "alpha_max": 0.99,
            "tau": 5.0,
            "consensus": 1,
            "loss_mode": "mask",
            "blend_alpha": 1.0,
            "ladder_every": 1,
            "loss_damping": 1.0,
            "threads": 8,
        },
        "execution": ("threads",),
        "label": None,
    },
    "cpu_prior_relay": {
        "device": "cpu",
        "knobs": {
            "priors": [1.0, 0.8, 1.2],
            "runs": 10,
            "iters": 20,
            "alpha_max": 0.9,
            "tau": 5.0,
            "consensus": 1,
            "loss_mode": "mask",
            "blend_alpha": 1.0,
            "ladder_every": 1,
            "loss_damping": 1.0,
            "threads": 8,
        },
        "execution": ("threads",),
        "label": None,
    },
    "cpu_quorum_relay": {
        "device": "cpu",
        "knobs": {
            "variants": [
                (1.0, 0.0),
                (0.8, 0.0),
                (1.2, 0.0),
                (1.0, 0.2),
                (0.8, 0.2),
                (1.2, 0.2),
            ],
            "runs": 40,
            "iters": 100,
            "alpha_max": 0.9,
            "tau": 5.0,
            "quorum": 3,
            "stop_nconv": 5,
            "relay_kind": "mem",
            "loss_mode": "mask",
            "blend_alpha": 1.0,
            "ladder_every": 1,
            "loss_damping": 1.0,
            "gamma0": 0.1,
            "gamma0_iters": 80,
            "gamma_center": 0.21,
            "gamma_width": 0.9,
            "mem_ladder": False,
            "threads": 8,
        },
        "execution": ("threads",),
        "label": None,
    },
    "cpu_single_sweep": {
        "device": "cpu",
        "knobs": {
            "variants": [
                ("gc1", 0.8, 1000, 0.3, 0.99),
                ("gc2", 0.6, 1000, 0.1, 0.9),
                ("gc3", 0.7, 500, 0.2, 0.99),
                ("gc5", 0.6, 200, 0.1, 0.8),
                ("gc6", 1.2, 500, 0.3, 0.9),
                ("gc7", 1.1, 1000, 0.2, 0.9),
                ("gc8", 1.5, 1000, 0.2, 0.9),
                ("gc9", 0.5, 200, 0.2, 0.9),
                ("gc10", 1.1, 500, 0.3, 0.8),
                ("gc11", 1.3, 500, 0.0, 0.99),
                ("gc12", 0.5, 1000, 0.1, 0.8),
                ("gc13", 0.5, 1000, 0.3, 0.95),
            ],
            "n_seeds": 10,
            "tau": 5.0,
            "consensus": 1,
            "loss_mode": "mask",
            "blend_alpha": 1.0,
            "ladder_every": 1,
            "loss_damping": 1.0,
            "threads": 8,
        },
        "execution": ("threads",),
        "label": None,
    },
    "cpu_relay_table": {
        "device": "cpu",
        "knobs": {
            "variants": [
                ("gc4", 1.0, 0.2, 40, 200, 0.99),
                ("rc_40r_500i", 1.0, 0.0, 40, 500, 0.99),
                ("rc_80r_500i", 1.0, 0.0, 80, 500, 0.99),
            ],
            "tau": 5.0,
            "quorum": 1,
            "quorum_distinct": False,
            "stop_nconv": 5,
            "loss_mode": "mask",
            "blend_alpha": 1.0,
            "ladder_every": 1,
            "loss_damping": 1.0,
            "threads": 8,
        },
        "execution": ("threads",),
        "label": None,
    },
    "ip": {
        "device": "cpu",
        "knobs": {
            "time_limit": 60.0,
            "threads": 4,
            "work_limit": None,
            "sessions": 2,
        },
        "execution": (),
        "label": "ip",
    },
}


#: the CPU stack's flat keys -> the strategies' defaults
FLAT_DEFAULTS: dict[str, Any] = {
    "phase0_variants": [
        ("std", 1.0, 0.0, 0),
        ("rnd", 1.0, 0.0, 1000000),
        ("opt", 0.8, 0.0, 100000),
        ("pes", 1.2, 0.0, 200000),
        ("thm", 1.0, 0.2, 300000),
    ],
    "phase0_iters": 100,
    "phase0_alpha_max": 0.99,
    "phase0_tau": 5.0,
    "phase0_consensus": 1,
    "phase1_priors": [1.0, 0.8, 1.2],
    "phase1_runs": 10,
    "phase1_iters": 20,
    "phase1_alpha_max": 0.9,
    "phase1_tau": 5.0,
    "phase1_consensus": 1,
    "phase2_runs": 40,
    "phase2_iters": 100,
    "phase2_alpha_max": 0.99,
    "phase2_tau": 5.0,
    "phase2_variants": [
        (1.0, 0.0),
        (0.8, 0.0),
        (1.2, 0.0),
        (1.0, 0.2),
        (0.8, 0.2),
        (1.2, 0.2),
    ],
    "phase3_tau": 5.0,
    "phase3_single_variants": [
        ("gc1", 0.8, 1000, 0.3, 0.99),
        ("gc2", 0.6, 1000, 0.1, 0.9),
        ("gc3", 0.7, 500, 0.2, 0.99),
        ("gc5", 0.6, 200, 0.1, 0.8),
        ("gc6", 1.2, 500, 0.3, 0.9),
        ("gc7", 1.1, 1000, 0.2, 0.9),
        ("gc8", 1.5, 1000, 0.2, 0.9),
        ("gc9", 0.5, 200, 0.2, 0.9),
        ("gc10", 1.1, 500, 0.3, 0.8),
        ("gc11", 1.3, 500, 0.0, 0.99),
        ("gc12", 0.5, 1000, 0.1, 0.8),
        ("gc13", 0.5, 1000, 0.3, 0.95),
    ],
    "phase3_n_seeds": 10,
    "phase3_consensus": 1,
    "phase3_relay": [("gc4", 1.0, 0.2, 40, 200, 0.99)],
    "phase4_quorum": 1,
    "phase4_quorum_distinct": False,
    "phase4_stop_nconv": 5,
    "phase2_quorum": 1,
    "phase2_stop_nconv": 5,
    "phase2_relay_kind": "remix",
    "phase2_gamma0": 0.1,
    "phase2_gamma0_iters": 80,
    "phase2_gamma_center": 0.21,
    "phase2_gamma_width": 0.9,
    "phase2_mem_ladder": False,
    "loss_mode": "mask",
    "blend_alpha": 1.0,
    "ladder_every": 1,
    "loss_damping": 1.0,
}


#: strategy -> {runner field: flat key}
FLAT_FIELDS = {
    "P0Sweep": {
        "variants": "phase0_variants",
        "iters": "phase0_iters",
        "alpha_max": "phase0_alpha_max",
        "tau": "phase0_tau",
        "consensus": "phase0_consensus",
    },
    "P1PriorRelay": {
        "priors": "phase1_priors",
        "runs": "phase1_runs",
        "iters": "phase1_iters",
        "alpha_max": "phase1_alpha_max",
        "tau": "phase1_tau",
        "consensus": "phase1_consensus",
    },
    "P2QuorumRelay": {
        "variants": "phase2_variants",
        "runs": "phase2_runs",
        "iters": "phase2_iters",
        "alpha_max": "phase2_alpha_max",
        "tau": "phase2_tau",
        "quorum": "phase2_quorum",
        "stop_nconv": "phase2_stop_nconv",
        "relay_kind": "phase2_relay_kind",
    },
    "P3SingleSweep": {
        "variants": "phase3_single_variants",
        "n_seeds": "phase3_n_seeds",
        "tau": "phase3_tau",
        "consensus": "phase3_consensus",
    },
    "P4RelayTable": {
        "variants": "phase3_relay",
        "tau": "phase3_tau",
        "quorum": "phase4_quorum",
        "quorum_distinct": "phase4_quorum_distinct",
        "stop_nconv": "phase4_stop_nconv",
    },
}


#: strategy -> its stage kind
CPU_KINDS = {
    "P0Sweep": "cpu_sweep",
    "P1PriorRelay": "cpu_prior_relay",
    "P2QuorumRelay": "cpu_quorum_relay",
    "P3SingleSweep": "cpu_single_sweep",
    "P4RelayTable": "cpu_relay_table",
}


#: flat CPU knobs that, over `FLAT_DEFAULTS`, reproduce the CPU kinds' defaults
#: (`KINDS`)
UPSTREAM_CPU_KNOBS: dict[str, Any] = {
    "phase2_quorum": 3,
    "phase2_stop_nconv": 5,
    "phase2_alpha_max": 0.9,
    "phase2_relay_kind": "mem",
    "phase2_gamma0": 0.1,
    "phase2_gamma0_iters": 80,
    "phase2_gamma_center": 0.21,
    "phase2_gamma_width": 0.9,
    "phase3_relay": [
        ("gc4", 1.0, 0.2, 40, 200, 0.99),
        ("rc_40r_500i", 1.0, 0.0, 40, 500, 0.99),
        ("rc_80r_500i", 1.0, 0.0, 80, 500, 0.99),
    ],
}


#: gpu_bp flat (tier-prefixed) knob -> its name
FLAT_BP_KNOBS = {
    "n_iters": "iters",
    "t1_k": "k",
    "t1_chunk_size": "chunk_size",
    "ladder_every": "ladder_every",
    "t1_algorithm": "algorithm",
    "t1_hybrid_sp_iters": "hybrid_sp_iters",
    "t1_alpha_max": "alpha_max",
    "t1_alpha_tau": "alpha_tau",
    "t1_offset": "offset",
    "t1_latch_every": "latch_every",
    "t1_check_order": "check_order",
    "t1_remove_frozen": "remove_frozen",
    "remove_frozen": "remove_frozen",
    "t1_cost_veto": "cost_veto",
    "t1_pauli_jitter": "pauli_jitter",
    "t1_jitter_seed": "jitter_seed",
    "t1_soft_merge": "soft_merge",
    "t1_stops": "stops",
    "t1_stop_piece": "stop_piece",
    "t1_graph_segment": "graph_segment",
    "t1_exit_every": "exit_every",
}


#: gpu_relay flat knob -> its name
FLAT_RELAY_KNOBS = {
    "t2_k": "k",
    "t2_gamma_center": "gamma_center",
    "t2_gamma_width": "gamma_width",
    "t2_leg_max_iter": "leg_max_iter",
    "t2_num_sets": "num_sets",
    "t2_quorum": "quorum",
    "t2_gamma0": "gamma0",
    "t2_gamma0_iters": "gamma0_iters",
    "t2_alpha": "alpha",
    "t2_alpha_const": "alpha_const",
    "t2_batch_size": "batch_size",
    "t2_chunk_size": "chunk_size",
    "ladder_every": "ladder_every",
    "t2_latch_every": "latch_every",
    "t2_remove_frozen": "remove_frozen",
    "remove_frozen": "remove_frozen",
    "t2_check_order": "check_order",
    "t2_reshuffle": "reshuffle",
    "t2_seed": "seed",
    "t2_consensus": "consensus",
    "t2_pass_check_perm": "pass_check_perm",
    "t2_pass_gamma_center": "pass_gamma_center",
    "t2_soft_merge": "soft_merge",
}


# Sparse stage specs -> a config.

_CPU = set(CPU_KINDS.values())
_MEM = ("gamma0", "gamma0_iters", "gamma_center", "gamma_width")


def _coerce(tp: Any, v: Any) -> Any:
    """
    `v` in the JSON form `config.from_json` reads as type `tp`: an int
    where a float is wanted becomes that float, tuples become lists.
    """
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if v is None:
        return None
    if origin in (types.UnionType, typing.Union):
        (inner,) = [a for a in args if a is not type(None)]
        return _coerce(inner, v)
    if tp is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return [_coerce(args[0], x) for x in v]
        return [_coerce(a, x) for a, x in zip(args, v, strict=True)]
    return v


def _label(spec: dict[str, Any]) -> str:
    label: str = (
        KINDS[spec["kind"]]["label"] or spec.get("label") or spec["name"].upper()
    )
    return label


def stage_json(
    spec: dict[str, Any], blend_alpha: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Fill sparse `spec` from its kind's defaults (`KINDS`), in the JSON form of
    a config.

    Args:
        spec: Sparse stage spec (module docstring).
        blend_alpha: The decoder's loss blend; a CPU stage's loss keys
            (`loss_mode`, `blend_alpha`) must agree with it.

    Returns:
        `(stage, execution)`: the config's stage and its execution block.

    Raises:
        ValueError: When `spec` names a knob its kind does not have, or a CPU
            stage's loss policy expects another blend than `blend_alpha`.

    """
    from alg_decoder.stages.registry import KINDS as LIVE

    kind = KINDS[spec["kind"]]
    unknown = set(spec.get("knobs") or {}) - set(kind["knobs"])
    if unknown:
        raise ValueError(f"a {spec['kind']} stage has no knobs {sorted(unknown)}")
    filled = {k: v for k, v in kind["knobs"].items() if v is not None}
    filled.update(spec.get("knobs") or {})
    if spec["kind"] in _CPU:
        # the CPU loss keys: "mask" at blend 0, else the ladder at the blend
        mode = filled.pop("loss_mode")
        cpu_blend = filled.pop("blend_alpha")
        expects = 0.0 if mode == "mask" else float(cpu_blend)
        if expects != float(blend_alpha):
            raise ValueError(
                f"stage {spec['name']}: its loss policy expects blend {expects}, "
                f"the decoder masks at {blend_alpha}"
            )
        if blend_alpha == 0:
            filled["ladder_every"] = filled["loss_damping"] = None
        if spec["kind"] == "cpu_quorum_relay" and filled["relay_kind"] != "mem":
            for k in _MEM:
                filled[k] = None
    if spec["kind"] == "gpu_bp" and float(filled["pauli_jitter"]) == 0.0:
        filled["jitter_seed"] = None
    live = LIVE[spec["kind"]]

    def block(cls: Any) -> dict[str, Any]:
        hints = typing.get_type_hints(cls)
        return {f.name: _coerce(hints[f.name], filled.get(f.name)) for f in fields(cls)}

    stage = {
        "kind": spec["kind"],
        "name": spec["name"],
        "label": _label(spec),
        "note": spec.get("note", ""),
        "knobs": block(live.knob_type),
    }
    return stage, block(live.execution_type)


def config_of(
    specs: list[dict[str, Any]],
    *,
    blend_alpha: float = 0.0,
    loss_model: dict[str, bool] | None = None,
    devices: str = "all",
    resident: str = "all",
) -> Config:
    """
    Build the decoder's config from sparse stage specs (module docstring).

    Args:
        specs: Sparse stage specs, in cascade order.
        blend_alpha: The decoder's loss blend.
        loss_model: Loss-model options set on top of the plain model (every
            option off); None keeps the plain model.
        devices: The execution block's `devices`.
        resident: The execution block's `resident`.

    Returns:
        The full `config.Config`.

    Raises:
        ValueError: As `stage_json`, or when the decoder's config refuses
            the result.

    """
    from alg_decoder import config

    stages: list[dict[str, Any]] = []
    execution: dict[str, dict[str, Any]] = {}
    for spec in specs:
        stage, ex = stage_json(spec, blend_alpha)
        stages.append(stage)
        execution[spec["name"]] = ex
    model = {"correlation_patches": False}
    model.update(loss_model or {})
    return config.from_json(
        {
            "decoder": {
                "stages": stages,
                "blend_alpha": float(blend_alpha),
                "loss_model": model,
            },
            "execution": {
                "devices": devices,
                "resident": resident,
                "stages": execution,
            },
        }
    )


def stage_of(
    spec: dict[str, Any], *, blend_alpha: float = 0.0
) -> tuple[StageConfig, Any]:
    """
    Build the config of sparse `spec` alone.

    Args:
        spec: Sparse stage spec.
        blend_alpha: The decoder's loss blend.

    Returns:
        `(StageConfig, execution)`: the stage and its kind's execution
        dataclass.

    """
    cfg = config_of([spec], blend_alpha=blend_alpha)
    s = cfg.decoder.stages[0]
    return s, cfg.execution.stages[s.name]


@overload
def tier_of(
    ctx: FactorGraph | DemContext,
    kind: Literal["gpu_bp"],
    knobs: dict[str, Any] | None = None,
    *,
    blend_alpha: float,
    **kw: Any,
) -> GpuBP: ...


@overload
def tier_of(
    ctx: FactorGraph | DemContext,
    kind: Literal["gpu_relay"],
    knobs: dict[str, Any] | None = None,
    *,
    blend_alpha: float,
    **kw: Any,
) -> GpuRelayBP: ...


@overload
def tier_of(
    ctx: FactorGraph | DemContext,
    kind: str,
    knobs: dict[str, Any] | None = None,
    *,
    blend_alpha: float,
    **kw: Any,
) -> GpuBP | GpuRelayBP: ...


def tier_of(
    ctx: FactorGraph | DemContext,
    kind: str,
    knobs: dict[str, Any] | None = None,
    *,
    blend_alpha: float,
    **kw: Any,
) -> GpuBP | GpuRelayBP:
    """
    Build a raw tier of `kind` through `stages.gpu.build_tier`, its absent
    knobs the kind's defaults.

    Args:
        ctx: The DEM the tier decodes: its factor graph, or its `DemContext`
            (under the default loss model).
        kind: "gpu_bp" (BP) or "gpu_relay" (relay BP).
        knobs: The knobs set; the rest take the kind's defaults.
        blend_alpha: The decoder's loss blend.
        **kw: Passed on to `build_tier`: `soft`, `pad_to`, `pad_small`.

    Returns:
        The tier: `GpuBP` for "gpu_bp", `GpuRelayBP` for "gpu_relay".

    """
    from alg_decoder.stages.gpu import build_tier

    spec = {"kind": kind, "name": "tier", "knobs": dict(knobs or {})}
    stage, execution = stage_of(spec, blend_alpha=blend_alpha)
    tier: GpuBP | GpuRelayBP = build_tier(
        ctx, stage.knobs, execution, blend_alpha=blend_alpha, **kw
    )
    return tier


def built_stage_of(
    ctx: FactorGraph | DemContext,
    spec: dict[str, Any],
    *,
    blend_alpha: float,
    place: Any = None,
) -> Any:
    """
    Build one stage through `stages.build.build_stage` from a sparse spec.

    Args:
        ctx: The DEM the stage decodes: its factor graph, or its
            `DemContext` (under the default loss model).
        spec: Sparse stage spec.
        blend_alpha: The decoder's loss blend.
        place: Where the stage sits in its cascade (`stages.kind.Place`);
            None: alone.

    Returns:
        The built stage, of the class its kind builds (a GPU, CPU or IP
        stage).

    """
    from alg_decoder.stages.build import build_stage

    stage, execution = stage_of(spec, blend_alpha=blend_alpha)
    return build_stage(ctx, stage, execution, blend_alpha=blend_alpha, place=place)


def _problem_model(
    problem: FactorGraph | DemContext | WindowPlan | None,
) -> dict[str, bool]:
    """
    The loss model `problem` was built under, which `decoder_of` and
    `stages_of` decode under: a window plan's, correlation patches for a
    factor graph that carries correlated pairs, else the default model.
    """
    from alg_decoder.loss.loss_model import LossModel

    if getattr(problem, "corr", None) is not None:  # a graph with patches
        return {"correlation_patches": True}
    model = LossModel.of(getattr(problem, "loss_model", None))
    as_dict: dict[str, bool] = model.as_dict()
    return as_dict


def decoder_of(
    problem: DemContext | WindowPlan,
    specs: list[dict[str, Any]],
    *,
    blend_alpha: float = 0.0,
    loss_model: dict[str, bool] | None = None,
    devices: Iterable[str] | None = None,
    cpu_threads: int | None = None,
    resident: str = "all",
) -> Decoder | PlanDecoder:
    """
    Build a decoder from sparse stage specs, under the problem's loss model:
    a `Decoder` on a whole DEM, a `problems.PlanDecoder` on a window plan.

    Args:
        problem: The whole DEM's `DemContext` or a window plan.
        specs: Sparse stage specs, in cascade order.
        blend_alpha: The decoder's loss blend.
        loss_model: The decoder's loss-model options; None: a window plan's,
            or the default model.
        devices: A set of one device; None: all.
        cpu_threads: Threads of every CPU stage; None keeps the specs'.
        resident: The execution block's `resident`.

    Returns:
        The decoder.

    """
    import sys
    from pathlib import Path

    from alg_decoder import config
    from alg_decoder.decoder import Decoder
    from alg_decoder.dem_tools.windows.plan import WindowPlan

    sys.path.insert(0, str(Path(__file__).resolve().parent / "alg_decoder"))
    from problems import PlanDecoder

    (device,) = devices if devices is not None else ("all",)
    cfg = config_of(
        specs,
        blend_alpha=blend_alpha,
        loss_model=_problem_model(problem) if loss_model is None else loss_model,
        devices=device,
        resident=resident,
    )
    cfg = config.with_execution(cfg, cpu_threads=cpu_threads)
    if isinstance(problem, WindowPlan):
        return PlanDecoder(problem, cfg)
    return Decoder(cfg, problem)


def stages_of(
    ctx: FactorGraph | DemContext,
    specs: list[dict[str, Any]],
    *,
    blend_alpha: float,
    devices: set[str] | None = None,
    cpu_threads: int | None = None,
    t1_chunk_scale: int = 1,
) -> list[Any]:
    """
    Build a cascade's stages from sparse specs, as `build_stages` builds them
    (`decoder.escalate` runs them).

    Args:
        ctx: The DEM the stages decode: its factor graph (correlation
            patches when it carries pairs), or its `DemContext` (the default
            loss model).
        specs: Sparse stage specs, in cascade order.
        blend_alpha: The decoder's loss blend.
        devices: Build only the stages on these devices; None: the config's.
        cpu_threads: Threads of every CPU stage; None keeps the specs'.
        t1_chunk_scale: Every `gpu_bp` stage's `chunk_scale`.

    Returns:
        The built stages in cascade order, each of the class its kind builds.

    """
    from alg_decoder import config
    from alg_decoder.stages.build import build_stages

    cfg = config_of(specs, blend_alpha=blend_alpha, loss_model=_problem_model(ctx))
    cfg = config.with_execution(cfg, cpu_threads=cpu_threads)
    stages: list[Any] = build_stages(
        ctx, cfg, devices=devices, t1_chunk_scale=t1_chunk_scale
    )
    return stages


def _flat_keys(cls_name: str) -> dict[str, str]:
    keys = {**FLAT_FIELDS[cls_name]}
    keys.update(
        {k: k for k in ("loss_mode", "blend_alpha", "ladder_every", "loss_damping")}
    )
    if cls_name == "P2QuorumRelay":
        keys.update(
            {
                k.removeprefix("phase2_"): k
                for k in (*("phase2_" + m for m in _MEM), "phase2_mem_ladder")
            }
        )
    return keys


def cpu_specs(
    flat: dict[str, Any] | None = None,
    *,
    blocks: Iterable[str] | None = None,
    names: list[str] | None = None,
    labels: list[str] | None = None,
    threads: int | None = None,
) -> list[dict[str, Any]]:
    """
    Translate the CPU stack's flat keys into one sparse stage spec per
    strategy.

    Args:
        flat: The CPU stack's flat keys (`FLAT_DEFAULTS`'s), the ones set.
        blocks: The strategies (`CPU_KINDS`'s keys) to build specs for, in
            order; None: all five.
        names: Each spec's stage name; None: `p<k>`.
        labels: Each spec's accept label; None: `bp_p<k>`.
        threads: Every spec's `threads` knob; None leaves it unset.

    Returns:
        The sparse stage specs, one per strategy.

    Raises:
        ValueError: When `flat` has a key the flat schema does not.

    """
    flat = dict(flat or {})
    unknown = set(flat) - set(FLAT_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown CPU knob keys: {sorted(unknown)}")
    order = list(CPU_KINDS)
    chosen = order if blocks is None else list(blocks)
    specs: list[dict[str, Any]] = []
    for i, cls in enumerate(chosen):
        k = order.index(cls)
        knobs: dict[str, Any] = {
            kn: flat[f] for kn, f in _flat_keys(cls).items() if f in flat
        }
        if threads is not None:
            knobs["threads"] = int(threads)
        spec: dict[str, Any] = {
            "kind": CPU_KINDS[cls],
            "name": names[i] if names else f"p{k}",
            "knobs": knobs,
        }
        label = labels[i] if labels else f"bp_p{k}"
        if label != spec["name"].upper():
            spec["label"] = label
        specs.append(spec)
    return specs


def cpu_loss_policy(blend_alpha: float) -> dict[str, Any]:
    """
    Give the CPU stages' flat loss keys for a decoder masking at
    `blend_alpha`.

    Args:
        blend_alpha: The decoder's loss blend.

    Returns:
        The ladder at the blend when it is positive, else nothing (the mask).

    """
    b = float(blend_alpha)
    return {"loss_mode": "ladder", "blend_alpha": b} if b > 0 else {}


def production(
    gpu_knobs: dict[str, Any] | None = None,
    cpu_knobs: dict[str, Any] | None = None,
    *,
    blend_alpha: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Give a cascade as sparse specs: T1, T2, then the five CPU strategies.

    Args:
        gpu_knobs: Flat GPU knobs (`FLAT_BP_KNOBS`' and
            `FLAT_RELAY_KNOBS`' keys, and `t3_n_workers`, the CPU stages'
            threads, default 8).
        cpu_knobs: The CPU stack's flat keys, over the loss policy of
            `blend_alpha`.
        blend_alpha: The decoder's loss blend.

    Returns:
        The sparse stage specs, in cascade order.

    """
    gpu_knobs = dict(gpu_knobs or {})
    threads = int(gpu_knobs.pop("t3_n_workers", 8))

    def tier(names: dict[str, str]) -> dict[str, Any]:
        return {names[k]: v for k, v in gpu_knobs.items() if k in names}

    return [
        {"kind": "gpu_bp", "name": "t1", "knobs": tier(FLAT_BP_KNOBS)},
        {"kind": "gpu_relay", "name": "t2", "knobs": tier(FLAT_RELAY_KNOBS)},
        *cpu_specs(
            {**cpu_loss_policy(blend_alpha), **(cpu_knobs or {})}, threads=threads
        ),
    ]


def cpu(
    cpu_knobs: dict[str, Any] | None = None, *, threads: int | None = None
) -> list[dict[str, Any]]:
    """
    Give the five CPU strategies as sparse specs.

    Args:
        cpu_knobs: The CPU stack's flat keys.
        threads: Every spec's `threads` knob; None leaves it unset.

    Returns:
        The sparse stage specs, in cascade order.

    """
    return cpu_specs(cpu_knobs, threads=threads)


# The flat CPU schema -> an engine.


def stack_of(
    flat: dict[str, Any] | None = None, *, blocks: Iterable[str] | None = None
) -> list[Any]:
    """
    Build the runners of `flat`: the strategies over the flat class defaults.

    Args:
        flat: The CPU stack's flat keys, over `FLAT_DEFAULTS`.
        blocks: The strategies to build (`FLAT_FIELDS`' keys); None: all.

    Returns:
        The strategies (`alg_decoder.cpu.strategies`), in stack order.

    Raises:
        ValueError: When `flat` has a key the flat schema does not, or sets
            `phase2_mem_ladder` without the mem relay.

    """
    from alg_decoder.cpu import strategies as S

    f = {**FLAT_DEFAULTS, **(flat or {})}
    unknown = set(f) - set(FLAT_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown CPU knob keys: {sorted(unknown)}")
    if f["phase2_mem_ladder"] and f["phase2_relay_kind"] != "mem":
        # the combined kernel exists on mem legs only
        raise ValueError("phase2_mem_ladder=True needs phase2_relay_kind='mem'")
    stack: list[Any] = []
    for cls_name, keys in FLAT_FIELDS.items():
        if blocks is not None and cls_name not in blocks:
            continue
        kw = {field: f[key] for field, key in keys.items()}
        cls = getattr(S, cls_name)
        if cls_name == "P4RelayTable":
            kw["variants"] = list(kw["variants"])
        if cls_name == "P2QuorumRelay":
            kw["mem"] = (
                S.MemRelay(
                    f["phase2_gamma0"],
                    f["phase2_gamma0_iters"],
                    f["phase2_gamma_center"],
                    f["phase2_gamma_width"],
                    bool(f["phase2_mem_ladder"]),
                )
                if kw["relay_kind"] == "mem"
                else None
            )
        stack.append(cls(**kw))
    return stack


def policy_of(flat: dict[str, Any] | None = None) -> LossPolicy:
    """
    Give the engine half of `flat` (its loss keys) as the engine's
    `LossPolicy`.

    Args:
        flat: The CPU stack's flat keys, over `FLAT_DEFAULTS`.

    Returns:
        The mask policy, or the ladder at the flat keys' blend, period and
        damping.

    """
    from alg_decoder.cpu.engine import LossPolicy

    f = {**FLAT_DEFAULTS, **(flat or {})}
    if f["loss_mode"] == "mask":
        return LossPolicy("mask", None, None, None)
    return LossPolicy(
        "ladder",
        float(f["blend_alpha"]),
        int(f["ladder_every"]),
        float(f["loss_damping"]),
    )


def engine(
    H: Any,
    priors: npt.NDArray[np.floating[Any]],
    flat: dict[str, Any] | None = None,
    *,
    blocks: Iterable[str] | None = None,
    stack: list[Any] | None = None,
    **kw: Any,
) -> CpuEngine:
    """
    Build a `CpuEngine` from the flat keys of the tests' stacks.

    Args:
        H: DEM check matrix (scipy sparse, `[n_det, n_mech]`).
        priors: Mechanism priors, float `[n_mech]`.
        flat: The CPU stack's flat keys, over `FLAT_DEFAULTS`.
        blocks: The strategies to build when `stack` is None; None: all.
        stack: The strategies; None builds them from `flat` (`stack_of`).
        **kw: Passed on to `CpuEngine` (`L`, `ladder_ctx`, ...).

    Returns:
        The engine.

    """
    from alg_decoder.cpu.bp import priors_to_llr
    from alg_decoder.cpu.engine import CpuEngine

    if stack is None:
        stack = stack_of(flat, blocks=blocks)
    eng = CpuEngine(H, policy=policy_of(flat), stack=stack, **kw)
    # the engine holds no priors: `cpu_batch.decode_batch` reads these as its
    # default per-shot channel LLRs
    eng.test_channel_llr = priors_to_llr(priors)  # type: ignore[attr-defined]
    return eng
