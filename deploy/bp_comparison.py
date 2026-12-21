r"""
`job=bp_comparison`: plain BP's correct and wrong accepts every few iterations, or
single-pass relay BP's at every leg's end (`job.decoder=relay`), as loss, ladder
and lossless BP, on one circuit and noise point of the gross [[144,12,12]] code.

Half the shots are sampled in each basis (basis i with seed `seed + i`), each
decoded on its own DEM; on Modal each basis runs in its own GPU container. The
noise point follows the paper's model: Pauli rate `dep` on every flip and
depolarizing channel, loss rate `loss` on every gate, a tenth of each at idle, and
half of two-qubit loss being pair loss. Loss BP decodes on the linear DEM (the
paper's prior-averaged DEM, `build.comparison_dem`) and ladder BP on the ladder
DEM (the loss-aware factor graph). Lossless BP is built on the ladder DEM but sees
no loss flags, so every loss mechanism stays frozen and it decodes on the Pauli
mechanisms alone (the loss-unaware DEM). BP's schedule is `job.layers`
(`schedule`). A run whose schedule, variants or correlation patches differ from the
defaults names them in its file (`file_name`), so counts of different settings
never mix.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from omegaconf import DictConfig, OmegaConf
from qec_atom.data import save_precomputed_dataset
from qec_atom.experiment import FullShotContext

from decoder_eval.cascade import FULL_SHOT
from decoder_eval.data import open_shots, read_shots, shot_targets
from deploy import build

__all__ = [
    "BASES",
    "CIRCUITS",
    "DECODERS",
    "VARIANTS",
    "check_order_of",
    "checkpoints",
    "data_config",
    "decode_basis",
    "dem_tag",
    "file_name",
    "layers_of",
    "loss_rates",
    "relay_settings",
    "result",
    "run_local",
    "schedule",
    "write",
]

log = logging.getLogger(__name__)

NAME = "bp_comparison"
CODE = "gross_144_12_12"
#: the code's short name in a DEM tag
CODE_TAG = "gross144"
ROUNDS = 12
BASES = ("X", "Z")

#: circuit name -> (QEC-Atom's `circuit_type`, `tele_period`, its name in a DEM tag)
CIRCUITS: dict[str, tuple[str, int | None, str]] = {
    # two-bit teleportation through a Bell pair of two spare codes, every 4th round
    "knill4": ("knill", 4, "knill4"),
    # one-bit teleportation through one spare code, every 4th round
    "onebit4": ("onebit", 4, "onebit4"),
    # the plain memory, no teleportation
    "memory": ("standard", None, "standard"),
}

#: each loss channel's rate as a multiple of `job.loss`: the paper's model, loss at
#: every gate and a tenth of it at idle
LOSS_RATIOS = {"p_loss_single": 1.0, "p_loss_two": 1.0, "p_loss_idle": 0.1}
#: the fraction of two-qubit loss that is pair loss
LOSS_TWO_CORR = 0.5

#: variant -> (loss blend, whether BP sees the loss flags, the DEM's loss model).
#: Lossless BP sees no flag, so every loss mechanism stays frozen and is dropped
#: (`remove_frozen`): it decodes on the Pauli DEM.
VARIANTS: dict[str, tuple[float, bool, str]] = {
    "loss": (0.0, True, "linear"),
    "ladder": (1.0, True, "ladder"),
    "lossless": (0.0, False, "ladder"),
}
#: the variants a run decodes and does not name in its file
DEFAULT_VARIANTS = ("loss", "ladder")

#: the default schedule's layers, which a run does not name in its file
DEFAULT_LAYERS = 224
#: the named schedules: one layer, one check per layer, or the colored cut
FLOODING = "flooding"
SERIAL = "serial"
COLORED = "colored"
#: the colored schedule's layers, as in the 24-layer cascade's colored cut
COLORED_LAYERS = 24


def colored_layers(sched: int | str) -> int | None:
    """
    Return a colored schedule's layers: `COLORED_LAYERS` for "colored", K for
    "colored{K}"; None for any other schedule.
    """
    if not isinstance(sched, str) or not sched.startswith(COLORED):
        return None
    rest = sched[len(COLORED) :]
    return COLORED_LAYERS if rest == "" else int(rest)


#: shots per decoder call: the BP kernels index `e * n_lanes` in int32, which caps
#: a width near 2300 lanes on a gross r12 DEM
BATCH = 1024
#: a seed gives the same shots only with the same sampler and process count
SAMPLER: dict[str, Any] = {"zero_meas_lost": True, "sampler_kind": "tableau"}
SAMPLER_WORKERS = 8
MODES = ("snapshot", "latched")
#: plain BP, or single-pass relay BP
BP, RELAY = "bp", "relay"
DECODERS = (BP, RELAY)
#: a relay configuration's keys: `build.RelaySettings`'s, and the variants it runs
RELAY_KEYS = frozenset(
    {f.name for f in dataclasses.fields(build.RelaySettings)} | {"variants"}
)


def loss_rates(loss: float) -> dict[str, float]:
    """
    Return each loss channel's rate at loss rate `loss` (`LOSS_RATIOS`).

    Rounded to 12 significant digits, so that 0.00125 * 0.1 reads 0.000125.

    Args:
        loss: The single-qubit and two-qubit gates' loss rate.

    Returns:
        `p_loss_single`, `p_loss_two` and `p_loss_idle`.

    """
    return {name: float(f"{loss * r:.12g}") for name, r in LOSS_RATIOS.items()}


def data_config(job: DictConfig, basis: str) -> DictConfig:
    """
    Return the `data` config of one basis of the job's circuit and noise point.

    Args:
        job: The `job` group.
        basis: "X" or "Z".

    Returns:
        `code`, `shape`, `params` and `noise`.

    Raises:
        ValueError: On an unknown circuit.

    """
    if job.circuit not in CIRCUITS:
        raise ValueError(
            f"job.circuit={job.circuit!r} is not one of {sorted(CIRCUITS)}"
        )
    circuit_type, tele_period, _ = CIRCUITS[job.circuit]
    dep = float(job.dep)
    noise = {
        "p_reset": dep,
        "p_meas": dep,
        "p_data_meas": dep,
        "p_dep_single": dep,
        "p_dep_two": dep,
        "p_dep_idle": dep / 10,
        "loss_two_corr": LOSS_TWO_CORR,
        **loss_rates(float(job.loss)),
    }
    params = {
        "memory_basis": basis,
        "num_rounds": ROUNDS,
        "circuit_type": circuit_type,
        "tele_period": tele_period,
    }
    return OmegaConf.create(
        {"code": CODE, "shape": FULL_SHOT, "params": params, "noise": noise}
    )


def dem_tag(job: DictConfig, basis: str) -> str:
    """Name the DEM of one basis by its circuit and noise point."""
    rates = loss_rates(float(job.loss))
    return (
        f"{CODE_TAG}_{basis.lower()}_r{ROUNDS:02d}_{CIRCUITS[job.circuit][2]}"
        f"_dep{float(job.dep):g}_ls{rates['p_loss_single']:g}"
        f"_l2{rates['p_loss_two']:g}_c{LOSS_TWO_CORR:g}_li{rates['p_loss_idle']:g}"
    )


def checkpoints(job: DictConfig) -> list[int]:
    """The iterations BP is read at: `check_every`, twice that, ..., `iters`."""
    return list(range(int(job.check_every), int(job.iters) + 1, int(job.check_every)))


def _variants(job: DictConfig) -> list[str]:
    """The job's variants, checked."""
    variants = [str(v) for v in job.variants]
    unknown = sorted(set(variants) - set(VARIANTS))
    if not variants or unknown:
        raise ValueError(
            f"job.variants={variants}: each must be one of {sorted(VARIANTS)}"
        )
    return variants


def schedule(job: DictConfig) -> int | str:
    """
    Return the job's checked BP schedule.

    One of `FLOODING` (one layer), `SERIAL` (one check per layer), `COLORED` (the
    `COLORED_LAYERS` classes of a balanced coloring), `colored{K}` (K classes;
    `colored24` is "colored") or a number of layers, which slices the detector
    order. `layers=1` is flooding.

    Raises:
        ValueError: On anything else, or a number of layers under one.

    """
    layers = job.layers
    if layers in (FLOODING, SERIAL, COLORED):
        return str(layers)
    if isinstance(layers, str) and layers.startswith(COLORED):
        k = layers[len(COLORED) :]
        if not k.isdigit() or int(k) < 2:
            raise ValueError(f"job.layers={layers!r}: colored{{K}} with K >= 2")
        return COLORED if int(k) == COLORED_LAYERS else f"{COLORED}{int(k)}"
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
        raise ValueError(
            f"job.layers={layers!r}: a number of layers of at least 1, "
            f"{FLOODING!r}, {SERIAL!r}, {COLORED!r} or 'colored{{K}}'"
        )
    return FLOODING if layers == 1 else int(layers)


def layers_of(job: DictConfig, n_checks: int) -> int:
    """
    Return the layers BP runs on a DEM of `n_checks` checks under the job's schedule.

    The decoder caps a number of layers at the checks.
    """
    sched = schedule(job)
    if sched == FLOODING:
        return 1
    if sched == SERIAL:
        return int(n_checks)
    colored = colored_layers(sched)
    if colored is not None:
        return colored
    return int(sched)


def check_order_of(job: DictConfig) -> int:
    """
    Return how the job's layers cut the checks: the coloring of seed 0 for a
    colored schedule, else the detector order (0).
    """
    if colored_layers(schedule(job)) is None:
        return 0
    return build.colored_order_code()


def _schedule_tag(job: DictConfig) -> str:
    """The schedule as the file names it: nothing for `DEFAULT_LAYERS`."""
    sched = schedule(job)
    if sched == DEFAULT_LAYERS:
        return ""
    return f"_{sched}" if isinstance(sched, str) else f"_layers{sched}"


def _seed(job: DictConfig, basis: str) -> int:
    """Basis i samples with `seed + i`."""
    return int(job.seed) + BASES.index(basis)


def _decoder(job: DictConfig) -> str:
    """The job's decoder, checked."""
    decoder = str(job.decoder)
    if decoder not in DECODERS:
        raise ValueError(f"job.decoder={decoder!r} is not one of {list(DECODERS)}")
    return decoder


def relay_settings(job: DictConfig) -> list[tuple[build.RelaySettings, list[str]]]:
    """
    Return the checked relay configurations of `job.relay`, each with its variants.

    A configuration without `variants` runs all of `job.variants`.

    Raises:
        ValueError: Duplicate names, unknown keys, legs that do not fill
            `job.iters`, or variants outside `job.variants`.

    """
    variants = _variants(job)
    out: list[tuple[build.RelaySettings, list[str]]] = []
    for raw in job.relay:
        spec = dict(OmegaConf.to_container(raw, resolve=True))  # type: ignore[arg-type]
        unknown = sorted(set(spec) - RELAY_KEYS)
        if unknown:
            raise ValueError(f"job.relay entry {spec}: unknown keys {unknown}")
        named = [str(v) for v in spec.pop("variants", None) or variants]
        if set(named) - set(variants):
            raise ValueError(
                f"job.relay {spec.get('name')}: variants {named} not all in "
                f"job.variants {variants}"
            )
        settings = build.RelaySettings(**spec)
        settings.legs(int(job.iters))  # refuses legs that do not fill the run
        out.append((settings, named))
    names = [s.name for s, _ in out]
    if not out or len(set(names)) != len(names):
        raise ValueError(
            f"job.relay: one or more configurations, unique names; {names}"
        )
    return out


def decode_basis(job: DictConfig, basis: str, work_dir: str | Path) -> dict[str, Any]:
    """
    Sample half the job's shots in one basis and decode them as every variant:
    plain BP, or every relay configuration (`job.decoder`).

    Args:
        job: The `job` group.
        basis: "X" or "Z".
        work_dir: Where the shots are sampled to (a fresh dataset per call).

    Returns:
        `bp`: per variant and mode (`snapshot`, `latched`), the `correct` and
        `wrong` accepts at each checkpoint; or `relay`: per configuration and
        variant, the same at the end of each leg, and with `job.per_shot`,
        `per_shot` (`_relay_counts`). Also `layers`, the layers run on this
        basis's DEM, and `seconds`, the wall time.

    """
    variants = _variants(job)
    decoder = _decoder(job)
    relays = relay_settings(job) if decoder == RELAY else []
    context = build.context(data_config(job, basis))
    assert isinstance(context, FullShotContext)
    layers = layers_of(job, context.circuit.num_detectors)
    check_order = check_order_of(job)
    patches = bool(job.correlation_patches)
    shots = int(job.shots) // len(BASES)
    t0 = time.time()
    path = save_precomputed_dataset(
        context.circuit,
        f"{dem_tag(job, basis)}_seed{_seed(job, basis)}",
        shots,
        Path(work_dir),
        seed=_seed(job, basis),
        num_workers=SAMPLER_WORKERS,
        **SAMPLER,
    )
    log.info("[%s] sampled %d shots in %.0f s", basis, shots, time.time() - t0)
    dataset = open_shots(path, context)
    # one factor graph per (blend, loss model): each variant has its own
    graphs: dict[tuple[float, str], Any] = {}

    def graph(variant: str) -> Any:
        blend, _, model = VARIANTS[variant]
        if (blend, model) not in graphs:
            graphs[blend, model] = build.comparison_graph(
                context, blend=blend, correlation_patches=patches, model=model
            )
        return graphs[blend, model]

    try:
        if decoder == BP:
            counts = {
                v: _bp_counts(job, context, dataset, v, layers, check_order, graph)
                for v in variants
            }
            out: dict[str, Any] = {"bp": counts}
        else:
            relay: dict[str, dict[str, Any]] = {}
            per_shot: dict[str, dict[str, Any]] = {}
            for settings, named in relays:
                relay[settings.name], per_shot[settings.name] = {}, {}
                for v in named:
                    t_run = time.time()
                    tally, shot = _relay_counts(
                        job, context, dataset, v, settings, layers, check_order, graph
                    )
                    relay[settings.name][v] = tally
                    per_shot[settings.name][v] = shot
                    log.info(
                        "[%s] relay %s %s decoded in %.0f s",
                        basis, settings.name, v, time.time() - t_run,
                    )  # fmt: skip
            out = {"relay": relay}
            if bool(job.per_shot):
                out["per_shot"] = per_shot
    finally:
        dataset.close()
    return {**out, "layers": layers, "seconds": time.time() - t0}


def _bp_counts(
    job: DictConfig,
    context: FullShotContext,
    dataset: Any,
    variant: str,
    layers: int,
    check_order: int,
    graph: Any,
) -> dict[str, dict[str, list[int]]]:
    """Plain BP's correct and wrong accepts per mode at every checkpoint."""
    blend, sees_loss, _ = VARIANTS[variant]
    expected = checkpoints(job)
    t_variant = time.time()
    bp = build.CheckpointBP(
        context,
        blend=blend,
        iters=int(job.iters),
        check_every=int(job.check_every),
        layers=layers,
        check_order=check_order,
        correlation_patches=bool(job.correlation_patches),
        graph=graph(variant),
    )
    tally = {
        mode: {"correct": [0] * len(expected), "wrong": [0] * len(expected)}
        for mode in MODES
    }
    for start in range(0, len(dataset), BATCH):
        ids = range(start, min(start + BATCH, len(dataset)))
        det_values, meas_lost, true_obs = _batch(dataset, ids, sees_loss)
        read = bp.run(det_values, meas_lost)
        if [c["iters"] for c in read] != expected:
            raise RuntimeError(
                f"BP read at {[c['iters'] for c in read]}, not {expected}"
            )
        for k, checkpoint in enumerate(read):
            for mode in MODES:
                accepted = np.asarray(checkpoint[f"{mode}_converged"])
                right = np.all(
                    np.asarray(checkpoint[f"{mode}_obs"]) == true_obs, axis=1
                )
                tally[mode]["correct"][k] += int(np.sum(accepted & right))
                tally[mode]["wrong"][k] += int(np.sum(accepted & ~right))
    bp.close()
    log.info("%s decoded in %.0f s", variant, time.time() - t_variant)
    return tally


def _relay_counts(
    job: DictConfig,
    context: FullShotContext,
    dataset: Any,
    variant: str,
    settings: build.RelaySettings,
    layers: int,
    check_order: int,
    graph: Any,
) -> tuple[dict[str, list[int]], dict[str, npt.NDArray[Any]]]:
    """
    Decode one relay configuration as vanilla relay BP.

    Returns the correct and wrong outputs at the end of every leg
    (`build.vanilla_pick`; a shot with no converged leg has no output), and per
    shot its first `quorum` converged legs: `conv_iter`, `conv_weight`,
    `conv_wrong`.
    """
    blend, sees_loss, _ = VARIANTS[variant]
    ends = settings.checkpoints(int(job.iters))
    relay = build.CheckpointRelay(
        context,
        blend=blend,
        iters=int(job.iters),
        settings=settings,
        layers=layers,
        check_order=check_order,
        correlation_patches=bool(job.correlation_patches),
        layer_shuffle=int(job.relay_layer_shuffle),
        seed=int(job.relay_seed),
        batch_size=BATCH,
        graph=graph(variant),
    )
    q = int(settings.quorum)
    conv_iter = np.full((len(dataset), q), -1, dtype=np.int32)
    conv_weight = np.full((len(dataset), q), np.inf, dtype=np.float32)
    conv_wrong = np.zeros((len(dataset), q), dtype=bool)
    for start in range(0, len(dataset), BATCH):
        ids = range(start, min(start + BATCH, len(dataset)))
        det_values, meas_lost, true_obs = _batch(dataset, ids, sees_loss)
        read = relay.run(det_values, meas_lost)
        rows = slice(start, start + len(ids))
        conv_iter[rows] = read["conv_iter"]
        conv_weight[rows] = read["conv_weight"]
        conv_wrong[rows] = np.any(read["conv_obs"] != true_obs[:, None, :], axis=2)
    relay.close()
    conv_wrong &= conv_iter >= 0
    tally: dict[str, list[int]] = {"correct": [], "wrong": []}
    shots = np.arange(len(dataset))
    for end in ends:
        pick = build.vanilla_pick(conv_iter, conv_weight, end)
        out = pick >= 0
        wrong = out & conv_wrong[shots, np.maximum(pick, 0)]
        tally["correct"].append(int(np.sum(out & ~wrong)))
        tally["wrong"].append(int(np.sum(wrong)))
    return tally, {
        "conv_iter": conv_iter,
        "conv_weight": conv_weight,
        "conv_wrong": conv_wrong,
    }


def _batch(
    dataset: Any, ids: range, sees_loss: bool
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """A batch's detector values, the loss flags the decoder sees, its observables."""
    inputs = read_shots(dataset, ids)
    det_values = np.asarray(inputs.det_values, dtype=np.uint8)
    meas_lost = np.asarray(inputs.meas_lost, dtype=bool)
    if not sees_loss:
        meas_lost = np.zeros_like(meas_lost)
    true_obs = np.asarray(shot_targets(dataset, ids), dtype=bool)
    return det_values, meas_lost, true_obs


def result(
    cfg: DictConfig,
    per_basis: Mapping[str, Mapping[str, Any]],
    git: Mapping[str, object],
    gpu: str,
) -> dict[str, Any]:
    """
    Assemble the run's JSON: settings, and per variant and basis the counts.

    Counts go under `bp` for plain BP and under `relay` per configuration.

    Args:
        cfg: The composed config.
        per_basis: `decode_basis`'s return, per basis.
        git: The git record of the code that ran (`jobs.read_git`).
        gpu: The GPU the bases were decoded on.

    Returns:
        The JSON object.

    """
    job = cfg.job
    variants = _variants(job)
    decoder = _decoder(job)
    noise = data_config(job, BASES[0]).noise
    schedule_settings = {
        "layers": schedule(job),
        "layers_per_basis": {b: int(per_basis[b]["layers"]) for b in BASES},
        "check_order": check_order_of(job),
    }
    out: dict[str, Any] = {
        "circuit": str(job.circuit),
        "gpu": gpu,
        "code": CODE,
        "rounds": ROUNDS,
        "noise": {
            "dep": float(job.dep),
            "loss": float(job.loss),
            "p_loss_single": noise.p_loss_single,
            "p_loss_two": noise.p_loss_two,
            "p_loss_idle": noise.p_loss_idle,
            "loss_two_corr": LOSS_TWO_CORR,
        },
        "dems": {b: dem_tag(job, b) for b in BASES},
        "shots": {b: int(job.shots) // len(BASES) for b in BASES},
        "seeds": {b: _seed(job, b) for b in BASES},
    }
    variant_settings = {
        name: {
            "blend": VARIANTS[name][0],
            "loss_flags": VARIANTS[name][1],
            "model": VARIANTS[name][2],
        }
        for name in variants
    }
    # the patches act on ladder BP only
    loss_model = {"correlation_patches": bool(job.correlation_patches)}
    if decoder == BP:
        out["decoders"] = {
            "bp": {
                "algorithm": "min_sum",
                "alpha": 1.0,
                "iterations": int(job.iters),
                "check_every": int(job.check_every),
                "remove_frozen": True,
                **schedule_settings,
            },
            "variants": variant_settings,
            "loss_model": loss_model,
        }
        out["bp"] = {
            "iterations": checkpoints(job),
            **{v: {b: per_basis[b]["bp"][v] for b in BASES} for v in variants},
        }
    else:
        relays = relay_settings(job)
        colored = colored_layers(schedule(job)) is not None
        out["decoders"] = {
            "relay": {
                "algorithm": "min_sum",
                "alpha": 1.0,
                "passes": 1,
                "iterations": int(job.iters),
                "latch_every": 1,
                "selection": "vanilla",
                "remove_frozen": True,
                "seed": int(job.relay_seed),
                "layer_shuffle": int(job.relay_layer_shuffle) if colored else 0,
                **schedule_settings,
                "configs": {
                    s.name: {
                        **{
                            k: v
                            for k, v in dataclasses.asdict(s).items()
                            if k != "name"
                        },
                        "legs": s.legs(int(job.iters)),
                        "variants": named,
                    }
                    for s, named in relays
                },
            },
            "variants": variant_settings,
            "loss_model": loss_model,
        }
        out["relay"] = {
            s.name: {
                "iterations": s.checkpoints(int(job.iters)),
                **{
                    v: {b: per_basis[b]["relay"][s.name][v] for b in BASES}
                    for v in named
                },
            }
            for s, named in relays
        }
    out["container_seconds"] = {b: per_basis[b]["seconds"] for b in BASES}
    out["git"] = dict(git)
    return out


def file_name(job: DictConfig) -> str:
    """
    Name the run's JSON file.

    `{circuit}_dep{dep}_loss{loss}_{iters}iters_{decoder}[_{schedule}][_{variants}]
    [_patches][_{tag}]_{shots}shots.json`, with the schedule and variants named only
    when they are not the defaults.
    """
    variants = _variants(job)
    named = "" if tuple(variants) == DEFAULT_VARIANTS else "_" + "+".join(variants)
    patches = "_patches" if bool(job.correlation_patches) else ""
    tag = f"_{job.tag}" if str(job.tag or "") else ""
    return (
        f"{job.circuit}_dep{float(job.dep):g}_loss{float(job.loss):g}_{int(job.iters)}"
        f"iters_{_decoder(job)}{_schedule_tag(job)}{named}{patches}{tag}"
        f"_{int(job.shots)}shots.json"
    )


def per_shot_arrays(
    per_basis: Mapping[str, Mapping[str, Any]],
) -> dict[str, npt.NDArray[Any]]:
    """
    Collect a relay run's per-shot results as `.npz` arrays.

    Keys are `{config}/{variant}/{basis}/conv_iter` (int32 `[shots, quorum]`, the
    iteration each of the first `quorum` converged legs ended at, -1 padded),
    `.../conv_weight` (float32, inf padded) and `.../conv_wrong` (bool). Shots are
    in dataset order, so configurations pair shot by shot.
    """
    arrays: dict[str, npt.NDArray[Any]] = {}
    for basis, out in per_basis.items():
        for config, by_variant in out.get("per_shot", {}).items():
            for variant, shot in by_variant.items():
                for key, values in shot.items():
                    arrays[f"{config}/{variant}/{basis}/{key}"] = np.asarray(values)
    return arrays


def write(
    cfg: DictConfig,
    per_basis: Mapping[str, Mapping[str, Any]],
    git: Mapping[str, object],
    gpu: str,
    run_dir: str | Path,
) -> Path:
    """
    Write the run's JSON to `job.out_dir` and a copy into the run directory.

    With `job.per_shot`, `per_shot_arrays` goes beside each as `<stem>_shots.npz`.

    Returns:
        The file in `job.out_dir`.

    """
    text = json.dumps(result(cfg, per_basis, git, gpu), indent=2) + "\n"
    out = Path(cfg.job.out_dir) / file_name(cfg.job)
    arrays = per_shot_arrays(per_basis)
    for path in (out, Path(run_dir) / out.name):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if arrays:
            np.savez_compressed(path.with_name(path.stem + "_shots.npz"), **arrays)  # type: ignore[arg-type]  # **arrays against numpy's typed keywords
    log.info("wrote %s", out)
    return out


def run_local(cfg: DictConfig, run_dir: str | Path) -> Path:
    """
    Decode both bases here, one after the other, on this host's GPU.

    Returns:
        The file written to `job.out_dir`.

    """
    from deploy import jobs

    work_dir = Path(run_dir) / "shots"
    per_basis = {b: decode_basis(cfg.job, b, work_dir) for b in BASES}
    gpus = build.hardware()["gpus"]
    gpu = ", ".join(map(str, gpus)) if isinstance(gpus, list) and gpus else "none"
    git = {**jobs.read_git(build.REPO_ROOT), "source": "checkout"}
    return write(cfg, per_basis, git, gpu, run_dir)
