"""
Contexts, decoders and cascades from a composed config.

The one module that imports both decoder packages. A cascade config lists entries,
each a `_target_` builder of this module that returns `list[Entry]`:

    alg_stages   one entry per (stage, window kind) of a named alg config
    alg_block    one entry that runs several alg stages as one alg cascade
    ml_stage     one ML entry; its acceptance margin defaults by its position

An alg entry gets several launch widths (`launch_widths`), since an alg GPU stage's
decode time grows with the width and its bits do not depend on it; an ML entry keeps
one. `cascade` calls the builders in order with a `Frame`; each gives window
decoders for a `WindowContext` and full-shot decoders for a `FullShotContext`.
`CheckpointBP` and `CheckpointRelay` serve `job=bp_comparison`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import logging
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from qec_atom.codes import CSSCode
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import (
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    WindowContext,
    build_full_shot_context,
    build_window_context,
)

from decoder_eval.cascade import ALL_KINDS, FULL_SHOT, Entry, check_cascade
from decoder_eval.pool import DeviceBudget

if TYPE_CHECKING:
    from alg_decoder.config import Config

__all__ = [
    "AUTO",
    "CheckpointBP",
    "INTERMEDIATE_MARGIN",
    "Frame",
    "alg_block",
    "alg_stages",
    "cascade",
    "code_file",
    "context",
    "decoder_provenance",
    "device_budget",
    "framework_memory_probe",
    "hardware",
    "versions",
    "launch_widths",
    "ml_stage",
]

log = logging.getLogger(__name__)

#: the repository root when this file is in a checkout (it holds `pyproject.toml`)
_CHECKOUT = Path(__file__).resolve().parents[1]
_IN_CHECKOUT = (_CHECKOUT / "pyproject.toml").is_file()
#: the root of `checkpoints/`, `QEC-Atom/` and the git record: the checkout, or for
#: an installed package the directory the command runs from
REPO_ROOT = _CHECKOUT if _IN_CHECKOUT else Path.cwd()
CODES_DIR = REPO_ROOT / "QEC-Atom" / "data" / "codes"
ML_CONFIG_DIR = REPO_ROOT / "src" / "ml_decoder" / "configs"
#: distributions whose version can change a sampled shot or a decoded bit; a run
#: records each installed version (`versions`)
VERSIONED = (
    "numpy",
    "scipy",
    "stim",
    "torch",
    "cupy-cuda12x",
    "lmdb",
    "gurobipy",
)
STREAM = "stream"
#: the acceptance margin of an ML entry that a later entry backs up
INTERMEDIATE_MARGIN = 0.05
if not _IN_CHECKOUT:
    # an installed package holds the ML configs beside `deploy`, not under `src/`
    ML_CONFIG_DIR = Path(__file__).resolve().parent.parent / "ml_decoder" / "configs"
#: `accept_margin` left to the entry's position
AUTO: Final = "auto"
#: the ML config fields that hold repository-relative paths
ML_PATH_FIELDS = ("checkpoint", "code_path", "readout_gauge_fixing")
DEFAULT_BUDGET_FRACTION = 0.85
GIB = 2**30
MIB = 2**20
_HASH_CHUNK = 2**24
#: the narrowest launch width of an `alg_stages` entry
ALG_MIN_WIDTH = 16

#: every window kind, by name
ALL_KIND_NAMES = tuple(k.value for k in WindowKind)

Context = FullShotContext | WindowContext
Margin = float | None | Literal["auto"]


@dataclasses.dataclass(frozen=True)
class Frame:
    """
    Where an entry sits in its cascade, handed to every builder by `cascade`.

    Attributes:
        context: The experiment the cascade decodes.
        commit_units: The cascade's committed body units per window; None for full
            shots.
        buffer_units: The cascade's buffer units per window; None for full shots.
        later_kinds: The kinds the entries after this one decode (`"full_shot"`
            for each later entry of a full-shot cascade).

    """

    context: Context
    commit_units: int | None
    buffer_units: int | None
    later_kinds: frozenset[str]

    @property
    def is_stream(self) -> bool:
        """Whether the cascade decodes windows of streams."""
        return isinstance(self.context, WindowContext)


def code_file(code: str) -> Path:
    """
    Resolve `code`, a name in QEC-Atom's `data/codes` or a `.npz` path, to a file.
    """
    if code.endswith(".npz") or os.sep in code:
        return Path(code)
    return CODES_DIR / f"{code}.npz"


def context(data: DictConfig) -> Context:
    """
    Build the QEC-Atom context of a `data` config.

    Args:
        data: The `data` group (`code`, `params`, `noise`, `shape`).

    Returns:
        A `WindowContext` for `shape: stream`, a `FullShotContext` for
        `shape: full_shot`.

    Raises:
        ValueError: On another shape.

    """
    if data.shape not in (STREAM, FULL_SHOT):
        raise ValueError(f"data shape {data.shape!r} is not {STREAM} or {FULL_SHOT}")
    code = CSSCode.load(code_file(str(data.code)))
    params = MemoryCircuitParams(**OmegaConf.to_container(data.params))  # type: ignore[arg-type]
    noise = AtomicNoiseParams(**OmegaConf.to_container(data.noise))  # type: ignore[arg-type]
    if data.shape == STREAM:
        return build_window_context(code, params, noise)
    return build_full_shot_context(code, params, noise)


def _stage_names(config: object, stages: Sequence[str] | str) -> list[str]:
    """The stage names `stages` picks of an alg config, in the config's order."""
    have = [s.name for s in config.decoder.stages]  # type: ignore[attr-defined]
    if stages == "all":
        return have
    missing = [s for s in stages if s not in have]
    if missing:
        raise ValueError(f"no stages {missing} in the alg config; it has {have}")
    return list(stages)


def _alg_decoder(config: Config, kinds: tuple[WindowKind, ...], frame: Frame) -> object:
    """An alg decoder of `config` for the frame's shape."""
    context = frame.context
    if not isinstance(context, WindowContext):
        from alg_decoder.full_shot import AlgFullShotDecoder

        return AlgFullShotDecoder(config, context)
    from alg_decoder.window import AlgWindowDecoder, WindowConfig

    commit_units, buffer_units = frame.commit_units, frame.buffer_units
    if commit_units is None or buffer_units is None:
        raise TypeError(
            f"a stream cascade needs commit and buffer units, got "
            f"{commit_units} and {buffer_units}"
        )
    window = WindowConfig(
        cascade=config,
        commit_units=commit_units,
        buffer_units=buffer_units,
        kinds=kinds,
    )
    return AlgWindowDecoder(window, context)


def launch_widths(batch_size: int, min_width: int) -> tuple[int, ...]:
    """
    Return the widths `min_width * 2**k` below `batch_size`, then `batch_size`.

    Args:
        batch_size: The widest width.
        min_width: The narrowest width; at or above `batch_size`, the one width
            is `batch_size`.

    Returns:
        The widths, ascending, e.g. 256 at 16 gives `(16, 32, 64, 128, 256)`.

    Raises:
        ValueError: On a `min_width` below 1.

    """
    if min_width < 1:
        raise ValueError(f"min_width {min_width} is below 1")
    widths = []
    width = min_width
    while width < batch_size:
        widths.append(width)
        width *= 2
    return (*widths, batch_size)


def _kinds(kinds: Sequence[str]) -> tuple[WindowKind, ...]:
    return tuple(WindowKind(k) for k in kinds)


def alg_stages(
    config: str,
    stages: Sequence[str] | str,
    batch_size: int,
    kinds: Sequence[str] = ALL_KIND_NAMES,
    late_batch_size: int = 32,
    late_from: int = 10,
    min_width: int = ALG_MIN_WIDTH,
    *,
    frame: Frame,
) -> list[Entry]:
    """
    Build one entry per (stage, kind) of a named alg config, each its own decoder.

    Args:
        config: The alg config's name (`src/alg_decoder/configs/<name>.json`).
        stages: Stage names, or `all` for every stage in the config's order.
        batch_size: The entries' batch size, their widest launch width.
        kinds: The window kinds, all by default; one entry each (ignored for
            full shots).
        late_batch_size: The width of a stage at position `late_from` or later in
            the named config.
        late_from: The first 0-based position of the late width.
        min_width: The narrowest launch width (`launch_widths`).
        frame: Supplied by `cascade`.

    Returns:
        Entries `<stage>@<kind>` (full shots: `<stage>`), stage by stage.

    Raises:
        ValueError: On a stage the config does not hold.

    """
    from alg_decoder.config import cut, named

    cfg = named(config)
    names = _stage_names(cfg, stages)
    position = {n: i for i, n in enumerate(_stage_names(cfg, "all"))}
    entries: list[Entry] = []
    for stage in names:
        one = cut(cfg, [stage])
        width = late_batch_size if position[stage] >= late_from else batch_size
        widths = launch_widths(width, min_width)
        if not frame.is_stream:
            decoder = _alg_decoder(one, (), frame)
            entries.append(Entry(stage, decoder, width, ALL_KINDS, widths))  # type: ignore[arg-type]
            continue
        for kind in _kinds(kinds):
            decoder = _alg_decoder(one, (kind,), frame)
            entries.append(
                Entry(f"{stage}@{kind}", decoder, width, frozenset({kind}), widths)  # type: ignore[arg-type]
            )
    return entries


def alg_block(
    config: str,
    stages: Sequence[str] | str,
    batch_size: int,
    kinds: Sequence[str],
    name: str,
    min_width: int = 1,
    *,
    frame: Frame,
) -> list[Entry]:
    """
    Build one entry whose decoder runs `stages` as one alg cascade on `kinds`.

    Args:
        config: The alg config's name.
        stages: Stage names, or `all`.
        batch_size: The entry's batch size, its widest launch width.
        kinds: The window kinds the entry decodes (ignored for full shots).
        name: The entry's name.
        min_width: The narrowest launch width (`launch_widths`).
        frame: Supplied by `cascade`.

    Returns:
        The one entry.

    Raises:
        ValueError: On a stage the config does not hold.

    """
    from alg_decoder.config import cut, named

    cfg = named(config)
    block = cut(cfg, _stage_names(cfg, stages))
    chosen = _kinds(kinds)
    decoder = _alg_decoder(block, chosen, frame)
    entry_kinds = frozenset(chosen) if frame.is_stream else ALL_KINDS
    widths = launch_widths(batch_size, min_width)
    return [Entry(name, decoder, batch_size, entry_kinds, widths)]  # type: ignore[arg-type]


def _rooted(path: str | None) -> str | None:
    """A repository-relative path made absolute; None and absolute paths unchanged."""
    if path is None or Path(path).is_absolute():
        return path
    return str(REPO_ROOT / path)


def _margin(margin: Margin, kinds: frozenset[str], frame: Frame) -> float | None:
    """`margin`, or by position: intermediate when a later entry decodes a kind."""
    if margin != AUTO:
        return margin
    return INTERMEDIATE_MARGIN if kinds & frame.later_kinds else None


def ml_stage(
    config: str,
    batch_size: int,
    kinds: Sequence[str] = (WindowKind.BODY.value,),
    accept_margin: Margin = AUTO,
    runtime: Mapping[str, object] | None = None,
    name: str = "ml",
    *,
    frame: Frame,
) -> list[Entry]:
    """
    Build one ML entry: a window decoder on streams, a full-shot one on full shots.

    A config with `joint_model` gives the joint window decoder. The entry has one
    launch width, `batch_size`: the compiled decode's bits may differ between widths.
    Relative paths in the config are made absolute against `REPO_ROOT`.

    Args:
        config: The ML config's name (`src/ml_decoder/configs/<name>.json`).
        batch_size: The entry's width.
        kinds: The window kinds (the ML window decoder decodes BODY only).
        accept_margin: The margin on the observable logits; `auto` takes
            `INTERMEDIATE_MARGIN` when a later entry decodes one of `kinds` and
            None (accept every row) when none does. A number or null wins.
        runtime: Fields of the config's `runtime` to replace, e.g. `compile_mode`.
        name: The entry's name.
        frame: Supplied by `cascade`.

    Returns:
        The one entry.

    Raises:
        ValueError: A window config's commit or buffer units are not the cascade's.

    """
    from ml_decoder.config import FullShotConfig, JointWindowConfig, WindowConfig

    cls: type[FullShotConfig | JointWindowConfig | WindowConfig] = FullShotConfig
    if frame.is_stream:
        cls = JointWindowConfig if "joint_model" in _ml_json(config) else WindowConfig
    loaded = cls.from_json(ML_CONFIG_DIR / f"{config}.json")
    chosen = frozenset(kinds) if frame.is_stream else frozenset({FULL_SHOT})
    paths = {
        f: _rooted(getattr(loaded, f)) for f in ML_PATH_FIELDS if hasattr(loaded, f)
    }
    built = dataclasses.replace(
        loaded,
        accept_margin=_margin(accept_margin, chosen, frame),
        # field names from the Hydra config, known only at run time
        runtime=dataclasses.replace(loaded.runtime, **(runtime or {})),  # type: ignore[arg-type]
        **paths,  # type: ignore[arg-type]
    )
    if not frame.is_stream:
        from ml_decoder.full_shot import MLFullShotDecoder

        return [Entry(name, MLFullShotDecoder(built, frame.context), batch_size)]  # type: ignore[arg-type]
    units = (built.commit_units, built.buffer_units)  # type: ignore[union-attr]
    if units != (frame.commit_units, frame.buffer_units):
        raise ValueError(
            f"{config} has commit and buffer units {units}, the cascade "
            f"{(frame.commit_units, frame.buffer_units)}"
        )
    from ml_decoder.window import MLWindowDecoder

    decoder = MLWindowDecoder(built, frame.context)  # type: ignore[arg-type]
    return [Entry(name, decoder, batch_size, frozenset(_kinds(kinds)))]


def _spec_kinds(spec: DictConfig, is_stream: bool) -> frozenset[str]:
    """The kinds an entry spec decodes, before it is built."""
    if not is_stream:
        return frozenset({FULL_SHOT})
    default = (
        [WindowKind.BODY.value]
        if spec._target_.endswith(".ml_stage")
        else list(WindowKind)
    )
    return frozenset(str(k) for k in spec.get("kinds", default))


def cascade(cfg: DictConfig, context: Context) -> list[Entry]:
    """
    Build a cascade's entries in order and check them.

    Args:
        cfg: The composed config (`cascade`, `data`).
        context: The context of `cfg.data`.

    Returns:
        The entries, in cascade order.

    Raises:
        ValueError: The cascade's shape is not the data's, or `check_cascade` fails.

    """
    spec = cfg.cascade
    if spec.shape != cfg.data.shape:
        raise ValueError(
            f"a {spec.shape} cascade on {cfg.data.shape} data: shape differs"
        )
    is_stream = isinstance(context, WindowContext)
    kinds = [_spec_kinds(e, is_stream) for e in spec.entries]
    entries: list[Entry] = []
    for i, entry_spec in enumerate(spec.entries):
        frame = Frame(
            context,
            spec.get("commit_units"),
            spec.get("buffer_units"),
            frozenset().union(*kinds[i + 1 :]),
        )
        # a partial, because Hydra would read the frame dataclass as a config
        builder = instantiate(entry_spec, _partial_=True, _convert_="all")
        entries += builder(frame=frame)
    check_cascade(entries, ALL_KINDS if is_stream else frozenset())
    return entries


def device_budget(cfg: DictConfig) -> DeviceBudget | None:
    """
    Return the device byte budget of `cfg.device`, or None when off or without GPU.

    `used_bytes` counts only this process (torch's reserved memory plus cupy's
    pool), so a shared card does not force reloads; an out-of-memory error from
    torch or cupy still makes the pool unload a decoder and retry. The limit is
    `budget_gb` GiB, else `budget_fraction` of the device's total.

    Args:
        cfg: The composed config (`device.budget`, `budget_gb`, `budget_fraction`).

    Returns:
        The budget, or None.

    """
    device = cfg.device
    if device.budget in (False, "off"):
        return None
    import torch

    if not torch.cuda.is_available():
        log.warning("no CUDA device visible: running without a device budget")
        return None
    total = int(torch.cuda.mem_get_info()[1])
    fraction = device.get("budget_fraction") or DEFAULT_BUDGET_FRACTION
    limit = (
        int(device.budget_gb * GIB)
        if device.get("budget_gb") is not None
        else int(total * fraction)
    )

    errors: list[type[BaseException]] = [torch.OutOfMemoryError]
    pools: list[Callable[[], int]] = [torch.cuda.memory_reserved]
    try:
        import cupy

        errors.append(cupy.cuda.memory.OutOfMemoryError)
        pools.append(cupy.get_default_memory_pool().total_bytes)
    except ImportError:
        log.info("cupy is not installed: only torch's memory and errors are seen")

    def used_bytes() -> int:
        return sum(int(held()) for held in pools)

    return DeviceBudget(used_bytes, limit, tuple(errors))


def framework_memory_probe() -> Callable[[], dict[str, float]]:
    """
    Return a `deploy.resources` probe of torch's and cupy's memory counters in MiB.

    It reads counters only and allocates nothing. Without CUDA it gives no columns.
    """
    import torch

    if not torch.cuda.is_available():
        return dict
    cuda = torch.cuda
    counters: dict[str, Callable[[], int]] = {
        "torch_alloc_mib": cuda.memory_allocated,
        "torch_reserved_mib": cuda.memory_reserved,
        "torch_max_alloc_mib": cuda.max_memory_allocated,
    }
    try:
        import cupy

        pool = cupy.get_default_memory_pool()
        counters |= {
            "cupy_pool_used_mib": pool.used_bytes,
            "cupy_pool_total_mib": pool.total_bytes,
        }
    except ImportError:
        log.info("cupy is not installed: no cupy pool columns")

    def probe() -> dict[str, float]:
        return {name: int(read()) / MIB for name, read in counters.items()}

    return probe


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _entry_provenance(spec: DictConfig) -> dict[str, object]:
    """What identifies the decoders of one entry spec."""
    target = str(spec._target_)
    if target in (f"{__name__}.alg_stages", f"{__name__}.alg_block"):
        from alg_decoder.config import digest, named

        cfg = named(spec.config)
        stages = spec.stages if isinstance(spec.stages, str) else list(spec.stages)
        return {
            "target": target,
            "config": spec.config,
            "digest": digest(cfg.decoder),
            "stages": _stage_names(cfg, stages),
        }
    if target == f"{__name__}.ml_stage":
        raw = _ml_json(spec.config)
        checkpoint = Path(str(_rooted(cast("str | None", raw["checkpoint"]))))
        return {
            "target": target,
            "config": spec.config,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint) if checkpoint.is_file() else None,
        }
    return {"target": target}


def _ml_json(config: str) -> dict[str, object]:
    """The raw JSON of the ML config named `config`."""
    import json

    raw: dict[str, object] = json.loads((ML_CONFIG_DIR / f"{config}.json").read_text())
    return raw


def ml_files(cfg: DictConfig) -> list[str]:
    """
    List the checkpoint and gauge fixing files the cascade's ML configs name.

    Args:
        cfg: The composed config.

    Returns:
        Repository-relative paths as the configs write them, each once, in entry
        order; empty for a cascade without ML.

    """
    files: list[str] = []
    for spec in cfg.cascade.entries:
        if spec.get("_target_") != f"{__name__}.ml_stage":
            continue
        raw = _ml_json(spec.config)
        for key in ("checkpoint", "readout_gauge_fixing"):
            path = raw.get(key)
            if path is not None and path not in files:
                files.append(str(path))
    return files


def decoder_provenance(cfg: DictConfig) -> list[dict[str, object]]:
    """
    Identify each entry spec's decoders: alg config, digest and stages, or ML
    config and checkpoint sha256.

    Args:
        cfg: The composed config.

    Returns:
        One record per entry spec, in order.

    """
    return [_entry_provenance(spec) for spec in cfg.cascade.entries]


def versions() -> dict[str, str | None]:
    """
    Return the installed version of each `VERSIONED` distribution, and `torch_cuda`.

    A distribution that is not installed maps to None.
    """
    found: dict[str, str | None] = {}
    for name in VERSIONED:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    try:
        import torch

        found["torch_cuda"] = torch.version.cuda
    except ImportError:
        found["torch_cuda"] = None
    return found


def hardware() -> dict[str, object]:
    """The host: platform, CPU count and the visible GPUs' names."""
    gpus: list[str] = []
    try:
        import torch

        if torch.cuda.is_available():
            gpus = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        log.info("torch is not installed: no GPUs recorded")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus": os.cpu_count() or 1,
        "gpus": gpus,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


#: the linear DEM of each full-shot context, memoized per context object
_LINEAR: dict[int, tuple[FullShotContext, Any]] = {}


def comparison_dem(context: FullShotContext, model: str = "ladder") -> Any:
    """
    Return the full-shot DEM a `job=bp_comparison` decoder runs on.

    "ladder" is `problem.full_shot_problem`'s DEM. "linear" has no ladder and no
    correlated factors: each loss mechanism sits at its static prior, with each
    correlated pair's loss merged into its atoms' hazards.

    Args:
        context: QEC-Atom's full-shot context.
        model: "ladder" or "linear".

    Returns:
        The `DemContext`, built once per context object and model.

    Raises:
        ValueError: On another model.

    """
    from alg_decoder.dem_tools.context import detector_check_types
    from alg_decoder.dem_tools.map_to_context import map_to_context
    from alg_decoder.problem import assert_zero_reference, dem_map, full_shot_problem

    if model == "ladder":
        return full_shot_problem(context)
    if model != "linear":
        raise ValueError(f"model {model!r}: 'ladder' or 'linear'")
    hit = _LINEAR.get(id(context))
    if hit is not None and hit[0] is context:
        return hit[1]
    circuit = context.circuit
    assert_zero_reference(circuit)
    dem = map_to_context(dem_map(circuit), circuit, model="linear")
    if dem.det_check_type is None:
        dem.det_check_type = detector_check_types(circuit)
    _LINEAR[id(context)] = (context, dem)
    return dem


def comparison_graph(
    context: FullShotContext,
    *,
    blend: float,
    correlation_patches: bool,
    model: str = "ladder",
) -> Any:
    """
    Return the factor graph a `job=bp_comparison` decoder runs on.

    The correlation patches (correlated two-atom loss modeled exactly) are factors
    of the ladder, so they are added only when asked and `blend` is above 0.

    Args:
        context: QEC-Atom's full-shot context.
        blend: The decoder's loss blend; the ladder runs above 0.
        correlation_patches: Model correlated two-atom loss on the ladder.
        model: The DEM's loss model, "ladder" or "linear" (which has no ladder,
            so runs at blend 0 only).

    Returns:
        The `loss.graph.FactorGraph`.

    Raises:
        ValueError: On the linear model above blend 0.

    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    if model == "linear" and float(blend) > 0.0:
        raise ValueError(f"the linear DEM has no ladder to run at blend {blend}")
    patched = bool(correlation_patches) and float(blend) > 0.0
    return factor_graph(
        comparison_dem(context, model), LossModel(correlation_patches=patched)
    )


def colored_order_code() -> int:
    """Return the `check_order` that cuts the checks by the coloring of seed 0."""
    from alg_decoder.gpu.kernels.common import COLORED

    return COLORED


class CheckpointBP:
    """
    Plain BP on one full-shot DEM, read every `check_every` iterations of one run.

    Unscaled min-sum, latched every `check_every` iterations, so
    `GpuBP.run(checkpoints=True)` returns the decision a run of each length makes.

    Attributes:
        blend: The loss blend: 0 keeps an opened loss mechanism at its static
            prior (loss BP), 1 sweeps the ladder every iteration (ladder BP).

    """

    #: a tiny time constant makes the alpha ramp a constant 1.0
    ALPHA_TAU = 1e-9

    def __init__(
        self,
        context: FullShotContext,
        *,
        blend: float,
        iters: int,
        check_every: int,
        layers: int,
        check_order: int = 0,
        correlation_patches: bool = False,
        graph: Any = None,
    ) -> None:
        """
        Build the factor graph of `context` (`comparison_graph`) and plain BP on it.

        Args:
            context: QEC-Atom's full-shot context.
            blend: The loss blend.
            iters: The iterations of a run; a multiple of `check_every`.
            check_every: The iterations between two read points.
            layers: The layers of the layered schedule (capped at the checks).
            check_order: How the layers cut the checks: 0 slices of the detector
                order, `COLORED - s` the classes of a balanced coloring of seed s.
            correlation_patches: Model correlated two-atom loss on the ladder.
            graph: The factor graph, already built for this blend and these
                patches; None builds it.

        Raises:
            ValueError: `iters` is not a positive multiple of `check_every`.

        """
        from alg_decoder.gpu.bp import GpuBP
        from alg_decoder.gpu.kernels.common import compute_degree_padding

        if iters <= 0 or check_every <= 0 or iters % check_every:
            raise ValueError(
                f"iters={iters} must be a positive multiple of "
                f"check_every={check_every}"
            )
        self.blend = float(blend)
        self._graph = (
            graph
            if graph is not None
            else comparison_graph(
                context, blend=self.blend, correlation_patches=correlation_patches
            )
        )
        dc_pad, dv_pad = compute_degree_padding(self._graph.H_csr)
        self._bp = GpuBP(
            self._graph.H_csr,
            self._graph.channel_llr_base,
            dc_pad=dc_pad,
            dv_pad=dv_pad,
            algorithm="min_sum",
            n_iters=iters,
            alpha_max=1.0,
            alpha_tau=self.ALPHA_TAU,
            K=min(layers, self._graph.H_csr.shape[0]),
            check_order=check_order,
            remove_frozen=True,
            latch_every=check_every,
            exit_every=check_every,
            obs_matrix=self._graph.L_csr,
            ladder_ctx=self._graph,
            blend_alpha=self.blend,
            verbose=False,
        )

    def run(
        self, det_values: npt.NDArray[np.uint8], meas_lost: npt.NDArray[np.bool_]
    ) -> list[dict[str, Any]]:
        """
        Decode one batch and read it at every read point.

        Args:
            det_values: uint8 `[n_shots, n_detectors]`.
            meas_lost: bool `[n_shots, n_measurements]`, the loss flags BP sees
                (all False for lossless BP).

        Returns:
            Per read point, in order: `iters`, and for `snapshot` and `latched`
            the bool `<mode>_converged` `[n_shots]` and `<mode>_obs`
            `[n_shots, n_observables]`.

        """
        from alg_decoder.loss.masking import loss_masks

        channel_llr, wire_active = loss_masks(
            self._graph, meas_lost, blend_alpha=self.blend
        )
        out = self._bp.run(
            det_values,
            channel_llr,
            wire_active=wire_active,
            project_obs=True,
            checkpoints=True,
        )
        return cast("list[dict[str, Any]]", out["checkpoints"])

    def close(self) -> None:
        """Free the decoder's device memory, before the next variant builds its own."""
        from alg_decoder.device import free_device_memory

        del self._bp
        free_device_memory()


@dataclasses.dataclass(frozen=True)
class RelaySettings:
    """
    One single-pass relay-BP configuration of `job=bp_comparison`.

    Leg 0 runs `gamma0_iters` iterations at memory strength `gamma0`; each later leg
    runs `leg_max_iter` iterations with gammas drawn per variable from
    U(`gamma_center` +- `gamma_width` / 2). A shot stops once `quorum` legs have
    converged; its output is the lowest-weight converged leg (`vanilla_pick`).

    Attributes:
        name: The configuration's name in the JSON.
        gamma0: Leg 0's memory strength.
        gamma0_iters: Leg 0's iterations.
        gamma_center: The center of a later leg's gamma draws.
        gamma_width: Their width.
        leg_max_iter: A later leg's iterations.
        quorum: The converged legs after which a shot stops.

    """

    name: str
    gamma0: float
    gamma0_iters: int
    gamma_center: float
    gamma_width: float
    leg_max_iter: int
    quorum: int

    def legs(self, iters: int) -> int:
        """
        Count the later legs a relay of `iters` iterations runs.

        Raises:
            ValueError: The legs do not fill `iters` exactly, or leave none.

        """
        rest = int(iters) - int(self.gamma0_iters)
        if self.gamma0_iters < 1 or self.leg_max_iter < 1 or self.quorum < 1:
            raise ValueError(f"relay {self.name}: iterations and quorum must be >= 1")
        if rest <= 0 or rest % self.leg_max_iter:
            raise ValueError(
                f"relay {self.name}: {iters} iterations are not gamma0_iters "
                f"{self.gamma0_iters} plus whole legs of {self.leg_max_iter}"
            )
        return rest // self.leg_max_iter

    def checkpoints(self, iters: int) -> list[int]:
        """The iterations a leg ends at: leg 0's, then every later leg's."""
        return [
            self.gamma0_iters + k * self.leg_max_iter
            for k in range(self.legs(iters) + 1)
        ]


def vanilla_pick(
    conv_iter: npt.NDArray[np.int32], conv_weight: npt.NDArray[np.float32], budget: int
) -> npt.NDArray[np.int64]:
    """
    Pick vanilla relay BP's output leg at `budget` iterations.

    The output is the first lowest-weight leg converged by `budget`, quorum reached
    or not; as in the selection kernel, a later leg wins only at a strictly lower
    weight.

    Args:
        conv_iter: int32 `[n_shots, quorum]`, the iteration each converged leg
            ended at, -1 padded.
        conv_weight: float32 `[n_shots, quorum]`, their correction weights.
        budget: the iterations the relay ran.

    Returns:
        Per shot the index (into the quorum axis) of the output leg; -1 where no
        leg converged by `budget`.

    """
    by = (conv_iter >= 0) & (conv_iter <= budget)
    w = np.where(by, conv_weight, np.inf)
    return np.where(by.any(axis=1), np.argmin(w, axis=1), -1)


class CheckpointRelay:
    """
    Single-pass relay BP on one full-shot DEM, read at the end of every leg.

    `GpuRelayBP.run` records each shot's first `quorum` converged legs. Each leg's
    gammas depend on the leg alone, so a relay of fewer legs converges exactly the
    recorded legs within its length, and `vanilla_pick` reads its output. Unscaled
    min-sum, latched every iteration, frozen mechanisms removed; on a coloring's cut
    (`check_order` < -1) each captured iteration visits its layers in its own order
    (`layer_shuffle`).

    Attributes:
        blend: The loss blend, as `CheckpointBP`'s.
        settings: The relay's configuration.

    """

    def __init__(
        self,
        context: FullShotContext,
        *,
        blend: float,
        iters: int,
        settings: RelaySettings,
        layers: int,
        check_order: int = 0,
        correlation_patches: bool = False,
        layer_shuffle: int = 0,
        seed: int = 12345,
        batch_size: int = 1024,
        graph: Any = None,
    ) -> None:
        """
        Build the factor graph of `context` (`comparison_graph`) and the relay.

        Args:
            context: QEC-Atom's full-shot context.
            blend: The loss blend.
            iters: The relay's iterations: leg 0's plus whole later legs.
            settings: The relay's configuration.
            layers: The layers of the layered schedule (capped at the checks).
            check_order: The order its layers cut the checks in.
            correlation_patches: Model correlated two-atom loss on the ladder.
            layer_shuffle: On a coloring's cut, the seed of each captured
                iteration's layer order; ignored otherwise.
            seed: The seed of the later legs' gamma draws.
            batch_size: Shots per relay chunk.
            graph: The factor graph, already built for this blend and these
                patches; None builds it.

        Raises:
            ValueError: `iters` is not leg 0 plus whole later legs.

        """
        from alg_decoder.gpu.kernels.common import compute_degree_padding
        from alg_decoder.gpu.relay import DEFAULT_PHASE, GpuRelayBP, RelayPhase

        self.blend, self.settings = float(blend), settings
        self._graph = (
            graph
            if graph is not None
            else comparison_graph(
                context, blend=self.blend, correlation_patches=correlation_patches
            )
        )
        phase = RelayPhase(
            DEFAULT_PHASE.name,
            DEFAULT_PHASE.priors,
            num_sets=settings.legs(iters),
            quorum=int(settings.quorum),
            gamma_center=float(settings.gamma_center),
            gamma_width=float(settings.gamma_width),
            leg_max_iter=int(settings.leg_max_iter),
            gamma0=float(settings.gamma0),
            gamma0_iters=int(settings.gamma0_iters),
            alpha=1.0,
            alpha_const=True,
        )
        colored = check_order < -1
        dc_pad, dv_pad = compute_degree_padding(self._graph.H_csr)
        self._relay = GpuRelayBP(
            self._graph.H_csr,
            self._graph.channel_llr_base,
            obs_matrix=self._graph.L_csr,
            dc_pad=dc_pad,
            dv_pad=dv_pad,
            phase=phase,
            K=min(layers, self._graph.H_csr.shape[0]),
            batch_size=int(batch_size),
            base_seed=int(seed),
            verbose=False,
            return_posterior=False,
            ladder_ctx=self._graph,
            blend_alpha=self.blend,
            latch_every=1,
            remove_frozen=True,
            check_order=int(check_order),
            layer_shuffle=int(layer_shuffle) if colored else 0,
            # the converged legs vanilla relay BP reads off (`vanilla_pick`)
            record_legs=True,
        )

    def run(
        self, det_values: npt.NDArray[np.uint8], meas_lost: npt.NDArray[np.bool_]
    ) -> dict[str, npt.NDArray[Any]]:
        """
        Decode one batch.

        Args:
            det_values: uint8 `[n_shots, n_detectors]`.
            meas_lost: bool `[n_shots, n_measurements]`, the loss flags the
                relay sees (all False for lossless BP).

        Returns:
            Per shot, its first `quorum` converged legs in order:
            `conv_iter` int32 `[n_shots, quorum]`, the iteration each ended at
            (a `settings.checkpoints` entry), -1 padded; `conv_weight` float32
            `[n_shots, quorum]`, its correction's weight (inf padded);
            `conv_obs` bool `[n_shots, quorum, n_observables]`, its
            correction's observables.

        """
        from alg_decoder.loss.masking import loss_masks

        channel_llr, wire_active = loss_masks(
            self._graph, meas_lost, blend_alpha=self.blend
        )
        out = self._relay.run(
            det_values, channel_llr, wire_active=wire_active, project_obs=True
        )
        legs = np.asarray(out["conv_legs"], dtype=np.int32)
        s = self.settings
        conv_iter = np.where(
            legs >= 0, s.gamma0_iters + legs * s.leg_max_iter, -1
        ).astype(np.int32)
        return {
            "conv_iter": conv_iter,
            "conv_weight": np.asarray(out["conv_weights"], dtype=np.float32),
            "conv_obs": np.asarray(out["conv_obs"], dtype=bool),
        }

    def close(self) -> None:
        """Free the decoder's device memory, before the next one builds its own."""
        from alg_decoder.device import free_device_memory

        del self._relay
        free_device_memory()
