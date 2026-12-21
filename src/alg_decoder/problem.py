"""
QEC-Atom's contexts as the decoder's problems: a `DemContext` or a `WindowPlan`.

    dem = full_shot_problem(full_shot_context)                 # the whole circuit
    plan = window_problem(window_context, commit_units=3, buffer_units=3)

A full-shot context's circuit is the problem. A window context is decoded
through a template: the same experiment at the fewest rounds that keep the
stream's epilogue residue and hold one BODY window (`template_rounds`); its
plan's one window per kind decodes every window of that kind in the stream.

    circuit --> dem_map (disk cache) --> map_to_context --> DemContext
    WindowContext.structure --> unit_layout --> UnitLayout --> WindowPlan

A circuit's DEM map depends on its gates only and is cached on disk under
`$QEC_DEM_CACHE` (default `data/dem_maps/`), keyed by the circuit's structure
hash, the lost-readout model and a hash of the map-building source
(`map_code_fingerprint`). Problems are memoized per context object until
`clear_cache`.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from alg_decoder.dem_tools.circuit_to_map.loss_dems import DEFAULT_LOST_READOUT

if TYPE_CHECKING:
    from collections.abc import Sequence

    import stim
    from qec_atom.experiment import FullShotContext, WindowContext
    from qec_atom.simulation.stream_sampler.layout import WindowLayout
    from qec_atom.unit_structure import UnitStructure

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.dem_tools.windows.plan import WindowPlan

#: The lost-readout model every DEM is built under.
LOST_READOUT = DEFAULT_LOST_READOUT
#: The environment variable naming the DEM map cache directory.
CACHE_ENV = "QEC_DEM_CACHE"
#: The directory above `src/` in a checkout (it holds `pyproject.toml`).
_CHECKOUT = Path(__file__).resolve().parents[2]
#: The cache directory when `CACHE_ENV` is unset: `data/dem_maps` in the checkout
#: or, for an installed package, in the directory the command runs from.
DEFAULT_CACHE = (
    (_CHECKOUT if (_CHECKOUT / "pyproject.toml").is_file() else Path.cwd())
    / "data"
    / "dem_maps"
)
#: The stim instructions of atom loss.
LOSS_INSTRUCTIONS = frozenset({"I_ERROR", "II_ERROR"})

_FULL_SHOT: dict[int, tuple[Any, DemContext]] = {}
_WINDOWS: dict[tuple[int, int, int, str], tuple[Any, WindowPlan]] = {}


def clear_cache() -> None:
    """Forget every memoized problem (the disk cache of DEM maps stays)."""
    _FULL_SHOT.clear()
    _WINDOWS.clear()


# The DEM of a circuit.


def map_root() -> Path:
    """
    Return the DEM map cache directory.

    Returns:
        `$QEC_DEM_CACHE` if set, else `DEFAULT_CACHE`.

    """
    env = os.environ.get(CACHE_ENV)
    return Path(env).expanduser() if env else DEFAULT_CACHE


def map_code_fingerprint() -> str:
    """
    Hash the source of the code that builds DEM maps.

    The files are `dem_tools/circuit_to_map/*.py` and `dem_tools/context.py`;
    the hash is part of a cached map's key, so a map built by other code is
    never reused.

    Returns:
        The first 12 hex digits of the sha256 over each file's name and bytes.

    """
    import alg_decoder.dem_tools.circuit_to_map as c2m

    h = hashlib.sha256()
    here = Path(c2m.__file__).parent
    for f in [*sorted(here.glob("*.py")), here.parent / "context.py"]:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def dem_map(
    circuit: stim.Circuit,
    lost_readout: str = LOST_READOUT,
    *,
    n_workers: int | None = None,
    root: Path | None = None,
) -> DemMap:
    """
    Load or build the DEM map of `circuit` (`dem_tools.circuit_to_map`).

    A map depends on the circuit's gates only, not its rates, so every noise
    point of one circuit shares it.

    Args:
        circuit: The noisy circuit.
        lost_readout: The loss DEM's model of a lost readout.
        n_workers: Workers for a build; None for the builder's default.
        root: The cache directory; None for `map_root()`.

    Returns:
        The circuit's `DemMap`.

    """
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map
    from alg_decoder.dem_tools.circuit_to_map.circuit import flatten, structure_hash
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap

    key = (
        f"{structure_hash(flatten(circuit))[:16]}_{lost_readout}"
        f"_{map_code_fingerprint()}.npz"
    )
    path = (root or map_root()) / key
    if path.is_file():
        return DemMap.load(path)
    m = circuit_to_map(circuit, lost_readout=lost_readout, n_workers=n_workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    # unique temp name: concurrent builds never write one file
    tmp = path.with_suffix(f".{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp.npz")
    m.save(tmp)
    tmp.replace(path)
    return m


def assert_zero_reference(circuit: stim.Circuit) -> None:
    """
    Refuse a circuit whose reference record (stim's `reference_sample`) has a
    set bit.

    Datasets hold raw parities while the DEM is compiled against flip values
    (raw XOR the reference); the two agree only while the reference record is
    all zeros.

    Args:
        circuit: The circuit to check.

    Raises:
        ValueError: When the reference record has a set measurement.

    """
    ref = np.asarray(circuit.reference_sample(), dtype=bool)
    if ref.any():
        raise ValueError(
            f"the circuit's noiseless reference has {int(ref.sum())} set "
            f"measurement(s) (first at measurement {int(np.flatnonzero(ref)[0])}): "
            "RAW records are not FLIP labels here, so this pipeline would score "
            "it wrong: sample it with convention FLIP first"
        )


def is_lossy(circuit: stim.Circuit) -> bool:
    """
    Tell whether `circuit` has atom loss.

    Args:
        circuit: The circuit.

    Returns:
        True if it holds an `I_ERROR` or `II_ERROR` instruction.

    """
    return any(ins.name in LOSS_INSTRUCTIONS for ins in circuit.flattened())


def circuit_dem(circuit: stim.Circuit) -> DemContext:
    """
    Build the `DemContext` of `circuit` at its own noise.

    A loss circuit goes through its cached DEM map; a lossless one is built on
    the spot (`dem_tools.stim_to_context`).

    Args:
        circuit: The noisy circuit.

    Returns:
        Its `DemContext`, with each detector's check type read from the
        circuit's fourth detector coordinate (`det_check_type`; None where the
        circuit's detectors carry none).

    Raises:
        ValueError: When the circuit's reference record is not all zeros.

    """
    from alg_decoder.dem_tools import stim_to_context
    from alg_decoder.dem_tools.context import detector_check_types
    from alg_decoder.dem_tools.map_to_context import map_to_context

    assert_zero_reference(circuit)
    if not is_lossy(circuit):
        ctx = stim_to_context(circuit)
    else:
        ctx = map_to_context(dem_map(circuit), circuit)
    if ctx.det_check_type is None:
        # read by a stage that decodes one check type at a time (`gpu_bp_split`)
        ctx.det_check_type = detector_check_types(circuit)
    return ctx


# QEC-Atom's units and windows.


def unit_cuts(
    structure: UnitStructure, *, rounds: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Cut a `rounds`-round circuit of QEC-Atom's `structure` into its units.

    Args:
        structure: QEC-Atom's unit structure of the circuit.
        rounds: The circuit's rounds.

    Returns:
        `(unit_meas, unit_detectors)`: each unit's first measurement and first
        detector, then the ends: unit 0 the prologue, units `[1, k + 1)` the
        body units, unit k + 1 the epilogue.

    Raises:
        ValueError: If QEC-Atom's tiling refuses the rounds.

    """
    tiling = structure.tiling
    units = structure.body_units_for(int(rounds))
    tiling.validate_rounds(units)
    blocks = [tiling.prologue] + [tiling.body] * units + [tiling.epilogue]
    meas, detectors = [0], [0]
    for block in blocks:
        meas.append(meas[-1] + int(block.num_measurements))
        detectors.append(detectors[-1] + int(block.num_detectors))
    return tuple(meas), tuple(detectors)


def layout_windows(
    layouts: Sequence[WindowLayout], units: int
) -> tuple[tuple[int, int, int], ...]:
    """
    Convert QEC-Atom's `WindowLayout`s of a `units`-body-unit stream to
    `UnitLayout.windows`: `(first unit, commit end, end)`, unit 0 the
    prologue. A window commits up to where the next one starts.

    Args:
        layouts: QEC-Atom's `build_layouts` of the stream.
        units: The stream's body units.

    Returns:
        The windows, in stream order.

    Raises:
        ValueError: On a window kind QEC-Atom does not define.

    """
    out = []
    for i, lay in enumerate(layouts):
        kind, s, n = str(lay.kind.value), int(lay.body_start), int(lay.body_units)
        if kind not in ("prologue", "body", "epilogue"):
            raise ValueError(f"unknown window kind {kind!r}")
        last = i + 1 == len(layouts)
        lo = 0 if kind == "prologue" else 1 + s
        end = units + 2 if kind == "epilogue" else 1 + s + n
        commit = units + 2 if last else 1 + int(layouts[i + 1].body_start)
        out.append((lo, commit, end))
    return tuple(out)


def unit_layout(
    structure: UnitStructure,
    *,
    rounds: int,
    commit_units: int,
    buffer_units: int,
) -> dict[str, Any]:
    """
    Compute the `UnitLayout` fields of a `rounds`-round stream of QEC-Atom's
    `structure` in windows of `commit_units` + `buffer_units` units.

    Args:
        structure: QEC-Atom's unit structure of the circuit.
        rounds: The stream's rounds.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.

    Returns:
        The `UnitLayout` fields.

    Raises:
        ValueError: If QEC-Atom refuses the stream, or `commit_units` is
            below the structure's `imprint_span`.

    """
    from qec_atom.simulation.stream_sampler.layout import build_layouts

    c, b = int(commit_units), int(buffer_units)
    span = int(structure.imprint_span)
    if c < span:
        raise ValueError(
            f"commit_units must be at least the imprint_span {span}, got {c}: a "
            "shorter commit region lets a window's commit reach past the next "
            "window's commit region, where no next_imprint carries it"
        )
    meas, detectors = unit_cuts(structure, rounds=rounds)
    units = len(meas) - 3
    layouts = build_layouts(structure, units, c, b)
    return {
        "unit_meas": meas,
        "unit_detectors": detectors,
        "windows": layout_windows(layouts, units),
        "commit_units": c,
        "buffer_units": b,
        "imprint_span": span,
    }


def data_qubits(context: FullShotContext | WindowContext) -> int:
    """
    Count the data qubits from QEC-Atom's qubit roles.

    Args:
        context: A QEC-Atom context with qubit roles.

    Returns:
        The number of data qubits.

    Raises:
        ValueError: If the data qubits are not stim qubits `[0, n)`.

    """
    data = [q for q, role in enumerate(context.qubit_roles) if role.kind == "data"]
    if data != list(range(len(data))):
        raise ValueError(
            "the circuit's data qubits are not stim qubits 0..n-1 "
            f"(first ones: {data[:5]}), the decoder's convention"
        )
    return len(data)


def template_rounds(
    structure: UnitStructure, rounds: int, commit_units: int, buffer_units: int
) -> int:
    """
    Return the rounds of the template that decodes a `rounds`-round stream.

    The template is the shortest experiment with the stream's epilogue
    residue (its EPILOGUE holds as many body units) and exactly one BODY
    window; a stream with no BODY window is its own template.

    Args:
        structure: QEC-Atom's unit structure of the stream.
        rounds: The stream's rounds.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.

    Returns:
        The template's rounds.

    """
    c, b = int(commit_units), int(buffer_units)
    units = int(structure.body_units_for(int(rounds)))
    if units < c + b:
        return int(rounds)
    leftover = (units - b) % c + b
    template = c + leftover
    return int(rounds) - (units - template) * int(structure.unit_rounds)


def check_boundary_units(
    dem: DemContext, structure: UnitStructure, rounds: int
) -> None:
    """
    Refuse a structure whose first or last body units' loss mechanisms are
    not the body's (`dem_tools.windows.boundary_body_units`): a BODY window
    would hold a unit unlike the others.

    Args:
        dem: The circuit's DEM.
        structure: QEC-Atom's unit structure of the circuit.
        rounds: The circuit's rounds.

    Raises:
        ValueError: When such a unit exists.

    """
    from alg_decoder.dem_tools.windows.boundary_body_units import (
        boundary_body_units,
    )

    meas, detectors = unit_cuts(structure, rounds=rounds)
    lead, tail = boundary_body_units(dem, meas, detectors)
    if (lead, tail) != (0, 0):
        raise ValueError(
            f"QEC-Atom's structure leaves {lead} leading and {tail} trailing body "
            "units whose loss mechanisms are not the body's "
            "(`boundary_body_units`): a BODY window would hold a unit unlike the "
            "others"
        )


# The problems, memoized per context object.


def full_shot_problem(context: FullShotContext) -> DemContext:
    """
    Build (once per context object) the `DemContext` of a full-shot context.

    Args:
        context: QEC-Atom's context of the experiment.

    Returns:
        The DEM of `context.circuit`.

    Raises:
        ValueError: When the circuit's reference record is not all zeros.

    """
    hit = _FULL_SHOT.get(id(context))
    if hit is not None and hit[0] is context:
        return hit[1]
    dem = circuit_dem(context.circuit)
    _FULL_SHOT[id(context)] = (context, dem)
    return dem


def window_problem(
    context: WindowContext,
    *,
    commit_units: int,
    buffer_units: int,
    loss_model: dict[str, bool] | None = None,
) -> WindowPlan:
    """
    Build (once per context object, window size and loss model) the template
    plan of a window context.

    Args:
        context: QEC-Atom's window context of the stream.
        commit_units: The BODY windows' commit region, in units.
        buffer_units: Their buffer, in units.
        loss_model: The decoder's loss-model options (`LossModel.as_dict`);
            None: the default model.

    Returns:
        The plan, one window per kind.

    Raises:
        ValueError: If `unit_layout`, `circuit_dem`, `check_boundary_units` or
            the plan refuses the stream.

    """
    from alg_decoder.dem_tools.windows.plan import loss_model_options

    options = loss_model_options(loss_model)
    shape = (int(commit_units), int(buffer_units), repr(sorted(options.items())))
    key = (id(context), *shape)
    hit = _WINDOWS.get(key)
    if hit is not None and hit[0] is context:
        return hit[1]
    plan = _template_plan(context, int(commit_units), int(buffer_units), options)
    _WINDOWS[key] = (context, plan)
    return plan


def _template_plan(
    context: WindowContext, commit: int, buffer: int, options: dict[str, bool]
) -> WindowPlan:
    """Build `window_problem`'s plan, unmemoized."""
    from qec_atom.data.stream_shots import stream_circuit

    from alg_decoder.dem_tools.windows.layout import UnitLayout
    from alg_decoder.dem_tools.windows.plan import WindowPlan

    rounds = int(context.params.num_rounds)
    t = template_rounds(context.structure, rounds, commit, buffer)
    template = context if t == rounds else context.with_rounds(t)
    circuit = stream_circuit(template)
    dem = circuit_dem(circuit)
    lossy = bool(dem.num_mech_loss)
    if lossy:
        check_boundary_units(dem, template.structure, t)
    layout = UnitLayout(
        **unit_layout(
            template.structure, rounds=t, commit_units=commit, buffer_units=buffer
        )
    )
    return WindowPlan(
        dem,
        circuit,
        layout=layout,
        loss_model=options or None,
        n_data=data_qubits(template) if lossy else None,
        lost_readout=LOST_READOUT if lossy else None,
    )


__all__ = [
    "CACHE_ENV",
    "LOST_READOUT",
    "assert_zero_reference",
    "check_boundary_units",
    "circuit_dem",
    "clear_cache",
    "data_qubits",
    "dem_map",
    "full_shot_problem",
    "is_lossy",
    "layout_windows",
    "map_code_fingerprint",
    "map_root",
    "template_rounds",
    "unit_cuts",
    "unit_layout",
    "window_problem",
]
