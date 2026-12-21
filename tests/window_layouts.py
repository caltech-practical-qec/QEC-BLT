"""
Window layouts and plans of gross144 memories' DEM directories, for the tests.

`qec_atom_layout` (`dem_layout` for a DEM directory) is QEC-Atom's layout, what
a decode uses; it needs at least two body units. `units_layout` lists windows by
hand over the circuit's units, for the short r04 and r12 circuits and for tests
of the plan rather than the layout.

`loss_point` gives a `MemoryPoint` at the fixtures' noise, `dem_dir` its DEM
directory, `dem_of` a directory's `DemContext`, and `dem_plan` its `WindowPlan`.
A DEM directory holds `noisy_circuit.stim` and `context.npz`. The five committed
fixtures in `tests/data/dems/` are read as they are; `dem_dir` builds any other
memory's directory on first use under the DEM map cache
(`<alg_decoder.problem.map_root()>/dems/<tag>`).

`PAPER_STREAM_TEMPLATE` is the template the paper's streams decode through.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.dem_tools.windows.layout import UnitLayout
    from alg_decoder.dem_tools.windows.plan import WindowPlan
    from alg_decoder.loss.loss_model import LossModel

#: The data qubits of a teleporting gross144 memory: two code instances of 144
#: for the one-bit gadget, three for the `knill` gadget.
N_DATA = {"onebit": 2 * 144, "knill": 3 * 144}
ONEBIT_N_DATA = N_DATA["onebit"]
#: The lost-readout model a DEM directory's name leaves out.
DEFAULT_READOUT = "erase_determined"
#: The committed DEM directories.
DEM_ROOT = Path(__file__).resolve().parent / "data" / "dems"
_NUM = r"[0-9.e+-]+"
_TAG = re.compile(
    rf"gross144_(?P<basis>[zx])_r(?P<rounds>\d+)_(?P<gadget>onebit|knill)"
    rf"(?P<period>\d+)_dep(?P<dep>{_NUM})_ls(?P<ls>{_NUM})_l2(?P<l2>{_NUM})"
    rf"_c(?P<c>{_NUM})_li(?P<li>{_NUM})(?:_lr-(?P<lr>[a-z_]+))?"
)


@dataclasses.dataclass(frozen=True)
class StreamTemplate:
    """
    A stream template as `alg_decoder.problem.window_problem` builds it.

    Attributes:
        commit: The BODY windows' commit units.
        buffer: Their buffer units.
        rounds: The template's rounds (`problem.template_rounds`).
        stream_rounds: The stream lengths decoded through it.
        bases: The memory bases it is gated in.
        loss_models: The loss models it is gated under, each as its options
            that are on (`dem_tools.windows.plan.loss_model_options`).

    """

    commit: int
    buffer: int
    rounds: int
    stream_rounds: tuple[int, ...]
    bases: tuple[str, ...]
    loss_models: tuple[tuple[str, ...], ...]


#: The template the paper's streams are decoded through: gross144 with one-bit
#: teleportation every 4 rounds, memory X and Z, 3 commit + 3 buffer units, a
#: 40-round template of one window per kind for every stream length; checked
#: with and without correlation patches.
PAPER_STREAM_TEMPLATE = StreamTemplate(
    commit=3,
    buffer=3,
    rounds=40,
    stream_rounds=(1000, 10_000, 100_000, 1_000_000),
    bases=("X", "Z"),
    loss_models=((), ("correlation_patches",)),
)


@dataclasses.dataclass(frozen=True)
class MemoryPoint:
    """
    A teleporting gross144 memory and its noise; `tag` names its DEM directory.

    Attributes:
        rounds: The memory's rounds.
        tele_period: Rounds between teleportations.
        tele_gadget: The teleportation gadget, "onebit" or "knill".
        lost_readout: The DEM's lost-readout model.
        basis: The memory's basis.
        dep: Every gate's, reset's and measurement's Pauli rate; idle a tenth.
        p_loss_single: The single-qubit gates' loss rate.
        p_loss_two: The two-qubit gates' loss rate.
        loss_two_corr: The fraction of it that loses both atoms.
        p_loss_idle: The idle loss rate; None: a tenth of `p_loss_two`.

    """

    rounds: int
    tele_period: int = 4
    tele_gadget: str = "onebit"
    lost_readout: str = DEFAULT_READOUT
    basis: str = "Z"
    dep: float = 1e-3
    p_loss_single: float = 5e-4
    p_loss_two: float = 1e-3
    loss_two_corr: float = 0.5
    p_loss_idle: float | None = None

    #: The code, QEC-Atom's id
    code = "gross_144_12_12"

    def with_rounds(self, rounds: int) -> MemoryPoint:
        """Give the same memory at `rounds` rounds."""
        return dataclasses.replace(self, rounds=int(rounds))

    @property
    def idle_loss(self) -> float:
        """The idle loss rate."""
        return self.p_loss_two / 10 if self.p_loss_idle is None else self.p_loss_idle

    @property
    def tag(self) -> str:
        """The name of the memory's DEM directory."""
        lr = self.lost_readout
        readout = "" if lr == DEFAULT_READOUT else f"_lr-{lr}"
        return (
            f"gross144_{self.basis.lower()}_r{self.rounds:02d}_{self.tele_gadget}"
            f"{self.tele_period}_dep{self.dep:g}_ls{self.p_loss_single:g}"
            f"_l2{self.p_loss_two:g}_c{self.loss_two_corr:g}_li{self.idle_loss:g}"
            f"{readout}"
        )

    @property
    def params(self) -> object:
        """QEC-Atom's `MemoryCircuitParams` of the memory."""
        from qec_atom.experiment import MemoryCircuitParams

        return MemoryCircuitParams(
            self.basis, self.rounds, self.tele_gadget, self.tele_period
        )

    def circuit(self) -> stim.Circuit:
        """
        Build QEC-Atom's circuit of the memory (`problems.full_shot_context`).

        Returns:
            The noisy circuit.

        """
        sys.path.insert(0, str(Path(__file__).resolve().parent / "alg_decoder"))
        from problems import full_shot_context, noise

        dep = self.dep
        rates = dict(
            p_reset=dep,
            p_meas=dep,
            p_data_meas=dep,
            p_dep_single=dep,
            p_dep_two=dep,
            p_dep_idle=dep / 10,
            p_loss_single=self.p_loss_single,
            p_loss_two=self.p_loss_two,
            loss_two_corr=self.loss_two_corr,
            p_loss_idle=self.idle_loss,
        )
        return full_shot_context(
            self.code,
            rounds=self.rounds,
            basis=self.basis,  # type: ignore[arg-type]
            gadget=self.tele_gadget,  # type: ignore[arg-type]
            period=self.tele_period,
            noise_params=noise(**rates),
        ).circuit


def layout_over_units(
    seams: Sequence[int],
    det_max: npt.ArrayLike,
    windows: Iterable[Iterable[int]],
    *,
    commit: int = 1,
    buffer: int = 1,
    imprint_span: int = 1,
) -> UnitLayout:
    """
    Build a layout whose units are the ones `seams` end, with `windows` by
    hand.

    Args:
        seams: The measurement index each unit ends at, in order.
        det_max: int `[n_det]`, each detector's last measurement.
        windows: `(first unit, commit end, end)` triples, one per window.
        commit: Commit units of the layout.
        buffer: Buffer units of the layout.
        imprint_span: The units a mechanism reaches on (QEC-Atom's span; one
            for a teleporting circuit's units).

    Returns:
        The layout.

    """
    from alg_decoder.dem_tools.windows.layout import UnitLayout

    unit_meas = [0, *seams]
    det_max = np.asarray(det_max)
    detectors = [int(np.count_nonzero(det_max < r)) for r in unit_meas[:-1]]
    return UnitLayout(
        tuple(unit_meas),
        (*detectors, int(det_max.size)),
        tuple((a, b, c) for a, b, c in windows),
        commit,
        buffer,
        int(imprint_span),
    )


def units_layout(
    circuit_path: str,
    windows: Iterable[Iterable[int]],
    *,
    commit: int = 1,
    buffer: int = 1,
    n_data: int = ONEBIT_N_DATA,
    imprint_span: int = 1,
) -> UnitLayout:
    """
    Build `layout_over_units` of the circuit at `circuit_path`, its units cut
    at the teleportation seams.

    Args:
        circuit_path: The circuit's .stim file.
        windows: `(first unit, commit end, end)` triples, one per window.
        commit: Commit units of the layout.
        buffer: Buffer units of the layout.
        n_data: The memory's data qubits, which find the seams.
        imprint_span: The units a mechanism reaches on.

    Returns:
        The layout.

    """
    from alg_decoder.dem_tools import circuit_meas as R

    flat = R.flat_circuit(circuit_path)
    return layout_over_units(
        R.seam_meas(flat, n_data),
        R.detector_max_meas(flat),
        windows,
        commit=commit,
        buffer=buffer,
        imprint_span=imprint_span,
    )


def qec_atom_layout(
    circuit_path: str,
    point: MemoryPoint,
    *,
    commit: int,
    buffer: int,
) -> UnitLayout:
    """
    Lay out the circuit at `circuit_path` as QEC-Atom does: its unit
    structure parsed from the circuit.

    Args:
        circuit_path: The circuit's .stim file.
        point: The circuit's memory.
        commit: Commit units of each window.
        buffer: Buffer units of each window.

    Returns:
        The layout.

    """
    import stim
    from qec_atom.experiment import memory_unit_spec
    from qec_atom.unit_structure import parse_unit_structure

    from alg_decoder.dem_tools.windows.layout import UnitLayout
    from alg_decoder.problem import unit_layout

    unit_rounds, unit_offset = memory_unit_spec(point.params)
    structure = parse_unit_structure(
        stim.Circuit.from_file(circuit_path),
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )
    return UnitLayout(
        **unit_layout(
            structure,
            rounds=point.rounds,
            commit_units=commit,
            buffer_units=buffer,
        )
    )


def dem_point(dem_dir: str | Path) -> MemoryPoint:
    """
    Give the memory of a DEM directory, parsed from its name
    (`MemoryPoint.tag`).

    Args:
        dem_dir: The DEM directory, named by its memory's tag.

    Returns:
        The memory.

    Raises:
        ValueError: When the name is no memory's tag.

    """
    tag = Path(dem_dir).name
    m = _TAG.fullmatch(tag)
    if m is None:
        raise ValueError(f"{tag!r} is not a DEM directory name (`MemoryPoint.tag`)")
    point = MemoryPoint(
        int(m["rounds"]),
        int(m["period"]),
        m["gadget"],
        lost_readout=m["lr"] or DEFAULT_READOUT,
        basis=m["basis"].upper(),
        dep=float(m["dep"]),
        p_loss_single=float(m["ls"]),
        p_loss_two=float(m["l2"]),
        loss_two_corr=float(m["c"]),
        p_loss_idle=float(m["li"]),
    )
    if point.tag != tag:
        raise ValueError(f"{tag!r} parses to {point.tag!r}, not itself")
    return point


def dem_layout(dem_dir: str | Path, *, commit: int, buffer: int) -> UnitLayout:
    """
    Lay out a DEM directory's circuit with `qec_atom_layout`.

    Refused, as `alg_decoder.problem.check_boundary_units` refuses it, when an
    end body unit's loss mechanisms are not the body's.

    Args:
        dem_dir: The DEM directory.
        commit: Commit units of each window.
        buffer: Buffer units of each window.

    Returns:
        The layout.

    Raises:
        ValueError: When a body unit at either end is not the body's.

    """
    from alg_decoder.dem_tools.windows.boundary_body_units import boundary_body_units

    path = f"{dem_dir}/noisy_circuit.stim"
    layout = qec_atom_layout(path, dem_point(dem_dir), commit=commit, buffer=buffer)
    ends = boundary_body_units(dem_of(dem_dir), layout.unit_meas, layout.unit_detectors)
    if ends != (0, 0):
        raise ValueError(f"QEC-Atom's end body units are not the body's: {ends}")
    return layout


def loss_point(
    rounds: int,
    tele_period: int = 4,
    *,
    gadget: str = "onebit",
    lost_readout: str = DEFAULT_READOUT,
    basis: str = "Z",
    **noise: float,
) -> MemoryPoint:
    """
    Give a gross144 teleporting memory at the DEM fixtures' noise.

    Dep 1e-3, loss 5e-4 single and 1e-3 two-qubit (half of it pair loss), idle
    loss a tenth of the two-qubit rate.

    Args:
        rounds: The memory's rounds.
        tele_period: Rounds between teleportations.
        gadget: The teleportation gadget.
        lost_readout: The DEM's lost-readout model.
        basis: The memory's basis.
        **noise: `MemoryPoint` noise fields, each overriding the family's.

    Returns:
        The memory.

    """
    return MemoryPoint(
        rounds,
        tele_period,
        gadget,
        lost_readout=lost_readout,
        basis=basis,
        **noise,  # type: ignore[arg-type]
    )


def dem_dir(point: MemoryPoint) -> str:
    """
    Give the DEM directory of `point`.

    The committed fixture in `tests/data/dems/` if there is one, else a
    directory under the DEM map cache, built on first use.

    Args:
        point: The memory.

    Returns:
        The directory, repository-relative when committed.

    """
    if (DEM_ROOT / point.tag / "context.npz").is_file():
        return f"tests/data/dems/{point.tag}"
    from alg_decoder import problem

    d = problem.map_root() / "dems" / point.tag
    if not (d / "context.npz").is_file():
        _build_dem_dir(point, d)
    return str(d)


def _build_dem_dir(point: MemoryPoint, d: Path) -> None:
    """Write `point`'s circuit and DEM into the directory `d`."""
    import os

    from alg_decoder import problem
    from alg_decoder.dem_tools.map_to_context import map_to_context
    from alg_decoder.dem_tools.store import save_context

    circuit = point.circuit()
    ctx = map_to_context(problem.dem_map(circuit, point.lost_readout), circuit)
    d.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(d / "noisy_circuit.stim"))
    # a name of its own, so two builds never write one file
    tmp = d / f"context.{os.getpid()}.tmp.npz"
    save_context(tmp, ctx, circuit, lost_readout=point.lost_readout)
    tmp.replace(d / "context.npz")


def dem_of(dem_dir: str | Path) -> DemContext:
    """
    Load the DEM of a DEM directory (`store.load_dem_context`).

    Args:
        dem_dir: The DEM directory.

    Returns:
        The DEM.

    """
    from alg_decoder.dem_tools.store import load_dem_context

    return load_dem_context(Path(dem_dir) / "context.npz")


def dem_n_data(dem_dir: str | Path) -> int:
    """
    Count the data qubits of a DEM directory's teleporting gross144 memory.

    Args:
        dem_dir: The DEM directory.

    Returns:
        The data qubits (`N_DATA` of its gadget).

    """
    return N_DATA[dem_point(dem_dir).tele_gadget]


def dem_plan(
    dem_dir: str | Path,
    *,
    commit: int,
    buffer: int,
    windows: Iterable[Iterable[int]] | None = None,
    dem: DemContext | None = None,
    loss_model: LossModel | dict[str, bool] | None = None,
    imprint_span: int = 1,
    share_kinds: bool = True,
    lost_readout: str | None = None,
) -> WindowPlan:
    """
    Plan the windows of a DEM directory at `commit` / `buffer` units.

    Args:
        dem_dir: The DEM directory.
        commit: Commit units of each window.
        buffer: Buffer units of each window.
        windows: `(first unit, commit end, end)` triples by hand over the
            circuit's units (`units_layout`); None: QEC-Atom's layout
            (`dem_layout`).
        dem: The DEM to plan; None: the directory's (`dem_of`).
        loss_model: The decoder's loss model.
        imprint_span: The units a mechanism reaches on (`windows` only).
        share_kinds: Whether identical windows share a window kind.
        lost_readout: The plan's lost-readout model; None: the plan's default.

    Returns:
        The `WindowPlan`.

    """
    from alg_decoder.dem_tools.windows.plan import WindowPlan
    from alg_decoder.loss.loss_model import LossModel

    path = f"{dem_dir}/noisy_circuit.stim"
    n_data = dem_n_data(dem_dir)
    if windows is None:
        layout = dem_layout(dem_dir, commit=commit, buffer=buffer)
    else:
        layout = units_layout(
            path,
            windows,
            commit=commit,
            buffer=buffer,
            n_data=n_data,
            imprint_span=imprint_span,
        )
    return WindowPlan(
        dem_of(dem_dir) if dem is None else dem,
        path,
        layout=layout,
        loss_model=LossModel.of(loss_model).as_dict() or None,
        n_data=n_data,
        share_kinds=share_kinds,
        lost_readout=lost_readout,
    )
