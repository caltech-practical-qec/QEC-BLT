r"""
Readout gauge fixing: remove the fair coins that lost measurements put on detectors.

A readout direction $g$ of measurement $m$ is a set of detectors that every loss
location losing $m$ randomizes together; its earliest detector is the pivot $p$. For
each direction of a lost measurement, in order of $p$, the fixing XORs $d_p\, g$ onto
the detector values, so every such pivot reads its baseline and the result does not
depend on the coin. `ReadoutGaugeFixing` loads the directions, which the training
code derives and `scripts/export_readout_gauge.py` writes as one `.npz` per circuit;
`DeviceGaugeFixing` applies them.

A full shot is one unit. A body window is a run of units, and a direction with its
pivot in the commit region can reach the units after it: what it puts there is the
crossing. A window model trained on gauge-fixed windows predicts the next imprint XOR
the crossing.

On the device the order is replaced by a fixed iteration: direction $g$ is active iff
$a_g = h_g \wedge (s_g \oplus \bigoplus_{g' \in P(g)} a_{g'})$, with $h_g$ its loss
flag, $s_g$ its pivot's FLIP value and $P(g)$ the earlier directions writing its
pivot. Iterating from $a = 0$ settles after as many steps as $P$ has levels, or after
$\lceil \log_2 \text{levels} \rceil$ doubling steps when no pivot has two writers.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

__all__ = ["DeviceGaugeFixing", "FixingKind", "ReadoutGaugeFixing"]

LongArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

#: What a fixing file was built for: a body unit of a stream, or a whole circuit.
FixingKind = Literal["window", "full_shot"]

_ARRAYS = (
    "measurement",
    "pivot",
    "other_indptr",
    "other_unit",
    "other_flat",
    "level_indptr",
)


@dataclasses.dataclass(frozen=True)
class ReadoutGaugeFixing:
    """
    The readout directions of one unit, in the order the fixing applies them.

    Directions are grouped into levels: a level's directions touch no pivot of their
    own level, so a whole level is applied at once.

    Attributes:
        kind: `"window"` for a body unit, `"full_shot"` for a whole circuit.
        num_detectors: Detectors per unit (of the circuit for a full shot).
        num_measurements: Measurements per unit (of the circuit for a full shot).
        span: Most units after its measurement's unit that a direction reaches; 0
            for a full shot.
        measurement: int64 `[n_directions]`, the heralding measurement of each
            direction, within the unit.
        pivot: int64 `[n_directions]`, the earliest detector of each direction,
            within the unit; all distinct.
        other_indptr: int64 `[n_directions + 1]`, CSR row pointers into `other_unit`
            and `other_flat`.
        other_unit: int64, the unit of each other detector of a direction, counted
            from the measurement's unit.
        other_flat: int64, the other detectors of each direction within their unit.
        level_indptr: int64 `[n_levels + 1]`, the directions of level `l` are
            `[level_indptr[l], level_indptr[l + 1])`.
        det_baseline: bool `[num_detectors]`, the RAW value each detector of a unit
            reads without a fault.

    """

    kind: FixingKind
    num_detectors: int
    num_measurements: int
    span: int
    measurement: LongArray
    pivot: LongArray
    other_indptr: LongArray
    other_unit: LongArray
    other_flat: LongArray
    level_indptr: LongArray
    det_baseline: BoolArray

    @classmethod
    def load(cls, path: str | Path) -> ReadoutGaugeFixing:
        """
        Load a fixing file written by `scripts/export_readout_gauge.py`.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is no fixing file, or its arrays disagree.

        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"readout gauge fixing not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            missing = {"kind", "num_detectors", "num_measurements", "span"}
            missing |= {*_ARRAYS, "det_baseline"}
            missing -= set(data.files)
            if missing:
                raise ValueError(
                    f"{path} is no readout gauge fixing: no {sorted(missing)}"
                )
            kind = str(data["kind"])
            if kind not in ("window", "full_shot"):
                raise ValueError(
                    f"{path}: kind must be window or full_shot, got {kind!r}"
                )
            fixing = cls(
                kind=kind,  # type: ignore[arg-type]
                num_detectors=int(data["num_detectors"]),
                num_measurements=int(data["num_measurements"]),
                span=int(data["span"]),
                det_baseline=np.asarray(data["det_baseline"], dtype=np.bool_),
                **{name: np.asarray(data[name], dtype=np.int64) for name in _ARRAYS},
            )
        fixing._validate(path)
        return fixing

    def _validate(self, path: Path) -> None:
        """
        Refuse inconsistent arrays.

        Also refuse a direction that writes before its own unit, which
        `DeviceGaugeFixing` relies on.
        """
        n_dir = self.pivot.shape[0]
        unit, flat = self.other_unit, self.other_flat
        problems = [
            self.measurement.shape != (n_dir,),
            self.other_indptr.shape != (n_dir + 1,),
            unit.shape != flat.shape,
            int(self.other_indptr[-1]) != flat.shape[0],
            int(self.level_indptr[-1]) != n_dir,
            self.det_baseline.shape != (self.num_detectors,),
            self.kind == "full_shot" and (self.span != 0 or unit.any()),
            bool(unit.size) and int(unit.min()) < 0,
            bool(flat.size) and int(flat.min()) < 0,
            bool(flat.size) and int(flat.max()) >= self.num_detectors,
            bool(n_dir) and int(self.pivot.max()) >= self.num_detectors,
            bool(n_dir) and int(self.measurement.max()) >= self.num_measurements,
        ]
        if any(problems):
            raise ValueError(f"{path}: the readout directions' arrays disagree")


def _padded_groups(
    group: LongArray, value: LongArray, n_groups: int
) -> tuple[LongArray, BoolArray]:
    """
    Lay the values of each group out as one row, padded to the largest group.

    Args:
        group: int64 `[n]`, the group of each value, in `[0, n_groups)`.
        value: int64 `[n]`.
        n_groups: Rows of the result.

    Returns:
        int64 `[n_groups, width]`, the values of each group, 0 where padded, and
        bool `[n_groups, width]`, False where padded.

    """
    order = np.argsort(group, kind="stable")
    group, value = group[order], value[order]
    counts = np.bincount(group, minlength=n_groups)
    slot = np.arange(group.size) - np.repeat(np.cumsum(counts) - counts, counts)
    index = np.zeros((n_groups, int(counts.max(initial=0))), dtype=np.int64)
    valid = np.zeros(index.shape, dtype=np.bool_)
    index[group, slot] = value
    valid[group, slot] = True
    return index, valid


def _xor_of(
    active: torch.Tensor, index: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """
    Return the XOR of each row of `index` over `active`.

    Args:
        active: bool `[n_shots, n_directions]`.
        index: int64 `[n_rows, width]`, directions.
        valid: bool `[n_rows, width]`, False where `index` is padding.

    Returns:
        bool `[n_shots, n_rows]`.

    """
    written = (active[:, index] & valid).sum(dim=2, dtype=torch.int32)
    return written.bitwise_and(1).bool()


class DeviceGaugeFixing(nn.Module):
    """
    Apply a readout gauge fixing to a batch on the module's device.

    The directions of a run of `units` units are held as gather tables, numbered
    unit-major. Every buffer is non-persistent.

    Args:
        fixing: The readout gauge fixing of a body unit or of a full shot.
        units: Units of a window; 1 for a full shot.
        commit_units: Units of the commit region, whose directions make the
            crossing; 1 for a full shot, which has none.

    Raises:
        ValueError: If the window holds fewer than `commit_units` units, or a
            full-shot fixing is given more than one unit.

    Attributes:
        rounds: Update steps `forward` runs after the first guess: ceil(log2(L))
            when no pivot has two writers, else L - 1, for L dependency levels.

    """

    baseline: torch.Tensor
    pivot_cell: torch.Tensor
    herald_cell: torch.Tensor
    feeders: torch.Tensor
    feeders_valid: torch.Tensor
    jumps: torch.Tensor
    linked: torch.Tensor
    writers: torch.Tensor
    writers_valid: torch.Tensor
    crossers: torch.Tensor
    crossers_valid: torch.Tensor

    def __init__(
        self, fixing: ReadoutGaugeFixing, units: int, commit_units: int
    ) -> None:
        super().__init__()
        if commit_units > units:
            raise ValueError(
                f"the window holds {units} units, fewer than the {commit_units} "
                "commit units"
            )
        if fixing.kind == "full_shot" and units != 1:
            raise ValueError(
                f"a full-shot fixing covers its whole circuit, not {units} units"
            )
        n_det, n_dir = fixing.num_detectors, fixing.pivot.size
        unit = np.arange(units, dtype=np.int64)[:, None]
        pivot_cell = (unit * n_det + fixing.pivot).ravel()
        herald_cell = (unit * fixing.num_measurements + fixing.measurement).ravel()
        level = np.repeat(
            np.arange(fixing.level_indptr.size - 1), np.diff(fixing.level_indptr)
        )
        # Directions run in the order of (unit, level).
        turn = (unit * fixing.level_indptr.size + level).ravel()

        # A direction writes its pivot, which it clears, and its other detectors.
        owner = np.repeat(np.arange(n_dir), np.diff(fixing.other_indptr))
        other_cell = (unit + fixing.other_unit) * n_det + fixing.other_flat
        writes = np.stack(
            [
                np.concatenate(
                    [np.arange(units * n_dir), (unit * n_dir + owner).ravel()]
                ),
                np.concatenate([pivot_cell, other_cell.ravel()]),
            ]
        )
        # A direction that names a detector twice leaves it as it was.
        writes, times = np.unique(writes, axis=1, return_counts=True)
        writer, cell = writes[:, times % 2 == 1]

        in_window = cell < units * n_det
        direction_at = np.full(units * n_det, -1, dtype=np.int64)
        direction_at[pivot_cell] = np.arange(units * n_dir)
        reader = direction_at[cell[in_window]]
        feeds = (reader >= 0) & (turn[writer[in_window]] < turn[reader])
        feeders, feeders_valid = _padded_groups(
            reader[feeds], writer[in_window][feeds], units * n_dir
        )
        rounds = np.ones(units * n_dir, dtype=np.int64)
        for _ in range(units * n_dir):
            deeper = 1 + np.where(feeders_valid, rounds[feeders], 0).max(
                axis=1, initial=0
            )
            if np.array_equal(deeper, rounds):
                break
            rounds = deeper
        depth = int(rounds.max(initial=1))
        self._chains = feeders.shape[1] <= 1
        # jumps[k] is the writer 2**k steps up each direction's chain; a direction
        # without one names itself, and `linked` masks it.
        linked = feeders_valid.any(axis=1)
        jump = np.where(linked, feeders.sum(axis=1), np.arange(units * n_dir))
        jumps = []
        for _ in range((depth - 1).bit_length() if self._chains else 0):
            jumps.append(jump)
            jump = jump[jump]
        self.rounds = len(jumps) if self._chains else depth - 1
        self.register_buffer(
            "jumps",
            torch.from_numpy(np.stack(jumps) if jumps else jump[None][:0]),
            persistent=False,
        )
        self.register_buffer("linked", torch.from_numpy(linked), persistent=False)

        start = commit_units * n_det
        crosses = (
            (writer < commit_units * n_dir)
            & (cell >= start)
            & (cell < start + fixing.span * n_det)
        )
        tables = {
            "feeders": (feeders, feeders_valid),
            "writers": _padded_groups(
                cell[in_window], writer[in_window], units * n_det
            ),
            "crossers": _padded_groups(
                cell[crosses] - start, writer[crosses], fixing.span * n_det
            ),
        }
        for name, (index, valid) in tables.items():
            self.register_buffer(name, torch.from_numpy(index), persistent=False)
            self.register_buffer(
                f"{name}_valid", torch.from_numpy(valid), persistent=False
            )
        self.register_buffer(
            "baseline",
            torch.from_numpy(np.tile(fixing.det_baseline, units)),
            persistent=False,
        )
        self.register_buffer(
            "pivot_cell", torch.from_numpy(pivot_cell), persistent=False
        )
        self.register_buffer(
            "herald_cell", torch.from_numpy(herald_cell), persistent=False
        )

    def forward(
        self, det: torch.Tensor, lost: torch.Tensor, raw: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Gauge-fix a batch of windows or full shots and return the crossing.

        Args:
            det: bool `[n_shots, units * num_detectors]`, unit-major; a window has
                its incoming imprint applied.
            lost: bool `[n_shots, units * num_measurements]`, unit-major.
            raw: Whether `det` holds RAW values, whose pivots fire against their
                baseline, or FLIP values.

        Returns:
            The gauge-fixed detector values, bool as `det`, in its convention, and
            the crossing, bool `[n_shots, span * num_detectors]`, FLIP values on the
            `span` units after the commit region: the gauge-fixed next imprint XOR
            the next imprint. A full shot's crossing has no columns.

        """
        fired = det ^ self.baseline if raw else det
        seed = fired[:, self.pivot_cell]
        herald = lost[:, self.herald_cell]
        active = herald & seed
        if self._chains:
            link = herald & self.linked
            for jump in self.jumps:
                active = active ^ (link & active[:, jump])
                link = link & link[:, jump]
        else:
            for _ in range(self.rounds):
                fed = _xor_of(active, self.feeders, self.feeders_valid)
                active = herald & (seed ^ fed)
        fixed = det ^ _xor_of(active, self.writers, self.writers_valid)
        return fixed, _xor_of(active, self.crossers, self.crossers_valid)
