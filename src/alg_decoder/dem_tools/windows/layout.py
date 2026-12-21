"""
`UnitLayout`: a circuit's units and the windows over them, a plan's input.

`alg_decoder.problem.unit_layout` computes it from QEC-Atom's unit structure and
window layout; `WindowPlan` checks it against the circuit (`graphs.windows_of`).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnitLayout:
    """
    A circuit's units and the windows over them.

    The commit regions tile the units in order. On a loss DEM, a window before
    the last needs a buffer (a lost measurement can lie past the owning window).
    A single window over all units reproduces the batch decoder.

    Attributes:
        unit_meas: unit `u` holds the measurements `[unit_meas[u], unit_meas[u + 1])`.
        unit_detectors: unit `u` holds the detectors
            `[unit_detectors[u], unit_detectors[u + 1])`.
        windows: `(lo, commit, hi)` per window: holds units `[lo, hi)`, commits
            `[lo, commit)`.
        commit_units: commit length; a streamed template is gated at it.
        buffer_units: buffer length; a streamed template is gated at it.
        imprint_span: how many units a fault reaches past its own (QEC-Atom's
            `UnitStructure.imprint_span`).

    Raises:
        ValueError: If the boundaries or counts are invalid, or the commit
            regions do not tile the units in order.

    """

    unit_meas: tuple[int, ...]
    unit_detectors: tuple[int, ...]
    windows: tuple[tuple[int, int, int], ...]
    commit_units: int
    buffer_units: int
    imprint_span: int

    def __post_init__(self) -> None:
        meas, det = tuple(self.unit_meas), tuple(self.unit_detectors)
        if len(meas) < 2 or len(det) != len(meas):
            raise ValueError(
                f"{len(meas)} unit measurement and {len(det)} unit detector "
                "boundaries: a layout needs one more of each than it has units, "
                "and >= 1 unit"
            )
        if meas[0] != 0 or any(a >= b for a, b in zip(meas, meas[1:])):
            raise ValueError(
                f"unit measurement boundaries {meas} must rise strictly from 0"
            )
        if det[0] != 0 or any(a > b for a, b in zip(det, det[1:])):
            raise ValueError(f"unit detector boundaries {det} must rise from 0")
        if self.commit_units < 1 or self.buffer_units < 0 or self.imprint_span < 1:
            raise ValueError(
                f"commit_units={self.commit_units} and imprint_span="
                f"{self.imprint_span} must be >= 1 and buffer_units="
                f"{self.buffer_units} >= 0"
            )
        if not self.windows:
            raise ValueError("a layout with no windows")
        n, cur = len(meas) - 1, 0
        for i, (lo, commit, hi) in enumerate(self.windows):
            if lo != cur or not lo < commit <= hi <= n:
                raise ValueError(
                    f"window {i} (units {lo}..{hi}, committing up to {commit}): "
                    f"the commit regions must tile the {n} units in order, each "
                    f"non-empty, from where the last ended ({cur})"
                )
            cur = commit
        if cur != n:
            raise ValueError(f"the commit regions end at unit {cur} of {n}")

    @property
    def n_units(self) -> int:
        """The number of units the layout covers."""
        return len(self.unit_meas) - 1


__all__ = ["UnitLayout"]
