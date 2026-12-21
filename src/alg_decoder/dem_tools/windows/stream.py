"""
Decode a long circuit's windows with a short template circuit's DEM.

For circuits too long to build a DEM for. QEC-Atom's units tile every detector
and measurement, so a longer circuit is the template with more copies of the
body unit, and with windows cut at units every window of the long circuit is a
template window shifted by a whole number of body windows. `TemplateMap` says
which template window: head windows are their own, tail windows are the
template's at the same distance from the end, and every window in between is
the template's interior (body) window. The shift moves detector and measurement
indices by the offset between the two windows' commit starts.

The premise is checked by a gate test (`assert_matches_template`, in the test
suite) that compares every window of a full plan with its mapped template
window at a length where the full DEM can still be built. A plan streams only
through a template whose shape a gate passed (`GATES`, `check_shape`).
`alg_decoder.window.AlgWindowDecoder` does not use this path; only tests do.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from alg_decoder.dem_tools.circuit_to_map.loss_dems import LOST_READOUT

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.windows.plan import WindowPlan


def template_shape(circuit: str | os.PathLike[str] | stim.Circuit) -> str:
    """
    The shape a streaming template is gated by: the first 16 hex digits of its
    structure hash (`circuit_to_map.circuit.structure_hash`: every
    instruction's name, targets and non-noise arguments).

    Args:
        circuit: the template circuit, or its file.

    Returns:
        The circuit's shape, 16 hex characters.

    """
    from alg_decoder.dem_tools.circuit_to_map.circuit import flatten, structure_hash

    return structure_hash(flatten(circuit))[:16]


#: One gate: `(test, name, shape, commit, buffer, lost-readout models)`.
_Gate = tuple[str, tuple[str, str, str, int], str, int, int, tuple[str | None, ...]]
#: A gated template's key: its name's fields or its shape, then commit,
#: buffer and lost-readout model.
_GateKey = tuple[str | int | None, ...]

#: Every streaming template a gate test checked against itself plus one body
#: window: `(test, name, shape, commit, buffer, lost-readout models)`. A plan
#: streams only through a template with one of these shapes (`template_shape`)
#: at that commit, buffer and model. The name (code, basis, circuit, rounds)
#: locates the template; the shape is what is checked. Noise rates are not in
#: the key: the premise is structural. A lossless template's tail windows
#: depend on the round count modulo the commit, so each residue is its own
#: template. Add an entry only with a gate test that pins its shape.
_LOSS: tuple[str | None, ...] = tuple(LOST_READOUT)
GATES: tuple[_Gate, ...] = (
    # Knill every 4 rounds
    ("test_r28_windows_are_shifted_r24_windows",
     ("gross144", "Z", "knill4", 24), "52562b18ceb682ce", 1, 1, _LOSS),
    # one-bit teleportation every 4 rounds
    ("test_onebit4_c1b1_r28_windows_are_shifted_r24_windows",
     ("gross144", "Z", "onebit4", 24), "c5b8f18c1878f7b7", 1, 1, _LOSS),
    ("test_onebit4_c3b2_r76_windows_are_shifted_r64_windows",
     ("gross144", "Z", "onebit4", 64), "484d54dafd72d152", 3, 2, _LOSS),
    ("test_onebit4_c3b3_r76_windows_are_shifted_r64_windows",
     ("gross144", "Z", "onebit4", 64), "484d54dafd72d152", 3, 3, _LOSS),
    # lossless: one template per round-count residue modulo the commit
    ("test_lossless_c12b6_r60_windows_are_shifted_r48_windows",
     ("gross144", "Z", "standard", 48), "303f07c14aab6625", 12, 6, (None,)),
    ("test_lossless_c12b6_r64_windows_are_shifted_r52_windows",
     ("gross144", "Z", "standard", 52), "f4ed7169bf4e861a", 12, 6, (None,)),
)  # fmt: skip

#: The loss gates above, run again with correlation patches on: the premise
#: then also covers each window's correlated pairs.
PATCHED_GATES: tuple[_Gate, ...] = tuple(g for g in GATES if g[5] == _LOSS)


def _keys(gates: tuple[_Gate, ...], by: str) -> frozenset[_GateKey]:
    return frozenset(
        (*(name if by == "name" else (shape,)), c, b, model)
        for _, name, shape, c, b, models in gates
        for model in models
    )


#: `(code tag, basis, circuit, rounds, commit, buffer, lost_readout)` of every
#: gated template (only tests read it).
GATED_TEMPLATES = _keys(GATES, "name")
#: `(shape, commit, buffer, lost_readout)`: what a plan checks (`check_shape`).
GATED_SHAPES = _keys(GATES, "shape")
GATED_PATCHED_SHAPES = _keys(PATCHED_GATES, "shape")


def check_shape(
    shape: str,
    commit: int,
    buffer: int,
    lost_readout: str | None,
    *,
    patched: bool = False,
) -> None:
    """
    Refuse a streaming template whose circuit (`template_shape`) no gate
    has checked at this commit / buffer and lost-readout model (with the
    correlation patches, if the plan carries them).

    Args:
        shape: the template circuit's shape (`template_shape`).
        commit: the plan's commit length, in units.
        buffer: the plan's buffer length, in units.
        lost_readout: the loss DEM's lost-readout model; None on a lossless
            template.
        patched: whether the plan carries correlation patches.

    Raises:
        ValueError: If no gate covers the template.

    """
    gated = GATED_PATCHED_SHAPES if patched else GATED_SHAPES
    if (shape, int(commit), int(buffer), lost_readout) not in gated:
        names = sorted(
            {g[1] + g[3:5] for g in (PATCHED_GATES if patched else GATES)}, key=repr
        )
        raise ValueError(
            f"the template's circuit (shape {shape}) has not passed "
            f"assert_matches_template at c{commit}/b{buffer}, lost readout "
            f"{lost_readout}{' with correlation patches' if patched else ''}: "
            f"no gate saw this circuit (another readout, a zero rate, or a "
            f"QEC-Atom change?). Gated: {names}"
        )


@dataclass(frozen=True)
class WindowStarts:
    """
    First detector / measurement index each window commits, plus the totals.

    Attributes:
        det: int64 `[n_windows + 1]`, each window's first committed detector,
            then the detector count.
        meas: int64 `[n_windows + 1]`, each window's first committed
            measurement, then the measurement count.

    """

    det: npt.NDArray[np.int64]
    meas: npt.NDArray[np.int64]


def window_starts(plan: WindowPlan) -> WindowStarts:
    """
    Where each window's commit region starts, in detectors and measurements.

    Measurements are the commit regions themselves; detectors follow the
    window that commits them and must be ordered by it, since a shift maps one
    window onto another only if each window's detectors are one range.

    Args:
        plan: the template plan.

    Returns:
        The plan's window starts.

    Raises:
        ValueError: If the detectors are not ordered by window.

    """
    ws = plan.windows
    meas = np.asarray([w.commit[0] for w in ws] + [ws[-1].commit[1]], dtype=np.int64)
    owner = np.asarray(plan.det_owner)
    if np.any(np.diff(owner) < 0):
        raise ValueError(
            "detectors are not ordered by window, so a window's detectors are not "
            "a contiguous index range and a shift cannot map one window onto "
            "another"
        )
    det = np.searchsorted(owner, np.arange(len(ws) + 1), side="left").astype(np.int64)
    return WindowStarts(det=det, meas=meas)


@dataclass(frozen=True)
class TemplateMap:
    """
    Which template window stands in for window `i` of an `n`-window circuit.

    Attributes:
        n_head: windows before the first interior one: their own template
            window.
        n_tail: windows after the last interior one: the template's, from the
            end.
        interior: the template's representative interior (BODY) window.
        n_template: the template's window count.

    """

    n_head: int
    n_tail: int
    interior: int
    n_template: int

    def template_window(self, i: int, n: int) -> int:
        """
        The template window that decodes window `i` of an `n`-window
        circuit: a head window is its own, a tail window the template's at
        the same distance from the end, every window between them the
        interior one.

        Args:
            i: the window.
            n: the circuit's window count.

        Returns:
            The template window.

        Raises:
            ValueError: If `n` is shorter than the head and tail.

        """
        if n < self.n_head + self.n_tail:
            raise ValueError(
                f"{n} windows is shorter than the template's head + tail "
                f"({self.n_head} + {self.n_tail}); decode it with its own DEM"
            )
        if i < self.n_head:
            return i
        if i >= n - self.n_tail:
            return self.n_template - (n - i)
        return self.interior


def template_map(plan: WindowPlan) -> TemplateMap:
    """
    The head / interior / tail split of a template `WindowPlan`.

    The interior kind is the one shared by the most windows, and it must form
    one contiguous run of at least two windows: a single interior window cannot
    show that the pattern repeats.

    Args:
        plan: the template plan.

    Returns:
        Its split.

    Raises:
        ValueError: If the most common kind is not one contiguous run of at
            least two windows.

    """
    kinds = [m.kind for m in plan.kind_maps]
    kind, count = Counter(kinds).most_common(1)[0]
    idx = [i for i, k in enumerate(kinds) if k == kind]
    if count < 2 or idx != list(range(idx[0], idx[-1] + 1)):
        raise ValueError(
            f"template windows have kinds {kinds}: no contiguous run of >= 2 "
            f"identical interior windows. Build the template with more rounds."
        )
    return TemplateMap(
        n_head=idx[0],
        n_tail=len(kinds) - 1 - idx[-1],
        interior=plan.kind_reps[kind],
        n_template=len(kinds),
    )


def extend_window_starts(
    eT: WindowStarts, tmap: TemplateMap, n_windows: int
) -> WindowStarts:
    """
    Window boundaries of an `n_windows` circuit, derived from the template's.

    The head and tail windows are the template's; the middle is the interior
    window repeated, so only the long circuit's window count is needed.

    Args:
        eT: the template's window starts.
        tmap: the template's split.
        n_windows: the long circuit's window count.

    Returns:
        The long circuit's window starts.

    Raises:
        ValueError: If the template's interior windows differ in size, or
            `n_windows` is shorter than the head and tail.

    """
    sizes = [np.diff(eT.det), np.diff(eT.meas)]
    n_t = sizes[0].size
    interior = range(tmap.n_head, n_t - tmap.n_tail)
    out: list[npt.NDArray[np.int64]] = []
    for sz in sizes:
        mid = sz[list(interior)]
        if mid.size == 0 or np.any(mid != mid[0]):
            raise ValueError(
                f"template interior windows differ in size: {mid.tolist()}"
            )
        n_mid = n_windows - tmap.n_head - tmap.n_tail
        if n_mid < 0:
            raise ValueError(
                f"{n_windows} windows is shorter than the template's head + tail"
            )
        full = np.concatenate(
            [sz[: tmap.n_head], np.repeat(mid[0], n_mid), sz[n_t - tmap.n_tail :]]
        )
        out.append(np.concatenate([[0], np.cumsum(full)]).astype(np.int64))
    return WindowStarts(det=out[0], meas=out[1])


def shifts(eR: WindowStarts, i: int, eT: WindowStarts, t: int) -> tuple[int, int]:
    """
    The index shift from template window `t` to window `i`.

    Args:
        eR: the decoded circuit's window starts.
        i: its window.
        eT: the template's window starts.
        t: the template window.

    Returns:
        `(detector, measurement)` index offset.

    """
    return int(eR.det[i] - eT.det[t]), int(eR.meas[i] - eT.meas[t])


__all__ = [
    "GATED_PATCHED_SHAPES",
    "GATED_SHAPES",
    "GATED_TEMPLATES",
    "GATES",
    "PATCHED_GATES",
    "WindowStarts",
    "check_shape",
    "TemplateMap",
    "window_starts",
    "extend_window_starts",
    "shifts",
    "template_map",
]
