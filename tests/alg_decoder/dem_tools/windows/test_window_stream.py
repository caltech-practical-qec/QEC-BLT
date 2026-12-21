"""
`windows.stream`: decode a long circuit with a short DEM.

A teleporting memory is its template with more copies of the body unit; a wrong
map would decode the wrong mechanisms with no error. The slow gates pin this on
gross144 (Knill and one-bit) and the lossless memory, each template against the
circuit one BODY window longer. Their DEMs come from `window_layouts.dem_dir`:
committed under `tests/data/dems`, the others built on demand.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from window_layouts import dem_dir, dem_plan, loss_point

from alg_decoder.dem_tools.circuit_to_map.loss_dems import LOST_READOUT
from alg_decoder.dem_tools.windows.plan import WindowPlan
from alg_decoder.dem_tools.windows.stream import (
    TemplateMap,
    WindowStarts,
    extend_window_starts,
    shifts,
)

if TYPE_CHECKING:
    from window_layouts import MemoryPoint


CODE = "gross_144_12_12"
#: The gated Knill template and the circuit one BODY window longer.
R24 = loss_point(24, gadget="knill")
R28 = R24.with_rounds(28)
#: The gated one-bit template at c1/b1 (the production shapes' is r64).
ONEBIT = loss_point(24)

#: Every gate runs on both lost-readout models: each is another template DEM,
#: and `GATED_TEMPLATES` keys on it.
READOUT = pytest.mark.parametrize("readout", LOST_READOUT)


def _dem(point: MemoryPoint, readout: str) -> str:
    """The DEM directory of `point` under lost-readout model `readout`."""
    return dem_dir(dataclasses.replace(point, lost_readout=readout))


def test_template_window_head_interior_tail() -> None:
    # A real plan's layout (`test_r28_windows_are_shifted_r24_windows`): the
    # PROLOGUE window, BODY x 3, the EPILOGUE window.
    tm = TemplateMap(n_head=1, n_tail=1, interior=1, n_template=5)
    # The template maps onto itself.
    assert [tm.template_window(i, 5) for i in range(5)] == [0, 1, 1, 1, 4]
    # A longer circuit repeats the interior and keeps the tail at the end.
    assert [tm.template_window(i, 8) for i in range(8)] == [
        0, 1, 1, 1, 1, 1, 1, 4,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="shorter than the template"):
        tm.template_window(0, 1)  # fewer than head + tail


def test_extend_window_starts_repeats_interior() -> None:
    # Head unit 5 det / 7 meas, interior 3/4, tail 2/1 then 6/2.
    eT = WindowStarts(
        det=np.cumsum([0, 5, 3, 3, 2, 6]), meas=np.cumsum([0, 7, 4, 4, 1, 2])
    )
    tm = TemplateMap(n_head=1, n_tail=2, interior=1, n_template=5)
    e = extend_window_starts(eT, tm, 7)
    assert np.diff(e.det).tolist() == [5, 3, 3, 3, 3, 2, 6]
    assert np.diff(e.meas).tolist() == [7, 4, 4, 4, 4, 1, 2]
    # Window 5 of 7 (first tail) is template window 3: shifted by two interiors.
    assert shifts(e, 5, eT, tm.template_window(5, 7)) == (6, 8)
    assert shifts(e, 0, eT, 0) == (0, 0)
    uneven = WindowStarts(det=np.cumsum([0, 5, 3, 4, 2, 6]), meas=eT.meas)
    with pytest.raises(ValueError, match="interior windows differ"):
        extend_window_starts(uneven, tm, 7)


def _gate_plans(T: WindowPlan, R: WindowPlan) -> TemplateMap:
    """R's windows are T's, extended and shifted (`assert_matches_template`)."""
    from template_gate import assert_matches_template

    from alg_decoder.dem_tools.windows.stream import template_map, window_starts

    tm = template_map(T)
    derived = extend_window_starts(window_starts(T), tm, len(R.windows))
    own = window_starts(R)
    assert np.array_equal(derived.det, own.det)
    assert np.array_equal(derived.meas, own.meas)
    assert_matches_template(R, T, tm)
    _the_gate_reads_every_mechanism_s_measurement(T, R, tm)
    return tm


def _the_gate_reads_every_mechanism_s_measurement(
    T: WindowPlan, R: WindowPlan, tm: TemplateMap
) -> None:
    """
    Swapping two loss mechanisms' heralding measurements is refused by field.

    A random loss pattern would catch it only if it drew exactly one of them.
    """
    from template_gate import assert_matches_template

    found = next(
        (
            (i, wc)
            for i, wc in enumerate(R.window_ctxs)
            if np.unique(np.asarray(wc.mech_meas)).size > 1
        ),
        None,
    )
    if found is None:
        assert R.ctx.num_mech == R.ctx.num_mech_pauli  # a lossless plan: none to swap
        return
    i, wc = found
    meas = np.asarray(wc.mech_meas).copy()
    a, b = 0, int(np.flatnonzero(meas != meas[0])[0])
    meas[[a, b]] = meas[[b, a]]
    ctxs = list(R.window_ctxs)
    ctxs[i] = dataclasses.replace(wc, mech_meas=meas)
    kept = R.window_ctxs
    R.window_ctxs = ctxs
    try:
        with pytest.raises(ValueError, match="mech_meas is not the template's"):
            assert_matches_template(R, T, tm)
    finally:
        R.window_ctxs = kept


def _pins(
    T: WindowPlan, test: str, readout: str | None, *, patched: bool = False
) -> None:
    """
    Check the gate table's entry for `test` names this template's shape, commit,
    buffer and lost-readout model.
    """
    from alg_decoder.dem_tools.windows.stream import GATES, PATCHED_GATES

    (entry,) = [g for g in (PATCHED_GATES if patched else GATES) if g[0] == test]
    _, _, shape, c, b, models = entry
    assert T.circuit_shape == shape, f"{test}: the gated circuit moved"
    assert (T.commit_units, T.buffer_units) == (c, b) and readout in models


#: Each loss gate runs with the patches off (`GATES`) and on (`PATCHED_GATES`).
PATCHED = pytest.mark.parametrize("patched", [False, True])


def _model(patched: bool) -> dict[str, bool] | None:
    """The plans' loss model: the full one (correlation patches) or the default."""
    from decode_contexts import FULL

    return FULL if patched else None


@pytest.mark.slow
@READOUT
@PATCHED
def test_r28_windows_are_shifted_r24_windows(readout: str, patched: bool) -> None:
    """
    Gate (a): every r28 window IS its mapped r24 window, and the window
    boundaries derived from the template alone are the r28 plan's own.
    """
    model = _model(patched)
    T = dem_plan(_dem(R24, readout), commit=1, buffer=1, loss_model=model)
    R = dem_plan(_dem(R28, readout), commit=1, buffer=1, loss_model=model)
    # prologue, body x 3, the epilogue (QEC-Atom's layout: three kinds).
    assert _gate_plans(T, R) == TemplateMap(
        n_head=1, n_tail=1, interior=1, n_template=5
    )
    _pins(T, "test_r28_windows_are_shifted_r24_windows", readout, patched=patched)


def _onebit_gate(
    test: str, template: int, commit: int, buffer: int, readout: str, patched: bool
) -> tuple[WindowPlan, TemplateMap]:
    """
    Gate (a) for the one-bit template of `template` rounds at `commit` /
    `buffer`, against the circuit one BODY window longer.

    Args:
        test: The gate's entry in `GATES` (and `PATCHED_GATES`).
        template: The template's rounds.
        commit: Units each window commits.
        buffer: Units each window holds past its commit.
        readout: The lost-readout model.
        patched: Whether the plans decode with correlation patches.

    Returns:
        The template's plan and its `TemplateMap`.

    """
    point = dataclasses.replace(ONEBIT, lost_readout=readout)
    model = _model(patched)
    T = dem_plan(
        _dem(point.with_rounds(template), readout),
        commit=commit,
        buffer=buffer,
        loss_model=model,
    )
    longer = point.with_rounds(template + 4 * commit)
    R = dem_plan(_dem(longer, readout), commit=commit, buffer=buffer, loss_model=model)
    tm = _gate_plans(T, R)
    assert len(R.windows) == len(T.windows) + 1
    _pins(T, test, readout, patched=patched)
    return T, tm


@pytest.mark.slow
@READOUT
@PATCHED
def test_onebit4_c1b1_r28_windows_are_shifted_r24_windows(
    readout: str, patched: bool
) -> None:
    """
    One-bit r24 at c1/b1: PROLOGUE (also commits the first body unit), two BODY
    windows and EPILOGUE; r28 is one BODY window longer.
    """
    T, tm = _onebit_gate(
        "test_onebit4_c1b1_r28_windows_are_shifted_r24_windows",
        24,
        1,
        1,
        readout,
        patched,
    )
    assert [m.kind for m in T.kind_maps] == [0, 1, 1, 2]
    assert tm == TemplateMap(n_head=1, n_tail=1, interior=1, n_template=4)


@pytest.mark.slow
@READOUT
@PATCHED
def test_onebit4_c3b2_r76_windows_are_shifted_r64_windows(
    readout: str, patched: bool
) -> None:
    """
    Commit 12 and buffer 8 rounds on the r64 template; r76 one BODY window longer.
    """
    T, tm = _onebit_gate(
        "test_onebit4_c3b2_r76_windows_are_shifted_r64_windows",
        64,
        3,
        2,
        readout,
        patched,
    )
    assert (tm.n_head, tm.n_tail, tm.interior) == (1, 1, 1)


@pytest.mark.slow
@READOUT
@PATCHED
def test_onebit4_c3b3_r76_windows_are_shifted_r64_windows(
    readout: str, patched: bool
) -> None:
    """
    Commit 12 and buffer 12 rounds on the r64 template; r76 one BODY window longer.
    """
    T, tm = _onebit_gate(
        "test_onebit4_c3b3_r76_windows_are_shifted_r64_windows",
        64,
        3,
        3,
        readout,
        patched,
    )
    assert (tm.n_head, tm.n_tail, tm.interior) == (1, 1, 1)


def _lossless_plan(rounds: int, commit: int, buffer: int) -> WindowPlan:
    """
    The plan of QEC-Atom's r`rounds` lossless gross memory at 1e-3, in its windows.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from problems import full_shot_context, lossless_noise, window_context

    from alg_decoder import problem
    from alg_decoder.dem_tools.windows.layout import UnitLayout

    kw: dict[str, Any] = dict(
        rounds=rounds, gadget="standard", period=None, noise_params=lossless_noise(1e-3)
    )
    circuit = full_shot_context(CODE, **kw).circuit
    structure = window_context(CODE, **kw).structure
    layout = problem.unit_layout(
        structure, rounds=rounds, commit_units=commit, buffer_units=buffer
    )
    return WindowPlan(
        problem.circuit_dem(circuit), circuit, layout=UnitLayout(**layout)
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "template",
    [
        pytest.param(48, id="test_lossless_c12b6_r60_windows_are_shifted_r48_windows"),
        pytest.param(52, id="test_lossless_c12b6_r64_windows_are_shifted_r52_windows"),
    ],
)
def test_lossless_c12b6_windows_are_shifted_template_windows(template: int) -> None:
    """
    Lossless templates at commit 12 / buffer 6, one BODY window longer.

    r48 serves round counts that are multiples of 12, r52 those 4 past one.
    """
    T = _lossless_plan(template, 12, 6)
    _gate_plans(T, _lossless_plan(template + 12, 12, 6))
    name = (
        f"test_lossless_c12b6_r{template + 12}_windows_are_shifted_r{template}_windows"
    )
    _pins(T, name, None)


def test_a_patched_window_puts_every_pair_it_holds_on_its_graph() -> None:
    """
    Every window puts every correlated pair it holds on its factor graph.

    This lets `PATCHED_GATES` stream; checked on the Knill r12 at c1/b1.
    """
    from decode_contexts import FULL

    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel

    windows = ((0, 1, 2), (1, 4, 4))
    plan = dem_plan(dem_dir(R24.with_rounds(12)), commit=1, buffer=1, windows=windows)
    for wc in plan.window_ctxs:
        g = factor_graph(wc, LossModel.of(FULL))
        assert g.corr is not None and len(wc.corr_loc)
        assert g.corr.num_pairs == len(wc.corr_loc)


def test_a_plan_streams_only_through_a_gated_circuit() -> None:
    """
    `check_shape` passes each gated shape and refuses any other combination.
    """
    from alg_decoder.dem_tools.windows.stream import GATES, check_shape

    for _, _, shape, c, b, models in GATES:
        for model in models:
            check_shape(shape, c, b, model)
    knill = "52562b18ceb682ce"
    for bad in (
        ("0" * 16, 1, 1, "erase_determined", False),  # a circuit no gate saw
        ("c5b8f18c1878f7b7", 1, 2, "erase_determined", False),  # one-bit r24, b2
        (knill, 1, 2, "erase_determined", False),
        (knill, 1, 1, None, False),
        ("303f07c14aab6625", 12, 6, "zeroed", False),  # lossless: no model
        ("303f07c14aab6625", 12, 6, None, True),  # lossless: not patched
    ):
        with pytest.raises(ValueError, match="no gate saw this circuit"):
            check_shape(*bad[:4], patched=bad[4])


def test_every_gate_names_a_test_here() -> None:
    """
    Each gate table entry names a test here (lossless ones as parametrize ids).
    """
    from alg_decoder.dem_tools.windows.stream import GATES, PATCHED_GATES

    here = globals()
    for test, *_ in GATES + PATCHED_GATES:
        assert test in here or test.startswith("test_lossless_c12b6_"), test
