"""
Whether a loss circuit's first and last body units are the body's
(`windows.boundary_body_units`): on the committed r24 DEMs, and the counting
rule on hand-made signatures.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest
from window_layouts import dem_dir, dem_layout, dem_of, loss_point

from alg_decoder.dem_tools.windows import boundary_body_units as bbu


def _measure(gadget: str) -> tuple[Any, Any, tuple[int, int]]:
    d = dem_dir(loss_point(24, gadget=gadget))
    lay = dem_layout(d, commit=1, buffer=1)
    ctx = dem_of(d)
    return (
        ctx,
        lay,
        bbu.boundary_body_units(ctx, lay.unit_meas, lay.unit_detectors),
    )


def _split_prologue(cuts: tuple[int, ...], body: int) -> tuple[int, ...]:
    """Cut a body unit's width off the prologue's end: the Pauli layer's cut."""
    return (cuts[0], cuts[1] - body, *cuts[1:])


def test_qec_atom_s_one_bit_prologue_holds_the_period_unlike_the_body() -> None:
    """
    r24 onebit4: QEC-Atom's two-period prologue leaves three agreeing body units.

    With a one-period prologue the second period, which ends the first
    instance's shorter wire, is found unlike the body: (1, 0).
    """
    ctx, lay, got = _measure("onebit")
    assert got == (0, 0)
    meas, det = lay.unit_meas, lay.unit_detectors
    assert len(meas) == 6  # the prologue, three body units, the epilogue
    body_meas, body_det = meas[2] - meas[1], det[2] - det[1]
    assert meas[1] == 2 * body_meas
    meas, det = _split_prologue(meas, body_meas), _split_prologue(det, body_det)
    assert bbu.boundary_body_units(ctx, meas, det) == (1, 0)
    sig = bbu.unit_signatures(ctx, meas, det)
    assert sig[2] == sig[3] == sig[4]
    only_1 = sig[1] - sig[2]
    only_2 = sig[2] - sig[1]
    # the same number of mechanisms, moved to other conditional LLRs: the
    # flag measurement offsets agree, the probabilities do not
    assert sum(only_1.values()) == sum(only_2.values()) > 0
    assert {m for m, _ in only_1} == {m for m, _ in only_2}
    llr_1 = np.mean([c for (_, c), n in only_1.items() for _ in range(n)])
    llr_2 = np.mean([c for (_, c), n in only_2.items() for _ in range(n)])
    assert llr_1 < llr_2  # likelier on the shorter wire


def test_a_knill_memory_s_body_units_all_repeat() -> None:
    """
    r24 knill4: the first code instance's wire ends inside the prologue, and the
    Bell-pair half crossing into the first body unit is every unit's.
    """
    _, lay, got = _measure("knill")
    assert got == (0, 0)
    assert len(lay.unit_meas) == 7  # the prologue, four body units, the epilogue


@pytest.mark.parametrize(
    "body, want",
    [
        ("ABBBB", (1, 0)),
        ("ABBBC", (1, 1)),
        ("AABBBCC", (2, 2)),
        ("BBB", (0, 0)),
        ("AB", (0, 0)),  # too short to tell
    ],
)
def test_the_ends_are_counted_up_to_the_first_steady_unit(
    monkeypatch: pytest.MonkeyPatch, body: str, want: tuple[int, int]
) -> None:
    sigs = [Counter({"prologue": 1}), *(Counter({c: 1}) for c in body), Counter()]
    monkeypatch.setattr(bbu, "unit_signatures", lambda *a: sigs)
    # unit_signatures is patched, so its arguments are never read
    assert bbu.boundary_body_units(None, None, None) == want  # type: ignore[arg-type]


def test_a_circuit_without_a_steady_middle_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sigs = [Counter(), *(Counter({c: 1}) for c in "ABC"), Counter()]
    monkeypatch.setattr(bbu, "unit_signatures", lambda *a: sigs)
    with pytest.raises(ValueError, match="no steady body"):
        # unit_signatures is patched, so its arguments are never read
        bbu.boundary_body_units(None, None, None)  # type: ignore[arg-type]


def test_units_that_are_not_the_dem_s_are_refused() -> None:
    d = dem_dir(loss_point(24))
    ctx = dem_of(d)
    with pytest.raises(ValueError, match="the DEM has"):
        bbu.unit_signatures(ctx, (0, 10), (0, 5))
