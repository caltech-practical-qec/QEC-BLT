"""`alg_decoder.dem_tools.circuit_meas`: measurement bookkeeping on a flat circuit."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import stim

from alg_decoder.dem_tools import circuit_meas as R

#: Qubits 0 and 1 are data, 2 an ancilla: two rounds, a data readout (a seam),
#: one more round, the final readout.
_CIRCUIT = stim.Circuit("""
    M 2
    M 2
    DETECTOR rec[-1] rec[-2]
    M 0 1
    DETECTOR rec[-1] rec[-2] rec[-3]
    M 2
    M 0 1
    DETECTOR rec[-1] rec[-3]
""")


def test_the_measuring_gates_are_defined_once() -> None:
    """
    `MEASURING_GATES` (windows) is within `circuit.MEASURE` (DEM map).

    Both are joined by measurement index, so they must count alike: the map
    refuses other measuring gates, and no other module under `dem_tools/` copies
    the list.
    """
    import ast

    from alg_decoder.dem_tools.circuit_to_map.circuit import (
        MEASURE,
        ContextBuildError,
        check,
    )

    assert set(R.MEASURING_GATES) <= set(MEASURE)
    with pytest.raises(ContextBuildError, match="count as measurements"):
        check(stim.Circuit("M 0\nMXX 0 1\nDETECTOR rec[-1]").flattened())
    root = Path(R.__file__).parent
    want = set(R.MEASURING_GATES)
    copies = [
        f"{f.relative_to(root)}:{node.lineno}"
        for f in sorted(root.rglob("*.py"))
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
        if isinstance(node, (ast.Tuple, ast.List, ast.Set))
        and len(node.elts) == len(want)
        and all(isinstance(e, ast.Constant) for e in node.elts)
        and {cast(ast.Constant, e).value for e in node.elts} == want
    ]
    assert len(copies) == 1 and copies[0].startswith("circuit_meas.py:"), copies


def test_measurement_seams_and_detector_measurements() -> None:
    flat = _CIRCUIT.flattened()
    assert R.n_measurements(flat) == 7
    # just past each data measurement: the readout at measurements [2, 4), the
    # final one at [5, 7)
    assert R.seam_meas(flat, n_data=2) == [4, 7]
    np.testing.assert_array_equal(R.detector_max_meas(flat), [1, 3, 6])


def test_a_circuit_with_no_data_measurement_has_no_seam() -> None:
    with pytest.raises(ValueError, match="no unit boundary"):
        R.seam_meas(stim.Circuit("M 2\nDETECTOR rec[-1]").flattened(), n_data=2)


@pytest.mark.parametrize(
    "gate", ["MY 2", "MRY 2", "MPP X0*X1", "HERALDED_ERASE(0.01) 2"]
)
def test_a_measurement_from_another_gate_is_refused(gate: str) -> None:
    """
    Only `MEASURING_GATES` are counted, so a measurement written by any other
    gate would shift every later measurement index (every seam, every
    detector's window) with nothing raising.
    """
    flat = stim.Circuit(f"M 2\n{gate}\nM 0 1\nDETECTOR rec[-1] rec[-4]").flattened()
    name = gate.split()[0].split("(")[0]
    for count in (R.n_measurements, R.detector_max_meas):
        with pytest.raises(ValueError, match=rf"\['{name}'\] write the rest"):
            count(flat)
    with pytest.raises(ValueError, match="MEASURING_GATES"):
        R.seam_meas(flat, n_data=2)
