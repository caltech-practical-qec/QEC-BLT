"""`alg_decoder.ip._solve_one`'s verdict when the parity re-check rejects a solution."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp


class _Var:
    """An MVar stand-in: the arithmetic `_solve_one` builds its constraint with."""

    def __init__(self, x: Any = None) -> None:
        self.X = x
        self.Start: Any = None

    def __rmatmul__(self, other: Any) -> _Var:
        return self

    def __rmul__(self, other: Any) -> _Var:
        return self

    def __sub__(self, other: Any) -> _Var:
        return self

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        return True

    __hash__ = None  # type: ignore[assignment]


class _Params:
    pass


def _fake_gurobi(solution: np.ndarray) -> tuple[types.ModuleType, types.ModuleType]:
    """A `gurobipy` whose solve reports an optimal `solution`."""
    grb = types.SimpleNamespace(BINARY="B", INTEGER="I", OPTIMAL=2)

    class Model:
        Params = _Params()
        SolCount = 1
        Status = 2

        def __init__(self, name: str, env: Any = None) -> None:
            self.Params = _Params()

        def addMVar(self, n: int, vtype: str, **kw: Any) -> _Var:
            return _Var(solution if vtype == "B" else None)

        def addConstr(self, c: Any) -> None:
            pass

        def optimize(self) -> None:
            pass

        def dispose(self) -> None:
            pass

    gp = types.ModuleType("gurobipy")
    gp.Model = Model  # type: ignore[attr-defined]
    gp.GRB = grb  # type: ignore[attr-defined]
    return gp, types.ModuleType("gurobipy.GRB")


def test_a_solution_the_parity_check_rejects_is_neither_feasible_nor_optimal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alg_decoder.ip import _solve_one

    H = sp.csr_matrix(np.array([[1, 1, 0]], np.uint8))
    det_values = np.array([1], np.uint8)
    # the solver reports e = (1, 1, 0): parity 0, not the detector value 1
    gp, _ = _fake_gurobi(np.array([1.0, 1.0, 0.0]))
    monkeypatch.setitem(sys.modules, "gurobipy", gp)
    corr, feasible, optimal = _solve_one(
        object(), H, np.ones(1), np.ones(3), det_values, time_limit=None
    )
    assert not feasible and not optimal
    assert not corr.any()
    # a solution that does satisfy the detector values keeps both verdicts
    gp, _ = _fake_gurobi(np.array([1.0, 0.0, 0.0]))
    monkeypatch.setitem(sys.modules, "gurobipy", gp)
    corr, feasible, optimal = _solve_one(
        object(), H, np.ones(1), np.ones(3), det_values, time_limit=None
    )
    assert feasible and optimal and corr.tolist() == [1, 0, 0]
