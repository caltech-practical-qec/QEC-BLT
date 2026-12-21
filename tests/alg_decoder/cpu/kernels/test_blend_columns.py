"""
The CPU ladder loop blends and damps only the columns the sweep writes, as the
GPU sweep does: an all-round column keeps its initial prior.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import pytest

from alg_decoder.cpu.kernels.checkserial_bp import (
    FLOAT_PTR,
    INT_PTR,
    UINT8_PTR,
    alpha_schedule,
    head_args,
    load_lib,
)
from alg_decoder.cpu.kernels.ladder_graph import ladder_graph, sweep_scratch

#: columns: 0 Pauli; 1 a round-1 common mechanism; 2, 3 the two rounds'
#: members; 4 an all-round mechanism on no ladder node.
N_VARS, N_P, GAUGE_COL = 5, 1, 4
STATIC = 3.0
#: the member probability of the one-round wire's one member
ONE_P = 0.2


def _decode(blend: float, *, rounds: int = 2, damping: float = 1.0) -> tuple[Any, ...]:
    """
    Run the plain-ladder C entry on a hand-built one-wire problem: a chain of
    two rounds, or (`rounds=1`) a one-round wire of one member.
    """
    lib = load_lib()
    H = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [1, 0, 0, 0, 1]], np.uint8)
    rows = [np.flatnonzero(r) for r in H]
    indptr = np.array([0, *np.cumsum([r.size for r in rows])], np.int32)
    indices = np.concatenate(rows).astype(np.int32)
    n_det = H.shape[0]
    llr = np.zeros(N_VARS, np.float32)
    c2v = np.zeros(indices.size, np.float32)
    order = np.zeros(n_det, np.int32)
    channel = np.array([5.0, 2.0, 2.0, 2.0, 7.0], np.float32)
    head = head_args(
        (
            indptr.ctypes.data_as(INT_PTR),
            indices.ctypes.data_as(INT_PTR),
            N_VARS,
            indices.size,
        ),
        n_det,
        np.zeros(n_det, np.uint8),
        channel,
        3,
        alpha_schedule(3),
        1,
        llr,
        c2v,
        order,
    )
    two = rounds == 2
    graph = ladder_graph(
        {
            "round_ptr": [0, rounds],
            "round_P": [0.3, 0.7] if two else [1.0],
            "round_p_empty": [0.5] * rounds if two else [1.0 - ONE_P],
            "common_ptr": [0, 0, 1] if two else [0, 0],
            "common_mech": [1] if two else [],
            "common_p": [0.5] if two else [],
            "member_ptr": list(range(rounds + 1)),
            "member_p": [0.5] * rounds if two else [ONE_P],
            "member_mech_ptr": list(range(rounds + 1)),
            "member_mechs": [2, 3][:rounds],
            "member_mech_p": [1.0] * rounds,
        },
        max_rounds=rounds,
        max_members=1,
        max_dummy=1,
    )
    static = np.full(N_VARS - N_P, STATIC, np.float32)
    all_cols = np.array([GAUGE_COL], np.int32)
    all_llr = np.zeros(1, np.float32)
    scratch = [np.zeros(N_VARS, np.float32) for _ in range(4)]
    decoding = np.zeros(N_VARS, np.uint8)
    out = [ctypes.c_int(0) for _ in range(3)]
    lib.checkserial_ladder_decode(
        *head,
        N_P,
        ctypes.addressof(graph[0]),
        sweep_scratch(rounds, 1, 1).ctypes.data_as(FLOAT_PTR),
        1,
        all_cols.ctypes.data_as(INT_PTR),
        all_llr.ctypes.data_as(FLOAT_PTR),
        static.ctypes.data_as(FLOAT_PTR),
        ctypes.c_float(blend),
        1,
        ctypes.c_float(damping),
        None,  # no correlation patches
        *(s.ctypes.data_as(FLOAT_PTR) for s in scratch),
        decoding.ctypes.data_as(UINT8_PTR),
        ctypes.byref(out[0]),
        ctypes.byref(out[1]),
        ctypes.byref(out[2]),
    )
    return scratch[1], out[0].value  # lam_lad, iterations


@pytest.mark.parametrize("damping", [1.0, 0.5])
def test_a_gauge_column_keeps_its_initial_prior_under_a_blend(damping: float) -> None:
    lam_blend, _ = _decode(0.5, damping=damping)
    lam_plain, _ = _decode(1.0, damping=damping)
    # the all-round column starts at its `all_llr` (0) and no sweep writes it
    assert lam_blend[GAUGE_COL] == 0.0 == lam_plain[GAUGE_COL]
    # the columns the sweep writes are blended toward the static prior
    assert not np.allclose(lam_blend[1:4], lam_plain[1:4])


def test_a_one_round_wire_is_an_unconditional_exclusion() -> None:
    """
    A wire of one round has no chain: its one member takes the exclusion's
    message, the prior factor at its member probability, and its other
    columns keep their channel prior.
    """
    lam, iters = _decode(1.0, rounds=1)
    assert iters > 0
    assert lam[2] == pytest.approx(np.log((1.0 - ONE_P) / ONE_P), rel=1e-6)
    assert lam[1] == 2.0 and lam[3] == 2.0
