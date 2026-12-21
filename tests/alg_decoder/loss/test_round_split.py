"""
`loss.correlation`'s round split against the DEM tools' ladder numbers.

Under correlation patches the decoder recomputes each piece's round prior,
member and empty probabilities, a second copy of the DEM tools' rule. Summed
over the pieces, P(round), P(round and a member) and P(round and no member) must
equal the DEM round's, on every chain round of the gross144 r12 memory DEM.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.loss import correlation as C


@pytest.fixture(scope="module")
def dem() -> DemContext:
    """
    The gross144 r12 one-bit memory's DEM, its ladder numbers computed in this
    process (`decode_contexts.memory_dem`), not read from a stored file.
    """
    from decode_contexts import memory_dem

    return memory_dem(12)


def _chain_rounds(dem: DemContext) -> Iterator[int]:
    """The rounds of the wires of two or more rounds, with a prior."""
    rounds = np.diff(np.asarray(dem.round_ptr))
    wire = np.repeat(np.arange(rounds.size), rounds)
    for r in range(len(dem.round_P)):
        if rounds[wire[r]] >= 2 and dem.round_P[r] > 0:
            yield r


def _split(
    dem: DemContext, r: int, pieces: list[list[C._Part]]
) -> tuple[npt.NDArray[np.float64], list[npt.NDArray[np.float64]], C._Builder]:
    """DEM round r split into `pieces`: each piece's P, members' p, the arrays."""
    out = C._Builder()
    C._split_round(dem, r, pieces, out)
    ptr = out.member_ptr
    member_p = np.asarray(out.member_p)
    return (
        np.asarray(out.round_P),
        [member_p[ptr[k] : ptr[k + 1]] for k in range(len(pieces))],
        out,
    )


def test_a_round_split_into_one_piece_keeps_the_dem_s_numbers(
    dem: DemContext,
) -> None:
    for r in _chain_rounds(dem):
        m0, m1 = int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])
        P, (member_p,), out = _split(dem, r, [C._parts(dem, r, set(), set())])
        np.testing.assert_allclose(P, [dem.round_P[r]], rtol=1e-12)
        np.testing.assert_allclose(member_p, dem.member_p[m0:m1], rtol=1e-12)
        np.testing.assert_allclose(
            out.member_mech_p,
            dem.member_mech_p[dem.member_mech_ptr[m0] : dem.member_mech_ptr[m1]],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            out.round_p_empty, [dem.round_p_empty[r]], rtol=1e-12
        )


def test_the_pieces_of_a_round_keep_its_joint_masses(dem: DemContext) -> None:
    """
    Split at the first cell boundary and inside the first multi-location member
    cell; a member wholly in one piece keeps its own joint probability.
    """
    cut = 0
    for r in _chain_rounds(dem):
        m0, m1 = int(dem.member_ptr[r]), int(dem.member_ptr[r + 1])
        P_r = float(dem.round_P[r])
        joint = P_r * np.asarray(dem.member_p[m0:m1], dtype=np.float64)
        parts = C._parts(dem, r, set(), set())
        splits = [[parts[:1], parts[1:]]] if len(parts) >= 2 else []
        inside = next(
            (p.locs[1] for p in parts if len(p.locs) >= 2 and not p.pre), None
        )
        if inside is not None:
            splits.append(C._pieces(C._parts(dem, r, {inside}, set()), {inside}))
        for pieces in splits:
            P, member_p, out = _split(dem, r, pieces)
            empty = np.asarray(out.round_p_empty)
            got = np.concatenate([P[k] * member_p[k] for k in range(len(pieces))])
            assert abs(P.sum() - P_r) <= 1e-12 * P_r, r
            assert abs(got.sum() - joint.sum()) <= 1e-12 * P_r, r
            assert abs(P @ empty - P_r * dem.round_p_empty[r]) <= 1e-12 * P_r, r
            if got.size == joint.size:  # no member cut: each its own
                np.testing.assert_allclose(got, joint, rtol=1e-9, atol=1e-12 * P_r)
            cut += got.size > joint.size
    assert cut  # a member was cut across pieces


def test_the_empty_probability_floor_is_the_dem_tools() -> None:
    """`correlation.P_EMPTY_FLOOR` is the floor `members` puts on a round's."""
    from alg_decoder.dem_tools.map_to_context import members

    tree = ast.parse(inspect.getsource(members.members))
    floors = [
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "max"
        and len(node.args) == 2
        and isinstance(node.args[1], ast.Constant)
        and ast.unparse(node.args[0]).startswith("1.0 - round_total")
    ]
    assert floors == [C.P_EMPTY_FLOOR]
