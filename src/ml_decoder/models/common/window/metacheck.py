"""
Metachecks of a code on the detectors of one round.

A metacheck is a left-kernel vector $y$ of a check matrix ($y H_X = 0$ or
$y H_Z = 0$). Since data errors cancel over $y$ and measurement errors cancel between
consecutive rounds, every valid next imprint of a window has the same parity over a
metacheck as the XOR of the commit region's detector rounds (incoming imprint
applied): `basis @ next_imprint == parity`, the relation the imprint OSD enforces.
It holds for gauge-fixed values as well; this package assumes it and does not check
it.

The metachecks used are all left-kernel vectors of the lowest weights that together
span the kernel, so the set is closed under the code's automorphisms; a code with
independent checks has none. The imprint OSD uses one basis of them
(`imprint_metacheck_basis`), on the live imprint rounds only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from qec_atom.codes import gf2

_MAX_KERNEL_DIM = 20


def _lightest_spanning_metachecks(
    h: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """
    Return every left-kernel vector of the lowest weights that span the kernel.

    Args:
        h: bool `[n_checks, n_qubits]` code check matrix of one type.

    Returns:
        bool `[n_metachecks, n_checks]`, lightest first.

    Raises:
        ValueError: If the left kernel is too large to enumerate.

    """
    basis = gf2.kernel_basis(np.asarray(h).T).astype(np.uint8)
    dim = basis.shape[0]
    if dim == 0:
        return np.zeros((0, basis.shape[1]), dtype=bool)
    if dim > _MAX_KERNEL_DIM:
        raise ValueError(
            f"the left kernel of this {h.shape[0]}-check matrix has dimension "
            f"{dim}; enumerating its 2**{dim} vectors for the lightest spanning "
            f"metachecks is capped at dimension {_MAX_KERNEL_DIM}"
        )
    codes = np.arange(1, 2**dim, dtype=np.int64)
    coeffs = ((codes[:, None] >> np.arange(dim)) & 1).astype(np.uint8)
    vectors = gf2.parity_product(sp.csr_matrix(coeffs), basis).astype(np.uint8)
    weights = vectors.sum(axis=1)
    for weight in np.unique(weights):
        chosen = vectors[weights <= weight]
        if gf2.rank(chosen) == dim:
            order = np.argsort(chosen.sum(axis=1), kind="stable")
            return np.asarray(chosen[order], dtype=np.bool_)
    raise AssertionError("the whole kernel always spans itself")


def metacheck_rows(
    hx: npt.NDArray[np.bool_],
    hz: npt.NDArray[np.bool_],
    det_of_token: npt.NDArray[Any],
) -> npt.NDArray[np.bool_]:
    """
    Place the metachecks of both check types on the detectors of one round.

    Check token `t` is row `t` of `hx` for `t < m_X` and row `t - m_X` of `hz`
    otherwise, the tokenizer's layout.

    Args:
        hx: bool `[m_X, n_qubits]` X code check matrix.
        hz: bool `[m_Z, n_qubits]` Z code check matrix.
        det_of_token: int `[m_X + m_Z]`, the detector within a round of each check
            token.

    Returns:
        bool `[n_metachecks, m_X + m_Z]`, X metachecks first; row `m` marks the
        detectors of metacheck `m`.

    Raises:
        ValueError: If a left kernel is too large to enumerate.

    """
    on_tokens = np.concatenate(
        [
            np.pad(_lightest_spanning_metachecks(hx), ((0, 0), (0, hz.shape[0]))),
            np.pad(_lightest_spanning_metachecks(hz), ((0, 0), (hx.shape[0], 0))),
        ]
    )
    rows = np.zeros_like(on_tokens)
    rows[:, np.asarray(det_of_token)] = on_tokens
    return rows


def imprint_metacheck_basis(
    metachecks: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """
    Return an independent row basis of the metachecks of the next imprint.

    Any basis of the row space gives the imprint OSD the same feasible set and
    solution, so the reduced row echelon form is used.

    Args:
        metachecks: bool `[n_metachecks, imprint_width]`, e.g.
            `WindowLPTokenizer.metachecks`.

    Returns:
        bool `[rank, imprint_width]`.

    """
    if metachecks.shape[0] == 0:
        return np.zeros((0, metachecks.shape[1]), dtype=np.bool_)
    reduced, pivots = gf2.rref(metachecks)
    return np.asarray(reduced[: len(pivots)], dtype=np.bool_)
