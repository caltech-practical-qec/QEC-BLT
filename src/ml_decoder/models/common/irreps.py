"""
The irreps GroupRoPE rotates by, loaded from the group dumps beside a code file.

`load_irreps` finds the group dump whose multiplication table equals the code view's
Cayley table, makes each of its irreps unitary (`unitarize_irrep`) and sorts them
(`sort_irreps_by_freq`). The trained weights depend on the irreps, their order and
their values. Nothing here runs GAP: a code over a group without a dump needs its
dump built in QEC-Atom first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from qec_atom.codes.group_algebra import GroupAlgebra

__all__ = ["group_dump_dir", "load_irreps", "sort_irreps_by_freq", "unitarize_irrep"]

_UNITARY_ATOL = 1e-10
_NEW_GROUP = (
    "a code over another group needs its group dump there: build it with "
    "QEC-Atom's scripts/group_dump.g and scripts/pack_group_dump.py"
)


def group_dump_dir(code_path: str | Path) -> Path:
    """
    Return the directory of the group dumps of a code file.

    The code file `<dir>/codes/<name>.npz` has its group dumps in `<dir>/groups/`, as
    in QEC-Atom's `data/`. The path is not resolved.

    Args:
        code_path: The code's `.npz`, e.g. a config's `code_path`.

    Returns:
        `<dir>/groups`.

    """
    return Path(code_path).parent.parent / "groups"


def unitarize_irrep(
    mat: npt.NDArray[Any], atol: float = _UNITARY_ATOL
) -> npt.NDArray[Any]:
    """
    Change the basis of an irrep so that every matrix is unitary.

    Applies Weyl's similarity transform `H^(1/2) rho(g) H^(-1/2)` with
    `H = mean_g rho(g)^dagger rho(g)`, which keeps the group law, the character and the
    Frobenius-Schur indicator. An irrep whose `H` is within `atol` of the identity is
    returned unchanged.

    Args:
        mat: Irrep matrices, complex `[group_order, dim, dim]`.
        atol: Tolerance on `max |H - I|` for treating the irrep as already unitary.

    Raises:
        ValueError: If `H` is singular, so the input is not a representation.

    """
    d = mat.shape[1]
    gram = np.einsum("gji,gjk->ik", mat.conj(), mat) / mat.shape[0]
    if np.abs(gram - np.eye(d)).max() <= atol:
        return mat

    eigvals, eigvecs = np.linalg.eigh(gram)
    if eigvals.min() <= atol * max(float(eigvals.max()), 1.0):
        raise ValueError(
            f"Gram operator is singular (min eigenvalue {eigvals.min():.3e}); "
            f"the input is a degenerate matrix family, not a representation"
        )

    root = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.conj().T
    root_inv = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
    return np.asarray(
        np.einsum("ij,gjk,kl->gil", root, mat, root_inv), dtype=np.complex128
    )


def sort_irreps_by_freq(
    irrep_matrices: dict[str, npt.NDArray[Any]],
    generator_indices: list[int],
) -> dict[str, npt.NDArray[Any]]:
    """
    Sort irreps by increasing generator frequency and drop conjugate partners.

    The frequency of an irrep at a generator is `(1 - Re tr(rho(g)) / dim) / 2`. Irreps
    are ordered by the largest frequency over the generators, then by their sum, then by
    label. Each irrep whose entrywise conjugate is another irrep of the same shape loses
    that partner.

    Args:
        irrep_matrices: Complex `[group_order, dim, dim]` matrices per irrep label.
        generator_indices: Group element indices of the generators.

    Returns:
        The irreps in sorted order, keyed by their original labels.

    """

    def _freq_vec(mat: npt.NDArray[Any]) -> tuple[float, ...]:
        d = mat.shape[1]
        return tuple(
            (1.0 - float(np.real(np.trace(mat[g_idx]))) / d) / 2.0
            for g_idx in generator_indices
        )

    sorted_keys = sorted(
        irrep_matrices,
        key=lambda k: (
            max(_freq_vec(irrep_matrices[k])),
            sum(_freq_vec(irrep_matrices[k])),
            k,
        ),
    )

    result_keys: list[str] = []
    used: set[str] = set()
    for k in sorted_keys:
        if k in used:
            continue
        result_keys.append(k)
        used.add(k)
        mat = irrep_matrices[k]
        for k2 in sorted_keys:
            m2 = irrep_matrices[k2]
            if (
                k2 not in used
                and m2.shape == mat.shape
                and np.allclose(m2, mat.conj(), atol=1e-8)
            ):
                used.add(k2)
                break

    return {k: irrep_matrices[k] for k in result_keys}


def load_irreps(
    cayley_table: npt.NDArray[np.uint32],
    group_dir: str | Path,
) -> dict[str, npt.NDArray[np.complex128]]:
    """
    Return the sorted unitary irreps of a code's group, from its group dump.

    Args:
        cayley_table: uint32 `[group_order, group_order]` with
            `table[g, h] = index(g h)`, e.g. `LPCodeView.cayley_table`.
        group_dir: Directory of the group dumps to search, e.g.
            `group_dump_dir(config.code_path)`.

    Returns:
        complex128 unitary `[group_order, dim, dim]` irrep matrices per label (the
        irrep's position in GAP's list, as a string), sorted by `sort_irreps_by_freq`
        at the group dump's minimal generating set, conjugate partners dropped.

    Raises:
        ValueError: If no group dump in `group_dir` has this table, or it lacks
            irreps or a minimal generating set.

    """
    try:
        group = GroupAlgebra.from_table(cayley_table, directory=group_dir)
    except ValueError as e:
        raise ValueError(
            f"no group dump in {group_dir} has the Cayley table of this code's group "
            f"(|G| = {len(cayley_table)}); {_NEW_GROUP}"
        ) from e
    if group.irreps is None or group.minimal_generating_set is None:
        raise ValueError(
            f"the group dump of {group.expression} ({group.ordering}) in {group_dir} "
            f"holds no irreps or no minimal generating set; {_NEW_GROUP}"
        )
    unsorted = {str(i): unitarize_irrep(rho) for i, rho in enumerate(group.irreps)}
    generators = [int(g) for g in group.minimal_generating_set]
    return sort_irreps_by_freq(unsorted, generators)
