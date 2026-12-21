"""
Per-element rotation tables for GroupRoPE rotation slots.

Turns the unitary irreps of the group into the real orthogonal matrices that rotate a
slot of the query and key head dimension, one table per group element. Tables are
float32 `[group_order, slot_dim, slot_dim]`, indexed by the code view's element ordering
(Cayley convention `cayley_table[g, h] = index(g h)`). Slot kinds and dimensions come
from `slot_plan`; `group_rope.GroupRoPE` consumes the result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ml_decoder.models.common.slot_plan import SlotKind, is_real

_ORTHO_ATOL = 1e-4


def _assert_orthogonal(table: torch.Tensor, label: str) -> None:
    """
    Check that every matrix of a table is orthogonal.

    Raises:
        ValueError: If `max |R R^T - I|` exceeds 1e-4, which means the irrep is not
            unitary.

    """
    dense = table.to(torch.float64)
    gram = dense @ dense.transpose(-2, -1)
    err = float((gram - torch.eye(table.shape[-1], dtype=torch.float64)).abs().max())
    if err > _ORTHO_ATOL:
        raise ValueError(
            f"rotation table for {label} is not orthogonal (max |R R^T - I| = "
            f"{err:.3e}); the irrep is not unitary, so the score algebra does "
            f"not hold. Route it through irreps.unitarize_irrep."
        )


def _realify(mat: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Map `X + iY` to the float32 block matrix `[[X, -Y], [Y, X]]`, per element."""
    group_order, n = mat.shape[0], mat.shape[1]
    re = mat.real.astype(np.float32)
    im = mat.imag.astype(np.float32)
    result = np.zeros((group_order, 2 * n, 2 * n), dtype=np.float32)
    result[:, :n, :n] = re
    result[:, :n, n:] = -im
    result[:, n:, :n] = im
    result[:, n:, n:] = re
    return result


def _quotient_table(mat: npt.NDArray[Any], slot_dim: int) -> torch.Tensor:
    """
    Return the forward rotation table `R(g)` of one irrep.

    A 1-dimensional irrep `e^{i theta}` becomes the 2 x 2 rotation by theta, a real
    irrep is used as is, and a complex irrep is realified.

    Raises:
        ValueError: If a 1-dimensional irrep has an entry that is not of unit modulus.

    """
    group_order = mat.shape[0]
    d = mat.shape[1]

    result: npt.NDArray[Any]
    if d == 1:
        if not np.allclose(np.abs(mat[:, 0, 0]), 1.0, atol=1e-5):
            raise ValueError(
                "1D irrep entries must be unit modulus (e^{iθ}) to form a rotation"
            )
        result = np.zeros((group_order, slot_dim, slot_dim), dtype=np.float32)
        cos_a = mat[:, 0, 0].real.astype(np.float32)
        sin_a = mat[:, 0, 0].imag.astype(np.float32)
        result[:, 0, 0] = cos_a
        result[:, 0, 1] = -sin_a
        result[:, 1, 0] = sin_a
        result[:, 1, 1] = cos_a
    elif is_real(mat):
        result = mat.real.astype(np.float32)
    else:
        result = _realify(mat)

    return torch.from_numpy(result)


def precompute_rot_tables(
    irrep_matrices: dict[str, npt.NDArray[Any]],
    irrep_idx: int,
    slot_dim: int,
    kind: SlotKind,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the query and key rotation tables of one rotation slot.

    The `fwd` kind uses `R(g)` for both, `inv` uses its transpose `R(g)^T` for both, so
    the pair is the same object. The table is checked for orthogonality.

    Args:
        irrep_matrices: Unitary irreps `[group_order, dim, dim]` by name; `irrep_idx`
            indexes them in dictionary order.
        irrep_idx: Position of the irrep in `irrep_matrices`.
        slot_dim: Slot dimension from the slot plan.
        kind: `"fwd"` or `"inv"`.

    Returns:
        (q_table, k_table), each float32 `[group_order, slot_dim, slot_dim]`.

    Raises:
        ValueError: If `kind` is unknown or the table is not orthogonal.

    """
    mats = list(irrep_matrices.values())
    mat = mats[irrep_idx]

    if kind in ("fwd", "inv"):
        q_table = _quotient_table(mat, slot_dim)
        if kind == "inv":
            q_table = q_table.transpose(-2, -1).contiguous()
        k_table = q_table
    else:
        raise ValueError(f"unknown slot kind: {kind!r}")

    _assert_orthogonal(q_table, f"{kind} slot on irrep {irrep_idx}")
    return q_table, k_table
