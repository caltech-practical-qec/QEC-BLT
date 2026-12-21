"""
Token order and per-token group, orbit and type indices of the LP decoders.

The full-shot tokenizer and the window tokenizer share these maps: one token per
check (X checks, then Z checks, in check-matrix row order) followed by one per
observable. Each tokenizer holds them as its `tokens` attribute, and the models read
the token axis from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .lp_structure.code_layout import LPCodeView

__all__ = ["TokenMaps", "build_token_maps"]


@dataclass(frozen=True)
class TokenMaps:
    """
    Index arrays over the token axis, plus the token counts.

    Attributes:
        all_group_idx: int32 `[num_tokens]`, group element of each token; every
            observable token sits at element 0.
        all_orbit_idx: int32 `[num_tokens]`, check orbit of each token (X orbits, then Z
            orbits, then one per observable).
        all_type_idx: int32 `[num_tokens]`, token type: 0 X check, 1 Z check, 2
            observable.
        num_tokens: Number of tokens, `num_check_tokens + num_observables`.
        num_check_tokens: Number of check tokens; they lead the token axis.
        num_observables: Number of observable tokens.
        num_x_token: Number of X-check tokens; Z-check tokens start at this index.

    """

    all_group_idx: npt.NDArray[np.int32]
    all_orbit_idx: npt.NDArray[np.int32]
    all_type_idx: npt.NDArray[np.int32]
    num_tokens: int
    num_check_tokens: int
    num_observables: int
    num_x_token: int

    @property
    def obs_token_start(self) -> int:
        """Index of the first observable token, `num_check_tokens`."""
        return self.num_check_tokens


def build_token_maps(view: LPCodeView) -> TokenMaps:
    """
    Build the token maps of a lifted-product code in block order.

    Args:
        view: Code view whose check matrices hold whole group copies per orbit; it
            gives one observable token per observable.

    Raises:
        ValueError: If a check sector is not a whole number of group copies.

    """
    group_order = len(view.cayley_table)
    m_X, m_Z = int(view.hx.shape[0]), int(view.hz.shape[0])
    if m_X % group_order or m_Z % group_order:
        raise ValueError(
            f"the check sectors hold {m_X} X rows and {m_Z} Z rows, which are not "
            f"both multiples of the group order {group_order}; the code is not a "
            "lifted product in block order"
        )
    num_x_orbits, num_z_orbits = m_X // group_order, m_Z // group_order
    num_observables = view.num_observables

    num_x_token = m_X
    n_check_tokens = m_X + m_Z
    n_tokens = n_check_tokens + num_observables

    x_row = np.arange(m_X, dtype=np.int32)
    z_row = np.arange(m_Z, dtype=np.int32)

    all_group_idx = np.zeros(n_tokens, dtype=np.int32)
    all_orbit_idx = np.zeros(n_tokens, dtype=np.int32)
    all_type_idx = np.full(n_tokens, 2, dtype=np.int32)

    all_group_idx[:num_x_token] = x_row % group_order
    all_orbit_idx[:num_x_token] = x_row // group_order
    all_type_idx[:num_x_token] = 0

    all_group_idx[num_x_token:n_check_tokens] = z_row % group_order
    all_orbit_idx[num_x_token:n_check_tokens] = num_x_orbits + z_row // group_order
    all_type_idx[num_x_token:n_check_tokens] = 1

    all_orbit_idx[n_check_tokens:] = (
        num_x_orbits + num_z_orbits + np.arange(num_observables, dtype=np.int32)
    )

    return TokenMaps(
        all_group_idx=all_group_idx,
        all_orbit_idx=all_orbit_idx,
        all_type_idx=all_type_idx,
        num_tokens=n_tokens,
        num_check_tokens=n_check_tokens,
        num_observables=num_observables,
        num_x_token=num_x_token,
    )
