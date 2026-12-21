"""
Check supports and the support-position map of a lifted-product code.

Orders every check's support, as columns of the check matrices, so that support
position `p` names the same structural neighbor for all checks of one check orbit.
Reads only the check matrices and the Cayley table (`table[g, h] = index(g h)`); it
does not depend on how the base matrices were written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .lp_structure.code_layout import LPCodeView
    from .token_maps import TokenMaps


def max_check_weight(view: LPCodeView) -> int:
    """Return the largest row weight over `hx` and `hz`, or 0 when both are empty."""
    weights = [
        int(mat.sum(axis=1).max()) for mat in (view.hx, view.hz) if mat.shape[0] > 0
    ]
    return max(weights) if weights else 0


def _identity_index(cayley_table: npt.NDArray[Any]) -> int:
    """
    Return the identity element of the group.

    With `table[g, h] = index(g h)`, the identity `e` is the column with
    `table[g, e] = g` for every row `g`. The identity is two-sided, so this finds the
    same element as a row test.

    Raises:
        ValueError: If not exactly one column equals `(0, 1, ..., group_order - 1)`.

    """
    group_order = cayley_table.shape[0]
    arange = np.arange(group_order)
    cols = np.where((np.asarray(cayley_table) == arange[:, None]).all(axis=0))[0]
    if cols.size != 1:
        raise ValueError(
            f"expected exactly one identity column in the Cayley table, found "
            f"{cols.size}"
        )
    return int(cols[0])


def _block_elems(
    support_cols: npt.NDArray[Any], block: int, group_order: int
) -> set[int]:
    """Return the group elements of the support columns that fall in one LP block."""
    cols = support_cols[support_cols // group_order == block]
    return set(int(c % group_order) for c in cols)


def _detect_block_direction(
    locs: npt.NDArray[Any],
    check_group: npt.NDArray[Any],
    hc: npt.NDArray[Any],
    block: int,
    base_elems: npt.NDArray[Any],
    group_order: int,
    cayley_table: npt.NDArray[Any],
) -> str:
    """
    Return the side from which a check's group element acts on one LP block's support.

    For each check of the orbit (`locs`, rows of `hc`) with group element `g`, compares
    its support in the LP block with the translate of the identity check's support
    `base_elems`. `"left"` means the translate is `cayley_table[g, b]` (that is, g b)
    and `"right"` means `cayley_table[b, g]` (that is, b g), for `b` in `base_elems`.
    Returns `"left"` when both sides fit, as they do in an abelian group, since the two
    give the same map.

    Raises:
        ValueError: If neither side reproduces the support of some check.

    """
    left_ok = True
    right_ok = True
    for loc in locs:
        g = int(check_group[loc])
        actual = _block_elems(np.nonzero(hc[loc])[0], block, group_order)
        left_pred = set(int(x) for x in cayley_table[g, base_elems])
        right_pred = set(int(x) for x in cayley_table[base_elems, g])
        if left_pred != actual:
            left_ok = False
        if right_pred != actual:
            right_ok = False
        if not (left_ok or right_ok):
            raise ValueError(
                f"relative-support translation failed for data block {block}: "
                "neither left nor right action reproduces the check support"
            )
    return "left" if left_ok else "right"


def build_support_position_map(
    view: LPCodeView, tokens: TokenMaps, max_weight: int
) -> npt.NDArray[np.int32]:
    """
    Build the data position of every (check token, support position) pair.

    Within a check orbit, the identity check's support columns sorted by (data LP
    block, group element) fix the support positions. The check at group element `g`
    takes the translate of the identity check's `p`-th support element by `g`, on the
    side detected per data LP block. Columns are data positions,
    `block * group_order + element`. The support of check token `t` is row `t` of
    `hx` stacked on `hz`.

    Args:
        view: Code view whose `cayley_table` has `table[g, h] = index(g h)`.
        tokens: Token maps of the code; the check tokens lead the token axis.
        max_weight: Width of the result.

    Returns:
        int32 `[num_check_tokens, max_weight]`, -1 where an orbit's check weight is
        below `max_weight`.

    Raises:
        ValueError: If an orbit has no identity check, or neither side fits an LP block.

    """
    hc = np.vstack([view.hx, view.hz]).astype(np.uint8)
    group_order = view.group_order
    n_check_tokens = tokens.num_check_tokens
    cayley_table = np.asarray(view.cayley_table)
    e = _identity_index(cayley_table)

    check_orbit = tokens.all_orbit_idx[:n_check_tokens]
    check_group = tokens.all_group_idx[:n_check_tokens]

    support_pos = np.full((n_check_tokens, max_weight), -1, dtype=np.int32)

    for o in np.unique(check_orbit):
        locs = np.where(check_orbit == o)[0]
        base_in_orbit = np.where(check_group[locs] == e)[0]
        if base_in_orbit.size == 0:
            raise ValueError(f"orbit {o} has no identity check (group index {e})")
        base_loc = int(locs[base_in_orbit[0]])

        base_cols = np.sort(np.nonzero(hc[base_loc])[0])
        base_blocks = (base_cols // group_order).astype(np.int64)
        base_elems = (base_cols % group_order).astype(np.int64)
        sort_order = np.lexsort((base_elems, base_blocks))
        spec_block = base_blocks[sort_order]
        spec_elem = base_elems[sort_order]
        n_support_pos = sort_order.size

        direction: dict[int, str] = {}
        for block in np.unique(spec_block):
            block_base_elems = spec_elem[spec_block == block]
            direction[int(block)] = _detect_block_direction(
                locs,
                check_group,
                hc,
                int(block),
                block_base_elems,
                group_order,
                cayley_table,
            )

        for loc in locs:
            g = int(check_group[loc])
            for r in range(n_support_pos):
                block = int(spec_block[r])
                base_elem = int(spec_elem[r])
                if direction[block] == "left":
                    elem = int(cayley_table[g, base_elem])
                else:
                    elem = int(cayley_table[base_elem, g])
                support_pos[loc, r] = block * group_order + elem

    return support_pos
