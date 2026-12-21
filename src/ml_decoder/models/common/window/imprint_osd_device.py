r"""
OSD-CS of the imprint OSD in a fixed sequence of tensor operations on every row.

OSD-CS finds low-cost flips $x$ with $K x = s$ over GF(2), a column costing
$\log((1 - p) / p)$ for its flip probability $p$. Columns are scanned in decreasing
$p$ (earlier index first among equals): a column independent of the ones before is a
pivot, and the first `osd_order` others are free. The candidates are the pivots
alone, each free column, and each pair of free columns, each completed by the pivots
that reach the syndrome; the first minimum-cost candidate wins. Run eagerly, the
result matches that scan bit for bit; compiled, an exact cost tie can go to another
minimum.

$K$ has at most 16 rows, so a column is one integer and the elimination takes one
step per row of $K$, not per column. A row with a zero syndrome gets no flips, so
every row runs with no branch on its data. `torch.linalg.lu` does not serve: it
works over the reals and pivots by magnitude, not over GF(2) in reliability order.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from qec_atom.codes import gf2

__all__ = ["DeviceOsdCs", "flip_probabilities"]

#: Rows a check matrix may have: a column and its pivot set share one int64.
MAX_ROWS = 16
_RESIDUE = (1 << MAX_ROWS) - 1

# The OSD's prior clips p = sigmoid(-|logit|) to [P_MIN, 0.5 - P_MIN], where every
# cost is finite and positive.
_P_MIN = 1e-9


def flip_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """
    Return the probability that each thresholded logit is wrong, as the OSD reads it.

    Args:
        logits: float32 `[n_rows, n_columns]`.

    Returns:
        float64 `[n_rows, n_columns]` in `[1e-9, 0.5 - 1e-9]`.

    """
    return torch.sigmoid(-logits.double().abs()).clamp(_P_MIN, 0.5 - _P_MIN)


class DeviceOsdCs(nn.Module):
    """
    Minimum-cost flips with `check @ flips = syndrome (mod 2)`, by OSD-CS.

    Every buffer is non-persistent.

    Args:
        check: bool `[n_rows, n_columns]` with independent rows, at most 16.
        osd_order: Number of leading non-pivot columns the sweep flips one or two of.

    Raises:
        ValueError: If `osd_order` is negative, or `check` does not have 1 to 16
            independent rows.

    """

    columns: torch.Tensor
    row_bit: torch.Tensor
    free_rank: torch.Tensor
    column: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor

    def __init__(self, check: npt.NDArray[np.bool_], osd_order: int) -> None:
        super().__init__()
        n_rows, n_columns = check.shape
        if osd_order < 0:
            raise ValueError(f"osd_order must be non-negative, got {osd_order}")
        if not 1 <= n_rows <= MAX_ROWS:
            raise ValueError(
                f"the check matrix has {n_rows} rows; between 1 and {MAX_ROWS} are "
                "supported"
            )
        if gf2.rank(check) != n_rows:
            raise ValueError("the rows of the check matrix must be independent")
        self._n_rows = n_rows
        # Every pivot is a column, so `n_columns - n_rows` columns are none.
        n_free = min(osd_order, n_columns - n_rows)
        row_bit = np.arange(n_rows, dtype=np.int64)
        above, below = np.triu_indices(n_free, k=1)
        alone = np.arange(n_free)
        none = np.full(1 + n_free, n_free)
        buffers = {
            "columns": (check.astype(np.int64) << row_bit[:, None]).sum(axis=0),
            "row_bit": row_bit,
            "free_rank": alone,
            "column": np.arange(n_columns)[:, None],
            # A candidate flips free columns `first` and `second`; `n_free` is none.
            "first": np.concatenate([none[:1], alone, above]),
            "second": np.concatenate([none, below]),
        }
        for name, array in buffers.items():
            self.register_buffer(
                name, torch.from_numpy(array.astype(np.int64)), persistent=False
            )

    def forward(self, syndrome: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """
        Solve each row.

        Args:
            syndrome: bool `[n_shots, n_rows]`, the parities to reach.
            logits: float32 `[n_shots, n_columns]`; a column costs
                `log((1 - p) / p)` to flip, `p` its `flip_probabilities`.

        Returns:
            bool `[n_shots, n_columns]`, the bits to flip.

        """
        n_rows = self._n_rows
        n_columns = logits.shape[1]
        p = flip_probabilities(logits)
        cost = torch.log((1.0 - p) / p)
        order = torch.sort(p, dim=1, descending=True, stable=True).indices

        # Slot j of `state` is the j-th most likely column, the last slot the
        # syndrome: the residue in the low bits, the pivots XORed in above them.
        target = (syndrome.to(torch.int64) << self.row_bit).sum(dim=1, keepdim=True)
        state = torch.cat([self.columns[order], target], dim=1)
        pivot_slots = []
        for k in range(n_rows):
            live = (state[:, :n_columns] & _RESIDUE) != 0
            slot = live.to(torch.uint8).argmax(dim=1, keepdim=True)
            pivot = state.gather(1, slot)
            holds = (state & pivot & -pivot) != 0
            state = torch.where(holds, state ^ pivot ^ (1 << (MAX_ROWS + k)), state)
            pivot_slots.append(slot)
        pivots = torch.cat(pivot_slots, dim=1)
        summed = state >> MAX_ROWS

        # The pivot slots increase, and `pivots[k] - k` slots before pivot k are no
        # pivots, so the a-th such slot follows the pivots with `pivots[k] - k <= a`.
        before = (pivots - self.row_bit).unsqueeze(1) <= self.free_rank.unsqueeze(1)
        free = self.free_rank + before.sum(dim=2)
        chosen_columns = order.gather(1, torch.cat([pivots, free], dim=1))
        chosen_cost = cost.gather(1, chosen_columns)
        free_cost = F.pad(chosen_cost[:, n_rows:], (0, 1))
        free_summed = F.pad(summed.gather(1, free), (0, 1))

        used = (
            summed[:, n_columns:]
            ^ free_summed[:, self.first]
            ^ free_summed[:, self.second]
        )
        total = cost.new_zeros(used.shape)
        for k in range(n_rows):
            total = total + torch.where(
                ((used >> k) & 1) != 0, chosen_cost[:, k : k + 1], 0.0
            )
        total = total + free_cost[:, self.first] + free_cost[:, self.second]
        best = total.argmin(dim=1, keepdim=True)

        flip_pivots = ((used.gather(1, best) >> self.row_bit) & 1) != 0
        flip_free = (self.free_rank == self.first[best]) | (
            self.free_rank == self.second[best]
        )
        flip = torch.cat([flip_pivots, flip_free], dim=1)
        chosen = chosen_columns.unsqueeze(1) == self.column
        return (chosen & flip.unsqueeze(1)).any(dim=2)
