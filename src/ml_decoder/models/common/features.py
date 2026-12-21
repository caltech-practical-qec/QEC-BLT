"""
The feature tensor of a batch of shots as one gather from a vector of bits per shot.

Every feature cell is a copy of one bit of the shot, or a constant, so the features
are `features[b, t, f] = source[b, index[t, f]]` for a static `index`. The source
vector of a shot is laid out once, here (`SourceLayout`):

    [ detector cells: num_det * det_states | meas_lost: num_meas | ONE | ZERO ]

A lossless layout has one cell per detector (fired) and no measurement segment. A
lossy one has one cell per detector state of `DET_STATES`, cell `(e, s)` set when
`state[e] == DET_STATES[s]` for `state = fired + 2 * dirty`. Static cells (orbit and
token-type one-hots) read ONE and empty cells ZERO. Each tokenizer builds its index
at construction (`scatter_index`); `FeatureGather` holds it on the decoder's device
and maps the uploaded bits to the float32 features.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

__all__ = ["DET_STATES", "FeatureGather", "SourceLayout", "scatter_index"]

IntArray = npt.NDArray[np.integer]

#: The detector states a lossy layout one-hot encodes, `state = fired + 2 * dirty`:
#: fired, dirty, both. A quiet, clean detector (state 0) sets no cell.
DET_STATES = np.array([1, 2, 3], dtype=np.int8)


@dataclasses.dataclass(frozen=True)
class SourceLayout:
    """
    Positions of a shot's bits in its source vector.

    Attributes:
        num_det: Detector columns of a shot (`det_values` width).
        det_states: Cells per detector: 1 lossless (fired), `DET_STATES.size`
            lossy.
        num_meas: Measurement columns of a shot (`meas_lost` width); 0 lossless.

    """

    num_det: int
    det_states: int
    num_meas: int

    def det_cell(self, det: IntArray, state: IntArray | int) -> npt.NDArray[np.int64]:
        """Return the position of state `state` (0-based) of detector `det`."""
        return np.asarray(det, dtype=np.int64) * self.det_states + state

    def meas_cell(self, meas: IntArray) -> npt.NDArray[np.int64]:
        """Return the position of the loss flag of measurement `meas`."""
        return self.num_det * self.det_states + np.asarray(meas, dtype=np.int64)

    @property
    def one(self) -> int:
        """Position of the constant 1."""
        return self.num_det * self.det_states + self.num_meas

    @property
    def zero(self) -> int:
        """Position of the constant 0."""
        return self.one + 1


def scatter_index(
    layout: SourceLayout,
    shape: tuple[int, int],
    writes: list[tuple[IntArray, IntArray, IntArray | int]],
) -> npt.NDArray[np.int64]:
    """
    Build the gather index from the cells a scatter tokenizer writes.

    Args:
        layout: The source layout the positions refer to.
        shape: `(num_tokens, feat_dim)`.
        writes: `(token, column, position)` int arrays of equal length each: feature
            cell `(token, column)` reads source `position`. Unwritten cells read ZERO.

    Returns:
        int64 `[num_tokens, feat_dim]`.

    Raises:
        ValueError: If a cell is written twice, which a gather cannot express, or a
            cell or position lies out of range.

    """
    index = np.full(shape, layout.zero, dtype=np.int64)
    parts = [np.broadcast_arrays(*(np.asarray(a) for a in w)) for w in writes]
    tokens = np.concatenate([np.ravel(t) for t, _, _ in parts]).astype(np.int64)
    columns = np.concatenate([np.ravel(c) for _, c, _ in parts]).astype(np.int64)
    positions = np.concatenate([np.ravel(p) for _, _, p in parts]).astype(np.int64)
    if tokens.size and (
        tokens.min() < 0
        or tokens.max() >= shape[0]
        or columns.min() < 0
        or columns.max() >= shape[1]
        or positions.min() < 0
        or positions.max() > layout.zero
    ):
        raise ValueError("a feature cell or a source position lies out of range")
    flat = tokens * shape[1] + columns
    if np.unique(flat).size != flat.size:
        raise ValueError(
            "two source bits write one feature cell; the features are no gather"
        )
    index.reshape(-1)[flat] = positions
    return index


class FeatureGather(nn.Module):
    """
    Map a batch's uploaded bits to its float32 features on the index's device.

    Args:
        layout: The source layout of the index.
        index: int64 `[num_tokens, feat_dim]` from `scatter_index`.

    """

    index: torch.Tensor
    states: torch.Tensor
    constants: torch.Tensor

    def __init__(self, layout: SourceLayout, index: npt.NDArray[np.int64]) -> None:
        super().__init__()
        self.layout = layout
        self._shape = index.shape
        self.register_buffer(
            "index", torch.from_numpy(index.reshape(-1).copy()), persistent=False
        )
        self.register_buffer(
            "states",
            torch.from_numpy(DET_STATES.astype(np.uint8)),
            persistent=False,
        )
        self.register_buffer(
            "constants", torch.tensor([[True, False]]), persistent=False
        )

    def forward(
        self,
        det: torch.Tensor,
        dirty: torch.Tensor | None,
        lost: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Return the features of a batch.

        Args:
            det: bool `[n_shots, num_det]`, the (gauge-fixed) detector values.
            dirty: bool `[n_shots, num_det]`, or None; read by a lossy layout only.
            lost: bool `[n_shots, num_meas]`, or None; read by a lossy layout only.
                A missing flag array contributes nothing.

        Returns:
            float32 `[n_shots, num_tokens, feat_dim]`, contiguous.

        """
        layout = self.layout
        n_shots = det.shape[0]
        if layout.det_states == 1:
            cells = det
        else:
            state = det.to(torch.uint8)
            if dirty is not None:
                state = state + 2 * dirty.to(torch.uint8)
            cells = (state.unsqueeze(-1) == self.states).reshape(
                n_shots, layout.num_det * layout.det_states
            )
        parts = [cells]
        if layout.num_meas:
            parts.append(
                lost if lost is not None else det.new_zeros((n_shots, layout.num_meas))
            )
        parts.append(self.constants.expand(n_shots, 2))
        source = torch.cat(parts, dim=1).to(torch.float32)
        features = torch.index_select(source, 1, self.index)
        return features.view(n_shots, *self._shape)
