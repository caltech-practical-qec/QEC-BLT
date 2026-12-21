"""
Full-shot tokenizer of a lifted-product code.

It lays out the feature columns of a shot and builds, once per context, the gather
index from a shot's detector and loss bits to them (`common.features`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .feature_layout import DynLayout
from .features import DET_STATES, SourceLayout, scatter_index
from .record_tables import AncillaMeasTable, DataReadouts, DetectorTable
from .support_maps import build_support_position_map, max_check_weight
from .token_maps import build_token_maps

if TYPE_CHECKING:
    from qec_atom.experiment import FullShotContext

    from .features import IntArray
    from .lp_structure.code_layout import LPCodeView

_EMPTY: npt.NDArray[np.int32] = np.empty(0, dtype=np.int32)
_NUM_TOKEN_TYPES = 3


class LPTokenizer:
    """
    Tokenizer for a whole memory experiment.

    Tokens are one per check, then one per observable (`tokens`). Features are the
    circuit segment of `DynLayout` (detector, ancilla loss and support loss columns),
    then the orbit one-hot, then the token-type one-hot; lossless mode has one fired
    column per detector and no loss segments.

    Args:
        view: Lifted-product code with the layout of `full_shot`.
        full_shot: The experiment's context; its tables date every detector, ancilla
            measurement and readout.
        lossless: Drop the loss segments and ignore `det_dirty`.

    Attributes:
        tokens: The token axis.
        source: The source layout of a shot's bits: the circuit's detectors and, when
            lossy, its measurements.
        feature_index: int64 `[num_tokens, feat_dim]`, the source position each
            feature cell copies (`features.FeatureGather`).

    Raises:
        ValueError: If the context and the code view disagree, or two source bits
            would write one feature cell.

    """

    def __init__(
        self,
        view: LPCodeView,
        full_shot: FullShotContext,
        lossless: bool = False,
    ) -> None:
        layout = view.layout
        self._lossless = lossless
        self.tokens = build_token_maps(view)

        self._detectors = DetectorTable.from_context(full_shot, layout)
        self._ancillas = AncillaMeasTable.from_context(full_shot, layout)
        self._readouts = DataReadouts.from_context(full_shot, layout)
        self._max_check_weight = max_check_weight(view)
        self._support_pos = self._build_support_positions(view)
        n_check = self.tokens.num_check_tokens
        check_orbits = self.tokens.all_orbit_idx[:n_check]
        n_check_orbit = int(check_orbits.max()) + 1 if n_check else 0

        self._dyn = DynLayout(
            num_rounds=layout.num_rounds,
            det_states=1 if lossless else DET_STATES.size,
            num_readouts=self._readouts.num_readouts,
            max_check_weight=self._max_check_weight,
            num_check_orbit=n_check_orbit,
            lossless=lossless,
        )

        num_orbit_onehot = int(self.tokens.all_orbit_idx.max()) + 1
        self._orbit_onehot_start = self._dyn.circuit_dim
        self._token_type_onehot_start = self._orbit_onehot_start + num_orbit_onehot
        self._feat_dim = self._token_type_onehot_start + _NUM_TOKEN_TYPES

        circuit = full_shot.circuit
        self._build_feature_index(circuit.num_detectors, circuit.num_measurements)

    @property
    def feat_dim(self) -> int:
        """Number of feature columns."""
        return self._feat_dim

    def _build_support_positions(self, view: LPCodeView) -> npt.NDArray[np.int32]:
        """Return int32 `[num_check_tokens, max_check_weight]` support positions."""
        if self._lossless or self._max_check_weight == 0:
            return np.full(
                (self.tokens.num_check_tokens, self._max_check_weight),
                -1,
                dtype=np.int32,
            )
        return build_support_position_map(view, self.tokens, self._max_check_weight)

    def _check_tokens_of(
        self, check_type: npt.NDArray[np.int32], check: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.int32]:
        """Map (check type, check index) pairs to check token indices."""
        offset = np.where(check_type == 0, 0, self.tokens.num_x_token)
        return (offset + check).astype(np.int32)

    def _build_feature_index(self, num_det: int, num_meas: int) -> None:
        """
        Set `source` and `feature_index`: the source cell each feature cell copies.

        A detector's state `s` writes column `det_base_col + s` of its check token, a
        lost ancilla measurement its ancilla-loss column, a lost readout the
        support-loss column of each check it supports, and every token reads ONE in
        its orbit and token-type one-hot columns.
        """
        source = SourceLayout(
            num_det, self._dyn.det_states, 0 if self._lossless else num_meas
        )
        orbit_idx = self.tokens.all_orbit_idx
        det = self._detectors
        det_tok = self._check_tokens_of(det.check_type, det.check)
        det_base_col = self._dyn.det_base_columns(
            orbit_idx[det_tok], det.round, det.check_type
        )
        if det.round.size > num_det:
            raise ValueError(
                f"the detector table has {det.round.size} rows and the circuit "
                f"{num_det} detectors"
            )
        states = np.arange(source.det_states)
        detectors = np.arange(det.round.size)[:, None]
        writes: list[tuple[IntArray, IntArray, IntArray | int]] = [
            (
                det_tok[:, None],
                det_base_col[:, None] + states,
                source.det_cell(detectors, states),
            )
        ]
        if not self._lossless:
            anc = self._ancillas
            meas_tok = self._check_tokens_of(anc.check_type, anc.check)
            meas_col = self._dyn.ancilla_columns(
                orbit_idx[meas_tok], anc.round, anc.check_type
            )
            writes.append((meas_tok, meas_col, source.meas_cell(anc.meas_idx)))
            writes.append(self._support_loss_writes(source))
        rows = np.arange(self.tokens.num_tokens)
        writes.append((rows, self._orbit_onehot_start + orbit_idx, source.one))
        writes.append(
            (rows, self._token_type_onehot_start + self.tokens.all_type_idx, source.one)
        )
        self.source = source
        self.feature_index = scatter_index(
            source, (self.tokens.num_tokens, self._feat_dim), writes
        )

    def _support_loss_writes(
        self, source: SourceLayout
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        """
        Index the support-loss segment.

        A lost readout measurement sets the column of the support position that reads
        it, on the token of each check it supports.

        Returns:
            The `(token, column, source position)` writes of the segment.

        """
        checks, support_pos = (
            a.astype(np.int32) for a in np.nonzero(self._support_pos >= 0)
        )
        data_pos = self._support_pos[checks, support_pos]
        orbits = self.tokens.all_orbit_idx[checks]
        meas_parts, tokens, columns = [_EMPTY], [_EMPTY], [_EMPTY]
        for index, readout in enumerate(self._readouts.readouts):
            meas = readout.meas_idx[data_pos]
            keep = meas >= 0
            meas_parts.append(meas[keep].astype(np.int32))
            tokens.append(checks[keep].astype(np.int32))
            columns.append(
                self._dyn.support_loss_columns(orbits[keep], index, support_pos[keep])
            )
        return (
            np.concatenate(tokens),
            np.concatenate(columns),
            source.meas_cell(np.concatenate(meas_parts)),
        )
