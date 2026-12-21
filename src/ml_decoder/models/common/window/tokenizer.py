"""
Tokenizer of one body window for the window decoders.

Lays out the features of a window on the token axis
`[X checks | Z checks | observables]` (`common.token_maps`) and builds the gather
index from the window's detector values, and on a lossy memory its dirty flags and
loss flags, to them (`common.features`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..features import DET_STATES, SourceLayout, scatter_index
from ..support_maps import build_support_position_map, max_check_weight
from ..token_maps import build_token_maps
from .metacheck import metacheck_rows
from .unit_measurements import UnitMeasurements

if TYPE_CHECKING:
    from qec_atom.experiment.window_context import BlockContext, WindowContext

    from ..features import IntArray
    from ..lp_structure.code_layout import LPCodeView

Int32Array = npt.NDArray[np.int32]


class WindowLPTokenizer:
    """
    Features of one body window on the check tokens of a code.

    Each check token carries one detector feature per window round (three on a lossy
    memory), then the loss segments, then a static orbit one-hot; observable tokens
    hold only their orbit one-hot.

    Args:
        view: Code view with the layout of the memory.
        window: The window context; its body block gives the unit's layout.
        commit_units, buffer_units: Units of the commit region and of the buffer.
        window_span: Units an imprint covers (QEC-Atom's `window_span`).
        lossless: False to add the dirty-detector states and the two loss segments.

    Attributes:
        tokens: The token axis.
        source: The source layout of a window's bits: `window_units` units of
            detectors and, when lossy, of measurements.
        feature_index: int64 `[num_tokens, feat_dim]`, the source position of each
            feature cell (`features.FeatureGather`).

    Raises:
        ValueError: If the window layout is invalid, the full rounds' detectors do
            not map one-to-one onto the check tokens, or a left kernel is too large
            to enumerate the metachecks.

    """

    def __init__(
        self,
        view: LPCodeView,
        window: WindowContext,
        commit_units: int,
        buffer_units: int,
        window_span: int = 1,
        lossless: bool = True,
    ) -> None:
        if window_span < 1:
            raise ValueError(f"window_span must be at least 1, got {window_span}")
        if commit_units < window_span:
            raise ValueError(
                f"commit_units must be at least the imprint span {window_span}, "
                f"got {commit_units}; a shorter commit region would make the "
                "outgoing imprint depend on units an earlier window committed"
            )
        if buffer_units < 0:
            raise ValueError(f"buffer_units must be non-negative, got {buffer_units}")

        self._commit_units = commit_units
        self._buffer_units = buffer_units
        self._window_units = commit_units + buffer_units
        self._window_span = window_span
        self._lossless = lossless
        self._unit_rounds = int(window.structure.unit_rounds)
        self._num_window_rounds = self._window_units * self._unit_rounds

        self.tokens = build_token_maps(view)
        n_check = self.tokens.num_check_tokens

        self._token_of_det = self._build_det_map(window.body)
        self._det_of_token = np.empty(n_check, dtype=np.int32)
        self._det_of_token[self._token_of_det] = np.arange(
            self._token_of_det.size, dtype=np.int32
        )
        self._live_imprint_rounds = self._build_live_imprint_rounds(window.body)
        self._metachecks = self._build_metachecks(view)

        self._unit_meas = (
            None
            if lossless
            else UnitMeasurements.from_block(
                window.body,
                view.layout,
                self._unit_rounds,
                self.tokens.num_x_token,
                n_check,
            )
        )
        det_states = 1 if lossless else DET_STATES.size
        self._ancilla_loss_start = self._num_window_rounds * det_states
        self._support_loss_start = self._ancilla_loss_start + (
            0 if lossless else self._num_window_rounds
        )
        det_gather, anc_gather, support_loss_gather = self._build_gathers(view)
        self._orbit_onehot_start = (
            self._support_loss_start + support_loss_gather.shape[1]
        )
        self._feat_dim = (
            self._orbit_onehot_start + int(self.tokens.all_orbit_idx.max()) + 1
        )
        self.source = SourceLayout(
            self._window_units * self.num_det_unit,
            det_states,
            0 if self._unit_meas is None else self._window_units * self.num_meas_unit,
        )
        self.feature_index = self._build_feature_index(
            det_gather, anc_gather, support_loss_gather
        )

    def _round_offsets(
        self, unit_width: int, round_width: int
    ) -> npt.NDArray[np.int32]:
        """Return the column offset of each window round, int32 `[n_window_rounds]`."""
        units: npt.NDArray[np.signedinteger[Any]] = np.repeat(
            np.arange(self._window_units), self._unit_rounds
        )
        rounds: npt.NDArray[np.signedinteger[Any]] = np.tile(
            np.arange(self._unit_rounds), self._window_units
        )
        return (units * unit_width + rounds * round_width).astype(np.int32)

    def _build_gathers(
        self, view: LPCodeView
    ) -> tuple[Int32Array, Int32Array, Int32Array]:
        """
        Return the gather of each feature segment into its input array.

        Each gather is int32 `[n_check_tokens, columns]`: the detector column of each
        window round, the `meas_lost` column of each round's ancilla, and of each
        support position of each readout. An entry that names no measurement (no
        ancilla that round, a padded support position) is one past the last
        `meas_lost` column.
        """
        n_check = self.tokens.num_check_tokens
        det_gather = (
            self._det_of_token[:, None]
            + self._round_offsets(self.num_det_unit, n_check)[None, :]
        ).astype(np.int32)
        empty = np.empty((n_check, 0), dtype=np.int32)
        if self._unit_meas is None:
            return det_gather, empty, empty
        pad = self._window_units * self._unit_meas.num_meas_unit
        units = (
            np.arange(self._window_units, dtype=np.int32)
            * self._unit_meas.num_meas_unit
        )
        ancilla = np.tile(self._unit_meas.ancilla, (1, self._window_units))
        anc_gather = np.where(
            ancilla >= 0, ancilla + np.repeat(units, self._unit_rounds), pad
        ).astype(np.int32)

        readouts = self._unit_meas.readouts
        if readouts.shape[0] == 0:
            return det_gather, anc_gather, empty
        support_pos = build_support_position_map(
            view, self.tokens, max_check_weight(view)
        )
        per_readout = readouts[:, np.maximum(support_pos, 0)].transpose(1, 0, 2)
        per_readout = np.where(support_pos[:, None, :] >= 0, per_readout, -1)
        by_unit = per_readout[:, None, :, :] + units[None, :, None, None]
        support_loss_gather = (
            np.where(per_readout[:, None, :, :] >= 0, by_unit, pad)
            .reshape(n_check, -1)
            .astype(np.int32)
        )
        return det_gather, anc_gather, support_loss_gather

    def _build_feature_index(
        self,
        det_gather: Int32Array,
        anc_gather: Int32Array,
        support_loss_gather: Int32Array,
    ) -> npt.NDArray[np.int64]:
        """
        Return the source position each feature cell copies.

        A check token reads, per window round, its detector's cells (state `s` of
        round `r` in column `r * det_states + s`), then its ancilla-loss and
        support-loss gathers, a padded entry reading ZERO; every token reads ONE in
        its orbit one-hot column.
        """
        source = self.source
        writes: list[tuple[IntArray, IntArray, IntArray | int]]
        checks = np.arange(self.tokens.num_check_tokens)[:, None]
        states = np.arange(source.det_states)
        rounds = np.arange(self._num_window_rounds)[:, None]
        writes = [
            (
                checks[:, :, None],
                (rounds * source.det_states + states)[None],
                source.det_cell(det_gather[:, :, None], states),
            )
        ]
        for start, gather in (
            (self._ancilla_loss_start, anc_gather),
            (self._support_loss_start, support_loss_gather),
        ):
            positions = np.where(
                gather < source.num_meas, source.meas_cell(gather), source.zero
            )
            writes.append((checks, start + np.arange(gather.shape[1]), positions))
        tokens = np.arange(self.tokens.num_tokens)
        writes.append(
            (tokens, self._orbit_onehot_start + self.tokens.all_orbit_idx, source.one)
        )
        return scatter_index(source, (self.tokens.num_tokens, self._feat_dim), writes)

    def _build_live_imprint_rounds(self, body: BlockContext) -> npt.NDArray[np.bool_]:
        """
        Return which rounds of the next imprint a commit region can reach.

        Imprint round `s = p + k * unit_rounds` is live when a detector at position
        `p` of a body unit reads a measurement taken before the imprint that holds it
        `k` units in begins. On a standard memory every round is live; on a
        teleportation memory only the round that reads the teleportation readout is.

        A body-block measurement `m` lies `m // num_meas_unit` units back (negative:
        an earlier unit) in the round of measurement `m % num_meas_unit`. Only full
        rounds, those with a detector per check token, count.

        Returns:
            bool `[imprint_rounds]`.

        """
        meas_round = _unit_measurement_rounds(body)
        num_meas_unit = meas_round.size
        rounds, counts = np.unique(
            [d.round for d in body.detectors], return_counts=True
        )
        full = set(rounds[counts == self.tokens.num_check_tokens].tolist())
        live = np.zeros(self.imprint_rounds, dtype=np.bool_)
        for detector in body.detectors:
            if detector.round not in full:
                continue
            meas = np.asarray(detector.meas, dtype=np.int64)
            units_back, within = np.divmod(meas, num_meas_unit)
            first_read = int(
                (units_back * self._unit_rounds + meas_round[within]).min()
            )
            for k in range(self._window_span):
                if first_read < -k * self._unit_rounds:
                    live[detector.round + k * self._unit_rounds] = True
        return live

    def _build_metachecks(self, view: LPCodeView) -> npt.NDArray[np.bool_]:
        """
        Return the metachecks on every live round of the next imprint.

        Returns:
            bool `[n_live_rounds * n_metachecks, imprint_width]`, one block of rows
            per live imprint round, each zero outside its round.

        """
        base = metacheck_rows(view.hx, view.hz, self._det_of_token)
        n_meta, width = base.shape[0], self.tokens.num_check_tokens
        live = np.flatnonzero(self._live_imprint_rounds)
        metachecks = np.zeros(
            (live.size * n_meta, self.imprint_rounds * width), dtype=np.bool_
        )
        for i, r in enumerate(live):
            rows = slice(i * n_meta, (i + 1) * n_meta)
            metachecks[rows, r * width : (r + 1) * width] = base
        return metachecks

    def _build_det_map(self, body: BlockContext) -> npt.NDArray[np.int32]:
        """
        Return `token_of_det`, int32 `[n_check_tokens]`, from the body block.

        Only full rounds of the body unit, those with exactly `n_check_tokens`
        detectors, are used.

        Raises:
            ValueError: If no round is full, two full rounds order their detectors
                differently, or the map is not a bijection onto the check tokens.

        """
        detectors = body.detectors
        n_check, num_x_token = self.tokens.num_check_tokens, self.tokens.num_x_token
        rounds_of = np.array([info.round for info in detectors], dtype=np.int32)
        tokens = np.array(
            [
                (0 if info.check_type == "X" else num_x_token) + info.check
                for info in detectors
            ],
            dtype=np.int32,
        )
        rounds, counts = np.unique(rounds_of, return_counts=True)
        full_rounds = rounds[counts == n_check]
        if full_rounds.size == 0:
            raise ValueError(
                f"no round of the body unit carries all {n_check} "
                "checks, so a window unit has no detector row per check; the "
                f"rounds carry {dict(zip(rounds.tolist(), counts.tolist()))} detectors"
            )
        token_of_det: npt.NDArray[np.int32] = tokens[rounds_of == full_rounds[0]]
        for round_index in full_rounds[1:]:
            if not np.array_equal(tokens[rounds_of == round_index], token_of_det):
                raise ValueError(
                    f"round {int(round_index)} of the body unit orders its detectors "
                    f"differently from round {int(full_rounds[0])}; a window unit has "
                    "no single row order, so its detector block cannot be joined to "
                    "the check tokens"
                )
        if not np.array_equal(
            np.sort(token_of_det), np.arange(n_check, dtype=np.int32)
        ):
            raise ValueError(
                f"the {token_of_det.size} detectors of a full round do not cover "
                f"the {n_check} check tokens exactly once; the window "
                "tokenization needs one detector row per check"
            )
        return token_of_det

    @property
    def feat_dim(self) -> int:
        """Feature width per token."""
        return self._feat_dim

    @property
    def lossless(self) -> bool:
        """True when the tokenizer writes no dirty-detector or loss feature."""
        return self._lossless

    @property
    def ancilla_loss_start(self) -> int:
        """First column of the ancilla loss segment."""
        return self._ancilla_loss_start

    @property
    def support_loss_start(self) -> int:
        """First column of the support loss segment."""
        return self._support_loss_start

    @property
    def orbit_onehot_start(self) -> int:
        """First column of the orbit one-hot."""
        return self._orbit_onehot_start

    @property
    def commit_units(self) -> int:
        """Units of the commit region."""
        return self._commit_units

    @property
    def buffer_units(self) -> int:
        """Units of the buffer."""
        return self._buffer_units

    @property
    def window_units(self) -> int:
        """Units of a window, `commit_units + buffer_units`."""
        return self._window_units

    @property
    def unit_rounds(self) -> int:
        """Rounds of one unit: 1 on a standard memory, else `tele_period`."""
        return self._unit_rounds

    @property
    def num_det_unit(self) -> int:
        """Detector columns of one unit, `unit_rounds * num_check_tokens`."""
        return self._unit_rounds * self.round_width

    @property
    def num_meas_unit(self) -> int:
        """
        Measurement columns of one unit.

        Raises:
            AttributeError: On a lossless tokenizer, which builds no measurement map.

        """
        return self._unit_measurements().num_meas_unit

    def _unit_measurements(self) -> UnitMeasurements:
        """Return the per-unit measurement map, or raise on a lossless tokenizer."""
        if self._unit_meas is None:
            raise AttributeError("a lossless window tokenizer reads no measurement")
        return self._unit_meas

    @property
    def window_span(self) -> int:
        """Units an imprint covers."""
        return self._window_span

    @property
    def imprint_rounds(self) -> int:
        """Rounds an imprint covers, `window_span * unit_rounds`."""
        return self._window_span * self._unit_rounds

    @property
    def round_width(self) -> int:
        """Detector columns of one round, one per check token."""
        return int(self._token_of_det.size)

    @property
    def commit_rounds(self) -> int:
        """Rounds of the commit region, `commit_units * unit_rounds`."""
        return self._commit_units * self._unit_rounds

    @property
    def imprint_width(self) -> int:
        """Detector columns of an imprint, `window_span * num_det_unit`."""
        return self._window_span * self.num_det_unit

    @property
    def token_of_det(self) -> npt.NDArray[Any]:
        """Check token of each detector within a round, int32 `[n_check_tokens]`."""
        return self._token_of_det

    @property
    def det_of_token(self) -> npt.NDArray[Any]:
        """Detector within a round of each check token (inverse of `token_of_det`)."""
        return self._det_of_token

    @property
    def live_imprint_rounds(self) -> npt.NDArray[np.bool_]:
        """Imprint rounds a commit region can reach, bool `[imprint_rounds]`."""
        return self._live_imprint_rounds

    @property
    def metachecks(self) -> npt.NDArray[np.bool_]:
        """Metachecks per live imprint round, bool `[n_metachecks, imprint_width]`."""
        return self._metachecks


def _unit_measurement_rounds(body: BlockContext) -> npt.NDArray[np.int64]:
    """
    Return the round, relative to the unit, of each of the body unit's measurements.

    Raises:
        ValueError: If the unit's ancilla measurements and readouts are not one
            contiguous run of the record.

    """
    pairs = [(a.meas, a.round) for a in body.ancillas] + [
        (m, r.round) for r in body.readouts for m in r.meas
    ]
    rounds = np.full(len(pairs), -1, dtype=np.int64)
    for meas, round_ in pairs:
        if not 0 <= meas < rounds.size:
            raise ValueError(
                f"the body unit's {rounds.size} measurements are not one contiguous "
                f"run of the record: measurement {meas} lies outside it"
            )
        rounds[meas] = round_
    if (rounds < 0).any():
        raise ValueError("the body unit's measurements do not cover their run")
    return rounds
