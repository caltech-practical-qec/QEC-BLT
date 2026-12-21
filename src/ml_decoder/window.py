"""
`MLWindowDecoder`: the sliding-window decoder of one body window.

It satisfies `decoder_eval.protocol.WindowDecoder` structurally. The model was
trained on body windows only; the boundary windows go to the algorithmic decoder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.window_data import WindowInputData, WindowKind
from qec_atom.simulation.stream_sampler.imprint import apply_imprint

from .config import JointWindowConfig, WindowConfig
from .gauge_fixing import DeviceGaugeFixing, ReadoutGaugeFixing
from .graph_replay import DeviceFunction
from .models.common.features import FeatureGather
from .models.common.irreps import group_dump_dir, load_irreps
from .models.common.lp_structure.code_layout import LPCodeView, load_lp_arrays
from .models.common.lp_structure.memory_layout import MemoryLayout
from .models.common.window.imprint_repair import ImprintRepair
from .models.common.window.tokenizer import WindowLPTokenizer
from .models.window_lp_decoder.decoder import WindowLPDecoder
from .models.window_lp_decoder.joint import JointWindowLPDecoder
from .runtime import (
    Residency,
    accepted_column,
    autocast,
    bits,
    clock,
    load_weights,
    optional_bits,
)

if TYPE_CHECKING:
    from qec_atom.experiment.window_context import WindowContext

__all__ = ["MLWindowDecoder"]


class MLWindowDecoder:
    """
    The trained window decoder over one body window.

    On the device it gauge-fixes the imprint-applied bits, gathers their features,
    runs the imprint model, the imprint OSD and the observable model, and flags the
    rows whose observable logits clear `accept_margin`, as one branch-free function
    of tensors that `compile_mode` compiles whole. With a `JointWindowConfig`, one
    model gives both logits and the imprint OSD repairs only the next imprint. The
    constructor builds everything on the host; `load` and `unload` move it to the
    device and back. With a readout gauge fixing, the crossing is XORed onto the
    predicted next imprint, so the returned imprint is that of the recorded values.

    Args:
        config: Checkpoint, code file, window layout, readout gauge fixing and model
            settings; a `JointWindowConfig` for a joint model.
        context: The window context of the stream; its body block gives the unit's
            detectors and measurements.

    Raises:
        ValueError: If the code file, context or readout gauge fixing does not fit,
            or the checkpoint was trained at the other gauge fixing setting.
        RuntimeError: If the checkpoint does not fit the built models.

    """

    def __init__(
        self, config: WindowConfig | JointWindowConfig, context: WindowContext
    ) -> None:
        layout = MemoryLayout.from_context(context)
        lp = load_lp_arrays(config.code_path, context.code)
        view = LPCodeView.from_code(context.code, lp, layout)
        tokenizer = WindowLPTokenizer(
            view,
            context,
            commit_units=config.commit_units,
            buffer_units=config.buffer_units,
            window_span=config.window_span,
            lossless=config.lossless,
        )
        irreps = load_irreps(view.cayley_table, group_dump_dir(config.code_path))
        model: WindowLPDecoder | JointWindowLPDecoder
        if isinstance(config, JointWindowConfig):
            model = JointWindowLPDecoder(tokenizer, config.joint_model, irreps)
        else:
            model = WindowLPDecoder(
                tokenizer, config.imprint_model, config.obs_model, irreps
            )
        fixing = _window_fixing(config.readout_gauge_fixing, tokenizer)
        self._model = load_weights(
            model, config.checkpoint, config.runtime, fixing is not None
        )
        self._runtime = config.runtime
        self._device = torch.device(config.runtime.device)
        self._tokenizer = tokenizer
        self._gauge = (
            None
            if fixing is None
            else DeviceGaugeFixing(
                fixing, tokenizer.window_units, tokenizer.commit_units
            )
        )
        self._features = FeatureGather(tokenizer.source, tokenizer.feature_index)
        self._repair = ImprintRepair.from_tokenizer(
            tokenizer, config.imprint_osd, config.osd_order, torch.device("cpu")
        )
        self._accept_margin = config.accept_margin
        modules = [self._model, self._features, self._gauge, self._repair]
        self._residency = Residency(
            [module for module in modules if module is not None],
            self._device_decode(self._model),
            config.runtime,
        )

    def load(self) -> None:
        """Move the decoder to its device and prepare its compile mode. Idempotent."""
        self._residency.load()

    def unload(self) -> None:
        """Free the decoder's device memory; `load` restores it. Idempotent."""
        self._residency.unload()

    def _gauge_fixed(
        self, det: torch.Tensor, lost: torch.Tensor | None, raw: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the detector values the model reads, and the crossing if any."""
        if self._gauge is None:
            return det, None
        fixed, crossing = self._gauge(det, lost, raw)
        return fixed, crossing

    def _repaired(self, logits: torch.Tensor, det: torch.Tensor) -> torch.Tensor:
        """Threshold imprint logits and repair the rows that miss their parity."""
        next_imprint = logits > 0
        if self._repair is None:
            return next_imprint
        return self._repair.repair(next_imprint, logits, self._repair.parity(det))

    def _device_decode(
        self, model: WindowLPDecoder | JointWindowLPDecoder
    ) -> DeviceFunction:
        """
        Return the decode on the device.

        It maps a window's uploaded bits to the logical flip, the next imprint of the
        recorded values and the acceptance flag, bool
        `[n_shots, n_obs + imprint_width + 1]`.
        """

        def bits_on_device(
            det: torch.Tensor,
            dirty: torch.Tensor | None,
            lost: torch.Tensor | None,
            raw: bool,
        ) -> torch.Tensor:
            det, crossing = self._gauge_fixed(det, lost, raw)
            features = self._features(det, dirty, lost)
            if isinstance(model, JointWindowLPDecoder):
                with autocast(self._runtime):
                    logits, obs_logits = model.joint_stage(features)
                next_imprint = self._repaired(logits.float(), det)
            else:
                with autocast(self._runtime):
                    logits = model.imprint_stage(features).float()
                next_imprint = self._repaired(logits, det)
                with autocast(self._runtime):
                    obs_logits = model.obs_stage(features, next_imprint)
            obs_logits = obs_logits.float()
            return torch.cat(
                [
                    obs_logits > 0,
                    _recorded(next_imprint, crossing),
                    accepted_column(obs_logits, self._accept_margin),
                ],
                dim=1,
            )

        return bits_on_device

    @torch.no_grad()
    def predict(
        self, inputs: WindowInputData
    ) -> tuple[
        npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_], float
    ]:
        """
        Decode one body window of a batch of streams.

        The gauge fixing and the crossing read the imprint-applied values, the
        features and the metacheck parity read the gauge-fixed ones, the observable
        model reads the repaired imprint (a joint model's logical flip comes from the
        same pass as its unrepaired imprint), and the crossing is XORed onto the next
        imprint last.

        Args:
            inputs: A BODY `WindowInputData`, `det_values` bool `[n_shots,
                window_units * num_det_unit]`; `imprint` is the previous window's next
                imprint, or None when it is already applied. A lossy model reads
                `det_dirty` and `meas_lost` when given.

        Returns:
            The logical flip of the commit region, bool `[n_shots, n_obs]`; the next
            imprint, bool `[n_shots, imprint_width]`; the acceptance flag, bool
            `[n_shots]`, from the observable logits only; and the wall time in
            seconds of the decode. An unloaded decoder loads before the clock starts.

        Raises:
            ValueError: If `inputs` is not a BODY `WindowInputData`, an array's width
                is not the configured window's, or the decoder gauge-fixes and the
                window holds no loss flags.

        """
        decode = self._residency.load()
        start = clock(self._device)
        window = _body_window(inputs)
        if window.imprint is not None:
            window = apply_imprint(window, window.imprint)
        source = self._tokenizer.source
        det = bits(window.det_values, None, source.num_det, "det_values")
        n_shots = det.shape[0]
        dirty = lost = None
        if source.num_meas:
            dirty = optional_bits(
                window.det_dirty, n_shots, source.num_det, "det_dirty"
            )
            lost = optional_bits(
                window.meas_lost, n_shots, source.num_meas, "meas_lost"
            )
        if self._gauge is not None and lost is None:
            raise ValueError("a body window without meas_lost cannot be gauge-fixed")
        raw = RecordConvention(window.convention) is RecordConvention.RAW
        decoded = decode(det, dirty, lost, raw)
        n_obs = self._tokenizer.tokens.num_observables
        obs = np.ascontiguousarray(decoded[:, :n_obs])
        imprint = np.ascontiguousarray(decoded[:, n_obs:-1])
        accepted = np.ascontiguousarray(decoded[:, -1])
        return obs, imprint, accepted, clock(self._device) - start


def _recorded(
    next_imprint: torch.Tensor, crossing: torch.Tensor | None
) -> torch.Tensor:
    """
    Return the next imprint of the recorded values.

    That is the gauge-fixed imprint with the crossing XORed onto its leading columns.
    """
    if crossing is None:
        return next_imprint
    width = crossing.shape[1]
    return torch.cat(
        [next_imprint[:, :width] ^ crossing, next_imprint[:, width:]], dim=1
    )


def _body_window(inputs: WindowInputData) -> WindowInputData:
    """
    Return `inputs`, checked to be a BODY window.

    Raises:
        ValueError: If `inputs` is not a `WindowInputData` or not a BODY window.

    """
    if not isinstance(inputs, WindowInputData):
        raise ValueError(
            "the window decoder reads a WindowInputData, which carries the "
            f"window's kind and imprint; got {type(inputs).__name__}"
        )
    if inputs.kind is not WindowKind.BODY:
        raise ValueError(
            f"this is a {inputs.kind.value} window; the model decodes BODY windows "
            "only, and the boundary windows are decoded by a belief-propagation "
            "stage chain over their own window DEM"
        )
    return inputs


def _window_fixing(
    path: str | None, tokenizer: WindowLPTokenizer
) -> ReadoutGaugeFixing | None:
    """
    Load a body unit's readout gauge fixing and check it against the window layout.

    Raises:
        ValueError: If the file is not this body unit's fixing, or its crossing is
            wider than the imprint.

    """
    if path is None:
        return None
    fixing = ReadoutGaugeFixing.load(path)
    unit = (tokenizer.num_det_unit, tokenizer.num_meas_unit)
    sizes = (fixing.num_detectors, fixing.num_measurements)
    if fixing.kind != "window" or sizes != unit:
        raise ValueError(
            f"{path} is a {fixing.kind} fixing of {fixing.num_detectors} detectors and "
            f"{fixing.num_measurements} measurements per unit, not the fixing of this "
            f"body unit ({unit[0]} detectors, {unit[1]} measurements)"
        )
    if fixing.span * fixing.num_detectors > tokenizer.imprint_width:
        raise ValueError(
            f"{path} reaches {fixing.span} units past the commit region, beyond the "
            f"imprint of {tokenizer.imprint_width} detectors"
        )
    return fixing
