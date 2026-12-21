"""
`MLFullShotDecoder`: the attention decoder over every round of a shot.

It satisfies `decoder_eval.protocol.FullShotDecoder` structurally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from qec_atom.data.data_classes import RecordConvention

from .config import FullShotConfig
from .gauge_fixing import DeviceGaugeFixing, ReadoutGaugeFixing
from .models.attn_lp_decoder.decoder import AttnLPDecoder
from .models.common.features import FeatureGather
from .models.common.irreps import group_dump_dir, load_irreps
from .models.common.lp_structure.code_layout import LPCodeView, load_lp_arrays
from .models.common.lp_structure.memory_layout import MemoryLayout
from .models.common.tokenizer import LPTokenizer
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
    from qec_atom.data import InputData
    from qec_atom.experiment import FullShotContext

__all__ = ["MLFullShotDecoder"]


class MLFullShotDecoder:
    """
    The trained attention decoder over whole shots.

    On the device it gauge-fixes the uploaded bits, gathers their features, runs the
    model and flags the rows whose observable logits clear `accept_margin`, as one
    branch-free function of tensors that `compile_mode` compiles whole. The
    constructor builds everything on the host; `load` and `unload` move it to the
    device and back. A context or config other than the training run's fails the
    strict weight load.

    Args:
        config: Checkpoint, code file, readout gauge fixing and model settings.
        context: The experiment's context; only its tables are read, so a noiseless
            and a noisy context of one experiment build the same decoder.

    Raises:
        ValueError: If the code file, context or readout gauge fixing does not fit,
            or the checkpoint was trained at the other gauge fixing setting.
        RuntimeError: If the checkpoint does not fit the built model.

    """

    def __init__(self, config: FullShotConfig, context: FullShotContext) -> None:
        layout = MemoryLayout.from_context(context)
        lp = load_lp_arrays(config.code_path, context.code)
        view = LPCodeView.from_code(context.code, lp, layout)
        tokenizer = LPTokenizer(view, context, lossless=config.lossless)
        irreps = load_irreps(view.cayley_table, group_dump_dir(config.code_path))
        model = AttnLPDecoder(
            config.model, tokenizer.tokens, tokenizer.feat_dim, irreps
        )
        fixing = _full_shot_fixing(config.readout_gauge_fixing, context)
        self._model = load_weights(
            model, config.checkpoint, config.runtime, fixing is not None
        )
        self._runtime = config.runtime
        self._device = torch.device(config.runtime.device)
        self._source = tokenizer.source
        self._gauge = None if fixing is None else DeviceGaugeFixing(fixing, 1, 1)
        #: Loss flags a shot holds: the fixing reads them even when no feature does.
        self._num_meas = (
            tokenizer.source.num_meas if fixing is None else fixing.num_measurements
        )
        self._features = FeatureGather(tokenizer.source, tokenizer.feature_index)
        self._accept_margin = config.accept_margin
        modules: list[torch.nn.Module] = [self._model, self._features]
        if self._gauge is not None:
            modules.append(self._gauge)
        self._residency = Residency(modules, self._bits_on_device, config.runtime)

    def load(self) -> None:
        """Move the decoder to its device and prepare its compile mode. Idempotent."""
        self._residency.load()

    def unload(self) -> None:
        """Free the decoder's device memory; `load` restores it. Idempotent."""
        self._residency.unload()

    def _bits_on_device(
        self,
        det: torch.Tensor,
        dirty: torch.Tensor | None,
        lost: torch.Tensor | None,
        raw: bool,
    ) -> torch.Tensor:
        """
        Return the logical flip and the acceptance flag, bool `[n_shots, n_obs + 1]`.

        `raw` says whether the detector values are RAW.
        """
        if self._gauge is not None:
            det, _ = self._gauge(det, lost, raw)
        features = self._features(det, dirty, lost)
        with autocast(self._runtime):
            logits = self._model(features)
        obs_logits = logits.float()
        return torch.cat(
            [obs_logits > 0, accepted_column(obs_logits, self._accept_margin)], dim=1
        )

    @torch.no_grad()
    def predict(
        self, inputs: InputData
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], float]:
        """
        Decode a batch of shots.

        Args:
            inputs: `det_values` bool `[n_shots, n_det]`; `meas_lost` and `det_dirty`
                on a lossy experiment.

        Returns:
            The logical flip, bool `[n_shots, n_obs]`; the acceptance flag, bool
            `[n_shots]`, True where the smallest `|observable logit|` is at least
            `accept_margin` (every row with a null margin); and the wall time in
            seconds of the decode. An unloaded decoder loads before the clock starts.

        Raises:
            ValueError: If an array's width is not the circuit's, or the decoder
                gauge-fixes and `inputs` hold no loss flags.

        """
        decode = self._residency.load()
        start = clock(self._device)
        source = self._source
        det = bits(inputs.det_values, None, source.num_det, "det_values")
        n_shots = det.shape[0]
        dirty = lost = None
        if source.num_meas:
            dirty = optional_bits(
                inputs.det_dirty, n_shots, source.num_det, "det_dirty"
            )
        if self._num_meas:
            lost = optional_bits(inputs.meas_lost, n_shots, self._num_meas, "meas_lost")
        if self._gauge is not None and lost is None:
            raise ValueError("a shot without meas_lost cannot be gauge-fixed")
        raw = RecordConvention(inputs.convention) is RecordConvention.RAW
        decoded = decode(det, dirty, lost, raw)
        obs = np.ascontiguousarray(decoded[:, :-1])
        accepted = np.ascontiguousarray(decoded[:, -1])
        return obs, accepted, clock(self._device) - start


def _full_shot_fixing(
    path: str | None, context: FullShotContext
) -> ReadoutGaugeFixing | None:
    """
    Load a full-shot readout gauge fixing and check it against the circuit.

    Raises:
        ValueError: If the file is a body unit's fixing, or its detector and
            measurement counts are not the circuit's.

    """
    if path is None:
        return None
    fixing = ReadoutGaugeFixing.load(path)
    circuit = context.circuit
    if fixing.kind != "full_shot" or (
        fixing.num_detectors,
        fixing.num_measurements,
    ) != (circuit.num_detectors, circuit.num_measurements):
        raise ValueError(
            f"{path} is a {fixing.kind} fixing of {fixing.num_detectors} detectors and "
            f"{fixing.num_measurements} measurements, not the full-shot fixing of "
            f"this circuit ({circuit.num_detectors} detectors, "
            f"{circuit.num_measurements} measurements)"
        )
    return fixing
