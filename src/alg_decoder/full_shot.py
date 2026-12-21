"""
The full-shot decoder: an alg config on whole shots of a QEC-Atom experiment.

    dec = AlgFullShotDecoder(cfg, full_shot_context)
    obs, accepted, seconds = dec.predict(inputs)

It decodes the DEM of `context.circuit` (`problem.full_shot_problem`) with
`decoder.Decoder.decode`.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from alg_decoder.config import Config
from alg_decoder.decoder import Decoder, has_gpu
from alg_decoder.device import free_device_memory
from alg_decoder.problem import full_shot_problem

if TYPE_CHECKING:
    from qec_atom.data import InputData
    from qec_atom.experiment import FullShotContext

Bits = npt.NDArray[np.bool_]


class AlgFullShotDecoder:
    """
    An alg config on whole shots.

    Satisfies `decoder_eval.protocol.FullShotDecoder` structurally. `load`
    builds the stages; `unload` drops them and frees the device memory.

    Args:
        config: The decoder's config.
        context: QEC-Atom's context of the experiment.

    Attributes:
        config: The decoder's config.
        dem: The DEM decoded, shared by every decoder of the context.

    Raises:
        TypeError: When `config` is not a `config.Config`.
        ValueError: If `problem.full_shot_problem` refuses the circuit.

    """

    def __init__(self, config: Config, context: FullShotContext) -> None:
        if not isinstance(config, Config):
            raise TypeError(f"an AlgFullShotDecoder takes a config.Config: {config!r}")
        self.config = config
        self.dem = full_shot_problem(context)
        self._decoder: Decoder | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the decoder's stages are built."""
        return self._decoder is not None

    def load(self) -> None:
        """Build the decoder and its stages. Idempotent."""
        self._loaded()

    def _loaded(self) -> Decoder:
        """The decoder, built on first use."""
        if self._decoder is not None:
            return self._decoder
        scale = 1
        devices = self.config.execution.devices
        if has_gpu(self.config) and devices in ("all", "gpu"):
            from alg_decoder.stages.gpu import t1_chunk_scale

            scale = t1_chunk_scale()
        dec = Decoder(self.config, self.dem, t1_chunk_scale=scale)
        dec.stages  # noqa: B018 # built now: `predict` times no build
        self._decoder = dec
        return dec

    def unload(self) -> None:
        """Drop the decoder and return the freed device memory. Idempotent."""
        if self._decoder is None:
            return
        self._decoder = None
        if has_gpu(self.config):
            free_device_memory()

    def predict(self, inputs: InputData) -> tuple[Bits, Bits, float]:
        """
        Decode a batch of shots.

        Args:
            inputs: `det_values` bool `[n_shots, n_det]`; `meas_lost` bool
                `[n_shots, n_meas]` on a lossy experiment.

        Returns:
            The logical flip, bool `[n_shots, n_obs]`; the acceptance flag, bool
            `[n_shots]`; and the decode's wall time in seconds.

        """
        decoder = self._loaded()
        start = time.perf_counter()
        lost = inputs.meas_lost if self.dem.num_mech_loss else None
        out = decoder.decode(np.asarray(inputs.det_values, np.uint8), lost)
        seconds = time.perf_counter() - start
        return out.obs.astype(bool), ~np.asarray(out.result.failed, bool), seconds


__all__ = ["AlgFullShotDecoder"]
