"""
The ML fallback on the study's whole shots.

The full-shot ML model of the point's memory, built as `deploy.build.ml_stage`
builds a cascade's last entry. It reads detector values and lost measurements
but no priors, so one decode of a shot serves every arm. A decode's bits may
differ between batch widths, so every batch has width `WIDTH`, the last one
padded with its first shot. Every shot is answered; `decode` also records
whether the smallest observable logit clears `MARGIN`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from scripts.prior_mismatch import points

#: The full-shot model of a memory (`src/ml_decoder/configs/<name>.json`).
CONFIG = "attn_lp_gross144_final_v1_lossy_mem{basis}_large"
#: Shots per decode call: the ML entry's width in the shipped full-shot cascades.
WIDTH = 512
#: The margin on the observable logits of the shipped ML-first entry
#: (`deploy/conf/cascade/ml5_*`): recorded per shot, never used to drop one.
MARGIN = 5.0
#: The config's fields that are paths from the repository root.
PATH_FIELDS = ("checkpoint", "code_path", "readout_gauge_fixing")

Bits = npt.NDArray[np.bool_]


class Fallback:
    """
    The full-shot ML decoder of one memory on the visible card.

    Args:
        basis: the memory, "Z" or "X".
        per: a physical error rate of the study (the decoder reads the
            experiment's tables only, the same at every rate).
        width: shots per decode call.
        compile_mode: how the decode is compiled (`ml_decoder.config`'s
            runtime setting); "config" keeps the model config's own.

    """

    def __init__(
        self,
        basis: str,
        per: float,
        width: int = WIDTH,
        compile_mode: str | None = "config",
    ) -> None:
        from qec_atom.circuit_maps import build_m2d_matrix

        import ml_decoder
        from ml_decoder.config import FullShotConfig
        from ml_decoder.full_shot import MLFullShotDecoder

        repo = Path(ml_decoder.__file__).resolve().parents[2]
        self.name = CONFIG.format(basis=basis)
        cfg = FullShotConfig.from_json(
            repo / "src" / "ml_decoder" / "configs" / f"{self.name}.json"
        )
        runtime = cfg.runtime
        if compile_mode != "config":
            runtime = dataclasses.replace(runtime, compile_mode=cast(Any, compile_mode))
        paths: dict[str, Any] = {
            f: str(repo / getattr(cfg, f))
            for f in PATH_FIELDS
            if getattr(cfg, f) is not None and not Path(getattr(cfg, f)).is_absolute()
        }
        cfg = dataclasses.replace(cfg, accept_margin=MARGIN, runtime=runtime, **paths)
        self.width = width
        self.compile_mode = cfg.runtime.compile_mode
        self.checkpoint = cfg.checkpoint
        exp = points.experiment(basis, per)
        self._decoder = MLFullShotDecoder(cfg, exp)
        self._m2d = build_m2d_matrix(exp.circuit)

    def decode(self, det: npt.ArrayLike, lost: npt.ArrayLike) -> tuple[Bits, Bits]:
        """
        Decode shots.

        Args:
            det: `[n_shots, n_det]` detector values, QEC-Atom's FLIP
                convention.
            lost: bool `[n_shots, n_meas]` lost measurements.

        Returns:
            bool `[n_shots, n_obs]` the predicted logical flips, and bool
            `[n_shots]` whether the smallest observable logit clears `MARGIN`.

        """
        from qec_atom.codes.gf2 import or_product
        from qec_atom.data.data_classes import InputData, RecordConvention

        det, lost = np.asarray(det, bool), np.asarray(lost, bool)
        preds: list[Bits] = []
        sure: list[Bits] = []
        for lo in range(0, len(det), self.width):
            d, m = det[lo : lo + self.width], lost[lo : lo + self.width]
            n = len(d)
            if n < self.width:
                pad = np.zeros(self.width - n, dtype=np.int64)
                d, m = np.concatenate([d, d[pad]]), np.concatenate([m, m[pad]])
            obs, accepted, _ = self._decoder.predict(
                InputData(
                    meas_lost=m,
                    det_values=d,
                    det_dirty=or_product(self._m2d, m.T).T,
                    info=[{} for _ in range(self.width)],
                    convention=RecordConvention.FLIP,
                )
            )
            preds.append(np.asarray(obs, bool)[:n])
            sure.append(np.asarray(accepted, bool)[:n])
        if not preds:
            return np.zeros((0, 0), dtype=bool), np.zeros(0, dtype=bool)
        return np.concatenate(preds), np.concatenate(sure)
