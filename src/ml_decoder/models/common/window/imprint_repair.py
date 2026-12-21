"""
The imprint OSD: the metacheck parity of a window and the repair of an imprint.

Every valid next imprint meets `basis @ next_imprint == parity` (`metacheck`). Rows
whose thresholded imprint misses it are repaired by OSD-CS under the imprint head's
probabilities; the others are kept. `repair` runs the same operations on every row,
so a compiled decode can hold it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from .imprint_osd_device import DeviceOsdCs
from .metacheck import imprint_metacheck_basis

if TYPE_CHECKING:
    from .tokenizer import WindowLPTokenizer

__all__ = ["ImprintRepair"]

logger = logging.getLogger(__name__)


class ImprintRepair(nn.Module):
    """
    The imprint OSD's metacheck basis and its solver, on the decoder's device.

    A module of non-persistent buffers, so `.to(device)` moves all of it.

    Args:
        basis: bool `[n_metachecks, imprint_width]`, an independent row basis of the
            metachecks of the next imprint (`imprint_metacheck_basis`); at most 16
            rows.
        commit_rounds: Rounds of the commit region, which lead the window.
        round_width: Detector columns of one round.
        osd_order: OSD-CS order.
        device: Where the parity, the threshold check and `repair` run first.

    Raises:
        ValueError: If `osd_order` is negative or the basis does not split into
            rounds of `round_width` columns.

    """

    basis: torch.Tensor
    one_round: torch.Tensor

    def __init__(
        self,
        basis: npt.NDArray[np.bool_],
        commit_rounds: int,
        round_width: int,
        osd_order: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        if osd_order < 0:
            raise ValueError(f"osd_order must be non-negative, got {osd_order}")
        if basis.shape[1] % round_width:
            raise ValueError(
                f"the {basis.shape[1]}-column imprint basis does not split into "
                f"rounds of {round_width} detector columns"
            )
        rounds = basis.reshape(basis.shape[0], -1, round_width)
        one_round = np.bitwise_xor.reduce(rounds, axis=1)
        self.register_buffer(
            "basis", torch.from_numpy(basis.astype(np.float32)), persistent=False
        )
        self.register_buffer(
            "one_round",
            torch.from_numpy(one_round.astype(np.float32)),
            persistent=False,
        )
        self._commit_width = commit_rounds * round_width
        self._round_width = round_width
        self.solver = DeviceOsdCs(basis, osd_order)
        self.to(device)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: WindowLPTokenizer,
        enabled: bool,
        osd_order: int,
        device: torch.device,
    ) -> ImprintRepair | None:
        """
        Build the repair of a window layout, or return None when it is off.

        A code without metachecks turns the imprint OSD off with one log line.

        Args:
            tokenizer: The window tokenizer whose `metachecks` the basis spans.
            enabled: The config's `imprint_osd`.
            osd_order: The config's `osd_order`.
            device: Where the decoder runs.

        """
        if not enabled:
            return None
        basis = imprint_metacheck_basis(tokenizer.metachecks)
        if basis.shape[0] == 0:
            logger.info("imprint OSD: the code has no metachecks, so it is off")
            return None
        return cls(
            basis, tokenizer.commit_rounds, tokenizer.round_width, osd_order, device
        )

    def parity(self, det: torch.Tensor) -> torch.Tensor:
        """
        Return each metacheck's parity over the window's commit region.

        The commit region's detector values are folded by XOR into one round, and
        each basis row is applied through the XOR of its imprint rounds.

        Args:
            det: bool `[n_shots, window_rounds * round_width]`, round-major, the
                incoming imprint applied and gauge-fixed when the model is.

        Returns:
            bool `[n_shots, n_metachecks]`.

        """
        commit = det[:, : self._commit_width].reshape(
            det.shape[0], -1, self._round_width
        )
        folded = commit.sum(dim=1, dtype=torch.int32) % 2
        return (folded.to(torch.float32) @ self.one_round.T) % 2 == 1

    def repair(
        self,
        next_imprint: torch.Tensor,
        logits: torch.Tensor,
        parity: torch.Tensor,
    ) -> torch.Tensor:
        """
        Repair the rows whose imprint misses the metacheck parity, on the device.

        Args:
            next_imprint: bool `[n_shots, imprint_width]`, the thresholded logits.
            logits: float32 `[n_shots, imprint_width]`, the imprint head's logits.
            parity: bool `[n_shots, n_metachecks]`, from `parity`.

        Returns:
            bool `[n_shots, imprint_width]`: every row meets its parity, and a row
            that met it already is unchanged.

        """
        flips: torch.Tensor = self.solver(self.violated(next_imprint, parity), logits)
        return next_imprint ^ flips

    def violated(
        self, next_imprint: torch.Tensor, parity: torch.Tensor
    ) -> torch.Tensor:
        """
        Return the metachecks each imprint misses.

        Args:
            next_imprint: bool `[n_shots, imprint_width]`.
            parity: bool `[n_shots, n_metachecks]`, from `parity`.

        Returns:
            bool `[n_shots, n_metachecks]`.

        """
        # Exact: float32 sums 0/1 products exactly up to 2**24.
        imprint_parity = (next_imprint.to(torch.float32) @ self.basis.T) % 2 == 1
        return imprint_parity ^ parity
