"""
Joint window decoder: one model with an imprint head and an observable head.

The ablation of `WindowLPDecoder` without conditioning: one forward pass of one
`SubModel` gives the next-imprint logits (check tokens) and the logical-flip logits
(observable tokens).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from .decoder import SubModel, check_token_of_det, read_imprint_logits

if TYPE_CHECKING:
    from ml_decoder.config import ModelSettings

    from ..common.window.tokenizer import WindowLPTokenizer


class JointWindowLPDecoder(nn.Module):
    """
    One model whose imprint head and observable head read one residual stream.

    `joint_model` runs on the full token axis; its head writes one logit per check
    token and live imprint round (`read_imprint_logits`). `obs_norm` and `obs_head`
    write one logit per observable token. The buffers `token_of_det` and
    `live_round_idx` derive from the tokenizer and are not persistent.

    Args:
        tokenizer: Tokenizer of one body window.
        settings: Backbone settings of the joint model.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices of the
            code's group.

    Raises:
        ValueError: If the tokenizer's `token_of_det` does not cover the check tokens.

    """

    token_of_det: torch.Tensor
    live_round_idx: torch.Tensor

    def __init__(
        self,
        tokenizer: WindowLPTokenizer,
        settings: ModelSettings,
        irreps: dict[str, npt.NDArray[Any]],
    ) -> None:
        super().__init__()
        tokens = tokenizer.tokens
        live_rounds = np.flatnonzero(tokenizer.live_imprint_rounds)
        self._imprint_rounds = tokenizer.imprint_rounds
        self._obs_tokens = slice(
            tokens.obs_token_start, tokens.obs_token_start + tokens.num_observables
        )
        self.register_buffer(
            "token_of_det",
            torch.from_numpy(check_token_of_det(tokenizer)),
            persistent=False,
        )
        self.register_buffer(
            "live_round_idx",
            torch.from_numpy(live_rounds.astype(np.int64)),
            persistent=False,
        )
        self.joint_model = SubModel(
            tokenizer.feat_dim,
            settings,
            tokens.all_group_idx,
            irreps,
            int(live_rounds.size),
        )
        self.obs_norm = nn.RMSNorm(settings.embed_dim)
        self.obs_head = nn.Linear(settings.embed_dim, 1)

    def joint_stage(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the joint model.

        Args:
            features: float32 `[batch_size, n_tokens, feat_dim]`.

        Returns:
            Next-imprint logits `[batch_size, imprint_width]` and logical-flip logits
            `[batch_size, n_obs]`.

        """
        x = self.joint_model(features)
        imprint_logits = read_imprint_logits(
            self.joint_model,
            x,
            self.token_of_det,
            self.live_round_idx,
            self._imprint_rounds,
        )
        obs_logits = self.obs_head(self.obs_norm(x[:, self._obs_tokens])).squeeze(-1)
        return imprint_logits, obs_logits
