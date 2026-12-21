"""
The attention decoder over a whole shot: input projection, transformer blocks and an
observable head.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy.typing as npt
import torch
import torch.nn as nn

from .transformer_block import TransformerBlock

if TYPE_CHECKING:
    from ml_decoder.config import ModelSettings
    from ml_decoder.models.common.token_maps import TokenMaps


class AttnLPDecoder(nn.Module):
    """
    Check-level transformer decoder for lifted-product memory experiments.

    The features are projected by `feat_linear`, normed by `input_norm` and run
    through `blocks` over the whole token axis; `obs_norm` and `obs_head` read the
    observable tokens. The auxiliary check head (`check_norm`, `check_head_x`,
    `check_head_z`) is used only in training and exists so the checkpoint loads
    strictly. Attribute names are the checkpoint's state-dict keys.

    Args:
        settings: Backbone settings the checkpoint was trained with.
        tokens: Token axis of the tokenizer: check tokens, then observable tokens.
        feat_dim: Feature columns per token.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices of the
            code's group (`irreps.load_irreps`).

    """

    def __init__(
        self,
        settings: ModelSettings,
        tokens: TokenMaps,
        feat_dim: int,
        irreps: dict[str, npt.NDArray[Any]],
    ) -> None:
        super().__init__()
        embed_dim = settings.embed_dim
        self._num_observables = tokens.num_observables
        self._obs_token_start = tokens.obs_token_start

        self.feat_linear = nn.Linear(feat_dim, embed_dim, bias=False)
        self.input_norm = nn.RMSNorm(embed_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(settings, tokens.all_group_idx, irreps)
                for _ in range(settings.num_layers)
            ]
        )

        self.obs_norm = nn.RMSNorm(embed_dim)
        self.obs_head = nn.Linear(embed_dim, 1)

        self.check_norm = nn.RMSNorm(embed_dim)
        self.check_head_x = nn.Linear(embed_dim, 1)
        self.check_head_z = nn.Linear(embed_dim, 1)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """
        Project the features and run the backbone.

        Args:
            features: float `[n_shots, n_tokens, feat_dim]`, cast to the dtype of
                `feat_linear`.

        Returns:
            Residual stream `[n_shots, n_tokens, embed_dim]`.

        """
        x: torch.Tensor = self.input_norm(
            self.feat_linear(features.to(self.feat_linear.weight.dtype))
        )
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute the observable logits.

        Args:
            features: float32 `[n_shots, n_tokens, feat_dim]`.

        Returns:
            float `[n_shots, n_obs]`.

        """
        n_obs = self._num_observables
        obs_start = self._obs_token_start
        x = self.encode(features)
        obs_repr = x[:, obs_start : obs_start + n_obs]
        logits: torch.Tensor = self.obs_head(self.obs_norm(obs_repr)).squeeze(-1)
        return logits
