"""
Transformer backbone of the imprint and observable models.

`BlockStack` is the block list of `attn_lp_decoder.AttnLPDecoder` without its input
projection and heads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from ..attn_lp_decoder.transformer_block import TransformerBlock

if TYPE_CHECKING:
    from ml_decoder.config import ModelSettings


class BlockStack(nn.Module):
    """
    `settings.num_layers` GroupRoPE transformer blocks applied in order.

    Args:
        settings: Backbone settings of the model.
        token_group_idx: int `[n_tokens]`, group element of each token the stack
            runs on.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices.

    """

    def __init__(
        self,
        settings: ModelSettings,
        token_group_idx: npt.NDArray[np.int32],
        irreps: dict[str, npt.NDArray[Any]],
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(settings, token_group_idx, irreps)
                for _ in range(settings.num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply every block in order to float `[batch_size, n_tokens, embed_dim]`."""
        for block in self.blocks:
            x = block(x)
        return x
