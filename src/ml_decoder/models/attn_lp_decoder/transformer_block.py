"""
Pre-norm transformer block with GroupRoPE attention, the layer of every LP model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_decoder.models.common.feed_forward import build_ffn
from ml_decoder.models.common.group_rope import GroupRoPE

if TYPE_CHECKING:
    from ml_decoder.config import ModelSettings


class TransformerBlock(nn.Module):
    """
    Pre-norm block: RMSNorm, GroupRoPE attention, residual, then RMSNorm, FFN, residual.

    With `gated_attn`, the attention output is scaled by `sigmoid(gate_proj(z))`, one
    gate per residual channel, where `z` is the normed input. The FFN
    (`feed_forward.build_ffn`) is `round(hidden_factor * embed_dim)` wide.

    The projections hold the checkpoint's weights; the forward pass reads q/k/v (and
    the gate) through `in_proj_weight`, the non-persistent concatenation that `fuse`
    builds after loading.

    Args:
        settings: Backbone settings; `resolved_head_dim` is the head width.
        token_group_idx: int `[n_tokens]`, group element of each token of the block's
            token axis, for the GroupRoPE.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices.

    """

    in_proj_weight: torch.Tensor | None

    def __init__(
        self,
        settings: ModelSettings,
        token_group_idx: npt.NDArray[np.int32],
        irreps: dict[str, npt.NDArray[Any]],
    ) -> None:
        super().__init__()
        embed_dim = settings.embed_dim
        self._num_heads = settings.num_heads
        self._head_dim = settings.resolved_head_dim
        self._attn_dim = self._num_heads * self._head_dim
        self._gated_attn = settings.gated_attn

        self.norm1 = nn.RMSNorm(embed_dim)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, self._attn_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, self._attn_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self._attn_dim, bias=False)
        self.out_proj = nn.Linear(self._attn_dim, embed_dim, bias=False)

        if settings.gated_attn:
            self.gate_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        gate_width = [embed_dim] if self._gated_attn else []
        self._in_proj_split = [self._attn_dim] * 3 + gate_width
        self.register_buffer("in_proj_weight", None, persistent=False)

        self.ffn: nn.Module = build_ffn(
            input_dim=embed_dim,
            hidden_dim=round(settings.hidden_factor * embed_dim),
            output_dim=embed_dim,
            activation=settings.activation,
        )

        self.group_ropes = nn.ModuleList(
            [GroupRoPE(token_group_idx, irreps, self._head_dim)]
        )

    def fuse(self) -> None:
        """
        Concatenate the q, k, v (and gate) weights into `in_proj_weight`.

        The buffer keeps the weights' dtype and holds them a second time on the
        device; one GEMM replaces three or four that read the same input.
        """
        # The checkpoint keeps the projections apart because the optimizer (Muon)
        # orthogonalizes each weight matrix as a whole.
        projections = [self.q_proj, self.k_proj, self.v_proj]
        if self._gated_attn:
            projections.append(self.gate_proj)
        self.in_proj_weight = torch.cat([p.weight for p in projections]).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention and FFN to the residual stream.

        Args:
            x: float `[n_shots, n_tokens, embed_dim]`.

        Returns:
            Tensor of the same shape.

        Raises:
            RuntimeError: If `fuse` has not run, which `runtime.load_weights` does.

        """
        if self.in_proj_weight is None:
            raise RuntimeError("TransformerBlock runs after runtime.load_weights fuses")
        batch_size, n_tokens, _ = x.shape
        n_heads, Dh = self._num_heads, self._head_dim

        z = self.norm1(x)
        q, k, v, *gate = F.linear(z, self.in_proj_weight).split(  # type: ignore[no-untyped-call]  # Tensor.split is unannotated
            self._in_proj_split, dim=-1
        )
        q = q.view(batch_size, n_tokens, n_heads, Dh)
        k = k.view(batch_size, n_tokens, n_heads, Dh)
        v = v.view(batch_size, n_tokens, n_heads, Dh)

        q, k = self.group_ropes[0](q, k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = self.out_proj(
            attn.transpose(1, 2).reshape(batch_size, n_tokens, self._attn_dim)
        )
        if self._gated_attn:
            attn = torch.sigmoid(gate[0]) * attn
        x = x + attn

        z = self.norm2(x)
        ff = self.ffn(z)
        x = x + ff
        return x
