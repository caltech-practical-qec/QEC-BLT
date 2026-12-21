"""
Feed-forward networks of the transformer blocks: `FFN`, `SwiGLUFFN` and `build_ffn`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FFN",
    "SwiGLUFFN",
    "build_ffn",
]


class FFN(nn.Module):
    """Two linear layers with an activation between them."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        activation: str = "SiLU",
    ) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim)
        self.activation = getattr(nn, activation)()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to the last axis of a float tensor."""
        x = self.input(x)
        x = self.activation(x)
        x = self.output(x)
        return x


class SwiGLUFFN(nn.Module):
    """
    Gated feed-forward network: `w2(silu(w1(x)) * w3(x))`.

    `w1`, `w3` and `w2` hold the checkpoint's weights; the forward pass reads `w1` and
    `w3` through `w13_weight` and `w13_bias`, the non-persistent concatenation that
    `fuse` builds after loading.
    """

    w13_weight: torch.Tensor | None
    w13_bias: torch.Tensor | None

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self._hidden_dim = hidden_dim
        self.w1 = nn.Linear(input_dim, hidden_dim)
        self.w3 = nn.Linear(input_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, output_dim)
        self.register_buffer("w13_weight", None, persistent=False)
        self.register_buffer("w13_bias", None, persistent=False)

    def fuse(self) -> None:
        """
        Concatenate `w1` and `w3` into `w13_weight` and `w13_bias`, in their dtype.

        One GEMM replaces two that read the same input; the copies hold `w1` and `w3`
        a second time on the device.
        """
        # The checkpoint keeps w1 and w3 apart because the optimizer (Muon)
        # orthogonalizes each weight matrix as a whole.
        self.w13_weight = torch.cat([self.w1.weight, self.w3.weight]).detach()
        self.w13_bias = torch.cat([self.w1.bias, self.w3.bias]).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the network to the last axis of a float tensor.

        Raises:
            RuntimeError: If `fuse` has not run, which `runtime.load_weights` does.

        """
        if self.w13_weight is None:
            raise RuntimeError("SwiGLUFFN runs after runtime.load_weights fuses w1/w3")
        hidden = F.linear(x, self.w13_weight, self.w13_bias)
        h1, h3 = hidden.split(self._hidden_dim, dim=-1)  # type: ignore[no-untyped-call]  # Tensor.split is unannotated
        gate = F.silu(h1)
        x = gate * h3
        x = self.w2(x)
        return x


def build_ffn(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    activation: str = "SiLU",
) -> nn.Module:
    """
    Return a `SwiGLUFFN` for activation "SwiGLU", else an `FFN`.

    Any other activation is the name of a `torch.nn` module.
    """
    if activation == "SwiGLU":
        return SwiGLUFFN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )
    return FFN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        activation=activation,
    )
