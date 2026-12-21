"""
GroupRoPE, the group-element rotary positional encoding of attention queries and keys.

Plans the rotation slots with `slot_plan`, builds their tables with `rot_tables`, and
rotates q and k per token at run time.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from ml_decoder.models.common.rot_tables import precompute_rot_tables
from ml_decoder.models.common.slot_plan import SlotGroup, build_quotient_slot_plan

__all__ = ["GroupRoPE"]


_UNROLL_MAX_D: int = 8


def _rot_group_bmm(
    rot: torch.Tensor, x: torch.Tensor, n_slots: int, slot_dim: int
) -> torch.Tensor:
    """
    Apply a slot group's per-token rotation matrices to a head-dimension slice.

    Args:
        rot: Rotation tables `[n_slots, n_tokens, slot_dim, slot_dim]`.
        x: Slice of q or k `[n_shots, n_tokens, n_heads, n_slots * slot_dim]`.
        n_slots: Number of rotation slots in the group.
        slot_dim: Width of each slot.

    Returns:
        The rotated slice, same shape as `x`.

    """
    batch_size, n_tokens, n_heads = x.shape[0], x.shape[1], x.shape[2]
    # Explicit multiply-adds let torch.compile fuse one Triton kernel per slot group,
    # where a batched matmul would pad the small slot dimension to the CUTLASS tile.
    if slot_dim > _UNROLL_MAX_D:
        out = torch.einsum(
            "stde,bthse->bthsd",
            rot,
            x.reshape(batch_size, n_tokens, n_heads, n_slots, slot_dim),
        )
        return out.reshape(batch_size, n_tokens, n_heads, n_slots * slot_dim)

    rot_bc = rot.permute(1, 0, 2, 3).unsqueeze(0).unsqueeze(2)
    x_s = x.reshape(batch_size, n_tokens, n_heads, n_slots, slot_dim)
    out_dims: list[torch.Tensor] = []
    for d in range(slot_dim):
        acc = rot_bc[..., d, 0] * x_s[..., 0]
        for e in range(1, slot_dim):
            acc = acc + rot_bc[..., d, e] * x_s[..., e]
        out_dims.append(acc)
    return torch.stack(out_dims, dim=-1).reshape(
        batch_size, n_tokens, n_heads, n_slots * slot_dim
    )


class GroupRoPE(nn.Module):
    """
    Group-element rotary positional encoding of q and k.

    Each token is rotated by the representation matrices of its group element, per
    rotation slot of the quotient slot plan (`build_quotient_slot_plan`). No
    learnable parameters: per slot dimension the module holds the tables gathered per
    token (`gathered_{q,k}_dim{slot_dim}`, persistent, float32
    `[n_slots, n_tokens, slot_dim, slot_dim]`). Head dimensions beyond the plan pass
    through unrotated.

    Args:
        token_group_idx: int `[n_tokens]`, group element of each token, from the
            tokenizer's token maps.
        irreps: Irrep matrices by irrep name, for `precompute_rot_tables`.
        head_dim: Attention head dimension the plan partitions.

    Attributes:
        plan: The rotation-slot plan in use.

    """

    def __init__(
        self,
        token_group_idx: npt.NDArray[np.int32],
        irreps: dict[str, npt.NDArray[Any]],
        head_dim: int,
    ) -> None:
        super().__init__()
        self.plan = build_quotient_slot_plan(irreps, head_dim)
        g_indices = torch.from_numpy(np.asarray(token_group_idx)).long()
        for group in self.plan.groups:
            slot_dim = group.slot_dim
            q_tables: list[torch.Tensor] = []
            k_tables: list[torch.Tensor] = []
            for slot in group.slots:
                q_table, k_table = precompute_rot_tables(
                    irreps, slot.irrep_idx, slot_dim, slot.kind
                )
                q_tables.append(q_table)
                k_tables.append(k_table)
            for side, tables in (("q", q_tables), ("k", k_tables)):
                rot_table = torch.stack(tables, dim=0)
                self.register_buffer(
                    f"gathered_{side}_dim{slot_dim}",
                    rot_table[:, g_indices, :, :].contiguous(),
                    persistent=True,
                )

    def _gathered_q(self, group: SlotGroup) -> torch.Tensor:
        return cast(torch.Tensor, getattr(self, f"gathered_q_dim{group.slot_dim}"))

    def _gathered_k(self, group: SlotGroup) -> torch.Tensor:
        return cast(torch.Tensor, getattr(self, f"gathered_k_dim{group.slot_dim}"))

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Rotate q and k by the group element of each token.

        Args:
            q: Queries `[n_shots, n_tokens, n_heads, head_dim]`.
            k: Keys, same shape as `q`.

        Returns:
            The rotated `(q, k)`, same shapes as the inputs.

        """
        if not self.plan.groups:
            return q, k

        q_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        head_cursor = 0

        for group in self.plan.groups:
            slot_dim = group.slot_dim
            n_slots = len(group.slots)
            hs = group.head_start
            he = hs + n_slots * slot_dim
            rot_q = self._gathered_q(group).to(q.dtype)
            rot_k = self._gathered_k(group).to(k.dtype)
            q_parts.append(_rot_group_bmm(rot_q, q[..., hs:he], n_slots, slot_dim))
            k_parts.append(_rot_group_bmm(rot_k, k[..., hs:he], n_slots, slot_dim))
            head_cursor = he

        if head_cursor < q.shape[-1]:
            q_parts.append(q[..., head_cursor:])
            k_parts.append(k[..., head_cursor:])

        q_out = torch.cat(q_parts, dim=-1)
        k_out = torch.cat(k_parts, dim=-1)

        return q_out, k_out
