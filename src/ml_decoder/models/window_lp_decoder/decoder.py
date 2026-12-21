"""
Window decoder: an imprint model followed by an observable model.

The imprint model maps window features to next-imprint logits. The observable model
reads its feature columns (`obs_columns`) plus the next imprint as extra columns on
the check tokens, so the logical flip it returns is consistent with that imprint.
Each model is a `SubModel` with its own `ModelSettings`; both use the same irreps.
`check_token_of_det` and `read_imprint_logits` lay out the imprint head and are
shared with the joint window decoder (`joint`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import BlockStack
from .obs_inputs import obs_columns

#: Logit of an imprint slot no commit region can reach: it thresholds to 0 and stays
#: finite for the parity arithmetic and in bfloat16.
DEAD_SLOT_LOGIT = -1.0e4

if TYPE_CHECKING:
    from ml_decoder.config import ModelSettings

    from ..common.window.tokenizer import WindowLPTokenizer


def imprint_columns(
    bits: torch.Tensor, det_of_token: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """
    Place imprint bits on the token axis as extra feature columns.

    Column `s` of check token `t` holds the bit of detector `det_of_token[t]` of imprint
    round `s`, the inverse of the imprint head's gather. Non-check tokens are zero.

    Args:
        bits: `[batch_size, n_imprint_rounds * num_check_tokens]`, round-major, each
            round sorted by detector id.
        det_of_token: int64 `[num_check_tokens]`, check token to detector id within a
            round; the check tokens lead the token axis.
        num_tokens: Total token count.

    Returns:
        `[batch_size, num_tokens, n_imprint_rounds]` with the dtype of `bits`.

    """
    batch_size = bits.shape[0]
    n_imprint_rounds = bits.shape[-1] // det_of_token.numel()
    per_round = bits.reshape(batch_size, n_imprint_rounds, -1)
    on_checks = per_round[:, :, det_of_token].transpose(1, 2)
    after = num_tokens - det_of_token.numel()
    return F.pad(on_checks, (0, 0, 0, after))


def check_token_of_det(tokenizer: WindowLPTokenizer) -> npt.NDArray[np.int64]:
    """
    Return the tokenizer's `token_of_det`, the check token of each detector row.

    Raises:
        ValueError: If its length differs from `num_check_tokens`.

    """
    token_of_det = np.asarray(tokenizer.token_of_det, dtype=np.int64)
    if token_of_det.size != tokenizer.tokens.num_check_tokens:
        raise ValueError(
            f"the tokenizer maps {token_of_det.size} detector rows onto "
            f"{tokenizer.tokens.num_check_tokens} check tokens; the imprint head "
            "writes one logit per row and needs the two to agree"
        )
    return token_of_det


def read_imprint_logits(
    model: SubModel,
    x: torch.Tensor,
    token_of_det: torch.Tensor,
    live_round_idx: torch.Tensor,
    n_imprint_rounds: int,
) -> torch.Tensor:
    """
    Read next-imprint logits off the check tokens of a backbone output.

    `model`'s norm and head read the token of each detector row, one logit per live
    imprint round; the rounds outside `live_round_idx` hold `DEAD_SLOT_LOGIT`.

    Args:
        model: The model whose head is the imprint head.
        x: float `[batch_size, n_tokens, embed_dim]`, its backbone output; the check
            tokens lead the token axis.
        token_of_det: int64 `[num_check_tokens]`, the token of each detector row.
        live_round_idx: int64 `[n_live_rounds]`, the rounds the head predicts.
        n_imprint_rounds: Imprint rounds in total.

    Returns:
        `[batch_size, n_imprint_rounds * num_check_tokens]`, round-major, each round
        in detector-id order.

    """
    batch_size, n_det = x.shape[0], token_of_det.numel()
    det_logits = model.head(model.norm(x[:, token_of_det]))
    if live_round_idx.numel() < n_imprint_rounds:
        det_logits = det_logits.new_full(
            (batch_size, n_det, n_imprint_rounds), DEAD_SLOT_LOGIT
        ).index_copy(2, live_round_idx, det_logits)
    imprint_logits: torch.Tensor = det_logits.transpose(1, 2).reshape(
        batch_size, n_imprint_rounds * n_det
    )
    return imprint_logits


class InputProjection(nn.Module):
    """
    Bias-free linear embedding of binary features followed by an RMSNorm.

    The features are cast to the weight dtype, so a bf16 model reads float32 features.
    """

    def __init__(self, in_features: int, embed_dim: int) -> None:
        super().__init__()
        self.feat_linear = nn.Linear(in_features, embed_dim, bias=False)
        self.norm = nn.RMSNorm(embed_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Embed float `[batch_size, n_tokens, in_features]` to `embed_dim` features."""
        embedded: torch.Tensor = self.norm(
            self.feat_linear(features.to(self.feat_linear.weight.dtype))
        )
        return embedded


class SubModel(nn.Module):
    """
    One model of the window decoder: input projection, backbone, norm and head.

    `forward` embeds the features and runs the backbone; the decoder applies `norm`
    and `head` to the tokens it reads out.

    Args:
        in_features: Feature columns per token.
        settings: Backbone settings of the model.
        token_group_idx: int `[n_tokens]`, group element of each token the model
            runs on.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices.
        out_features: Head outputs per read-out token.

    """

    def __init__(
        self,
        in_features: int,
        settings: ModelSettings,
        token_group_idx: npt.NDArray[np.int32],
        irreps: dict[str, npt.NDArray[Any]],
        out_features: int,
    ) -> None:
        super().__init__()
        self.input_projection = InputProjection(in_features, settings.embed_dim)
        self.backbone = BlockStack(settings, token_group_idx, irreps)
        self.norm = nn.RMSNorm(settings.embed_dim)
        self.head = nn.Linear(settings.embed_dim, out_features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map `[batch_size, n_tokens, in_features]` to `[..., embed_dim]`."""
        hidden: torch.Tensor = self.backbone(self.input_projection(features))
        return hidden


class WindowLPDecoder(nn.Module):
    """
    Imprint model and observable model in one module.

    The imprint head predicts the live imprint rounds only
    (`WindowLPTokenizer.live_imprint_rounds`) and fills the others with
    `DEAD_SLOT_LOGIT`, so its logits keep the full imprint width. The imprint model
    runs on the check tokens alone. The module's own buffers derive from the
    tokenizer and are not persistent. The window decoder runs `imprint_stage` and
    `obs_stage`, with the imprint OSD (`common.window.imprint_repair`) between them.

    Args:
        tokenizer: Tokenizer of one body window; it gives the token axis, the window
            layout and the observable model's feature columns.
        imprint_settings: Backbone settings of the imprint model.
        obs_settings: Backbone settings of the observable model.
        irreps: Label to complex `[group_order, dim, dim]` irrep matrices of the
            code's group, shared by both models.

    Raises:
        ValueError: If the tokenizer's `token_of_det` does not cover the check tokens.

    """

    token_of_det: torch.Tensor
    det_of_token: torch.Tensor
    live_round_idx: torch.Tensor
    obs_kept: torch.Tensor
    obs_dirty: torch.Tensor

    def __init__(
        self,
        tokenizer: WindowLPTokenizer,
        imprint_settings: ModelSettings,
        obs_settings: ModelSettings,
        irreps: dict[str, npt.NDArray[Any]],
    ) -> None:
        super().__init__()
        tokens = tokenizer.tokens
        token_of_det = check_token_of_det(tokenizer)
        n_imprint_rounds = tokenizer.imprint_rounds
        live_rounds = np.flatnonzero(tokenizer.live_imprint_rounds)
        self._imprint_rounds = n_imprint_rounds
        self._num_tokens = tokens.num_tokens
        self._num_observables = tokens.num_observables
        self._obs_token_start = tokens.obs_token_start
        self.register_buffer(
            "token_of_det", torch.from_numpy(token_of_det), persistent=False
        )
        self.register_buffer(
            "live_round_idx",
            torch.from_numpy(live_rounds.astype(np.int64)),
            persistent=False,
        )
        self.register_buffer(
            "det_of_token",
            torch.from_numpy(np.asarray(tokenizer.det_of_token, np.int64)),
            persistent=False,
        )
        obs_cols = obs_columns(tokenizer)
        self.register_buffer(
            "obs_kept", torch.from_numpy(obs_cols.kept), persistent=False
        )
        self.register_buffer(
            "obs_dirty", torch.from_numpy(obs_cols.dirty), persistent=False
        )
        self.imprint_model = SubModel(
            tokenizer.feat_dim,
            imprint_settings,
            tokens.all_group_idx[: tokens.num_check_tokens],
            irreps,
            int(live_rounds.size),
        )
        self.obs_model = SubModel(
            obs_cols.width + n_imprint_rounds,
            obs_settings,
            tokens.all_group_idx,
            irreps,
            1,
        )

    def _imprint_hidden(self, features: torch.Tensor) -> torch.Tensor:
        """Run the imprint model on the check tokens alone, which lead the tokens."""
        hidden: torch.Tensor = self.imprint_model(features[:, : self._obs_token_start])
        return hidden

    def _obs_hidden(
        self, features: torch.Tensor, imprint_bits: torch.Tensor
    ) -> torch.Tensor:
        """
        Run the observable model on its feature columns with the next imprint appended.

        The input is the kept columns, then one dirty flag per buffer detector pair,
        then the next-imprint columns, in that order.
        """
        columns = imprint_columns(
            imprint_bits.to(features.dtype), self.det_of_token, self._num_tokens
        )
        kept = features[..., self.obs_kept]
        dirty = features[..., self.obs_dirty].sum(dim=-1)
        hidden: torch.Tensor = self.obs_model(torch.cat([kept, dirty, columns], dim=-1))
        return hidden

    def _obs_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Read logical-flip logits `[batch_size, n_obs]` off the observable tokens."""
        obs_repr = x[
            :, self._obs_token_start : self._obs_token_start + self._num_observables
        ]
        obs_logits: torch.Tensor = self.obs_model.head(
            self.obs_model.norm(obs_repr)
        ).squeeze(-1)
        return obs_logits

    def imprint_stage(self, features: torch.Tensor) -> torch.Tensor:
        """
        Run the imprint model.

        Args:
            features: float32 `[batch_size, n_tokens, feat_dim]`.

        Returns:
            Next-imprint logits `[batch_size, imprint_width]`.

        """
        return read_imprint_logits(
            self.imprint_model,
            self._imprint_hidden(features),
            self.token_of_det,
            self.live_round_idx,
            self._imprint_rounds,
        )

    def obs_stage(
        self, features: torch.Tensor, imprint_bits: torch.Tensor
    ) -> torch.Tensor:
        """Run the observable model on `imprint_bits`; return `[batch_size, n_obs]`."""
        return self._obs_logits(self._obs_hidden(features, imprint_bits))
