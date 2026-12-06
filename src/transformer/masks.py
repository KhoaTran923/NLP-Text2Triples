"""Attention masks: True means "may attend", False "blocked". All masks broadcast against attention scores
[batch, heads, query_len, key_len]."""

from __future__ import annotations

import torch
from torch import Tensor


def padding_mask(ids: Tensor, pad_id: int) -> Tensor:
    """[B, T] token ids -> [B, 1, 1, T], True at real tokens: no query attends to padding."""
    return (ids != pad_id)[:, None, None, :]


def causal_mask(length: int, device: torch.device | None = None) -> Tensor:
    """[1, 1, T, T], True on and below the diagonal: position i sees positions <= i only."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]


def decoder_self_mask(tgt_ids: Tensor, pad_id: int) -> Tensor:
    """Mask of the decoder's masked self-attention: causal and no padded keys, [B, 1, T, T]."""
    return padding_mask(tgt_ids, pad_id) & causal_mask(tgt_ids.size(1), tgt_ids.device)
