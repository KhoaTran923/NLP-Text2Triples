"""Scaled dot-product and multi-head attention. One MultiHeadAttention class serves encoder self-attention,
decoder masked self-attention (causal + padding mask) and encoder-decoder attention (key = value = memory)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None,
                                 dropout: nn.Module | None = None) -> tuple[Tensor, Tensor]:
    """softmax(Q K^T / sqrt(d_k)) V; q [..., Tq, d_k], k [..., Tk, d_k], v [..., Tk, d_v], mask True = may attend.
    Blocked scores get the most negative finite value: weight exactly 0; a fully blocked row is uniform, not NaN.
    Returns the output [..., Tq, d_v] and the weights [..., Tq, Tk] (before dropout)."""
    scores = (q / math.sqrt(q.size(-1))) @ k.transpose(-2, -1)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    attended = dropout(weights) if dropout is not None else weights
    return attended @ v, weights


class MultiHeadAttention(nn.Module):
    """Concat(head_1..head_h) W_O with head_i = Attention(Q W_Q^i, K W_K^i, V W_V^i) of size d_k = d_model / h.
    The h projections of Q, K and V are each one d_model x d_model matrix, reshaped into heads."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        """[B, T, d_model] -> [B, h, T, d_k]"""
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2)

    def project_kv(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Keys and values projected and split into heads, [B, h, T, d_k] each.
        Generation computes them once and caches them (see DecoderLayer.step)."""
        return self._split_heads(self.w_k(key)), self._split_heads(self.w_v(value))

    def attend(self, query: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None,
               need_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Attention of `query` [B, Tq, d_model] over keys/values already split into heads."""
        q = self._split_heads(self.w_q(query))
        heads, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        b, _, t, _ = heads.shape
        out = self.w_o(heads.transpose(1, 2).reshape(b, t, self.n_heads * self.d_k))  # concat heads
        return (out, weights) if need_weights else out

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None,
                need_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        k, v = self.project_kv(key, value)
        return self.attend(query, k, v, mask, need_weights)
