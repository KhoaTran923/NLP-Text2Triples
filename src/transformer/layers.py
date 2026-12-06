"""Building blocks: token embedding with tied output projection, sinusoidal
positional encoding, layer normalisation, position-wise feed-forward network,
residual connections, and the encoder / decoder layers."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.transformer.attention import MultiHeadAttention


class TokenEmbedding(nn.Module):
    """Embedding lookup scaled by sqrt(d_model). One matrix serves the encoder input, the decoder input and the
    output projection (weight tying), since sources and targets share one vocabulary."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.weight[pad_id].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, ids: Tensor) -> Tensor:
        return F.embedding(ids, self.weight) * self.scale

    def project(self, hidden: Tensor, bias: Tensor | None = None) -> Tensor:
        """Output projection with the tied weights: logits = h W^T (+ b)."""
        logits = hidden @ self.weight.t()
        return logits + bias if bias is not None else logits


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding added to the embeddings:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        if d_model % 2:
            raise ValueError("d_model must be even for the sin/cos encoding")
        position = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)
        div = torch.pow(10000.0, torch.arange(0, d_model, 2, dtype=torch.float64) / d_model)
        pe = torch.zeros(max_len, d_model, dtype=torch.float64)
        pe[:, 0::2] = torch.sin(position / div)
        pe[:, 1::2] = torch.cos(position / div)
        self.register_buffer("pe", pe.float(), persistent=False)  # recomputed, not saved

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """x [B, T, d_model] holds positions offset .. offset + T - 1 (offset > 0 when
        generation feeds one new token at a time)."""
        end = offset + x.size(1)
        if end > self.pe.size(0):
            raise ValueError(f"position {end - 1} exceeds max_len {self.pe.size(0)}")
        return x + self.pe[offset:end]


class LayerNorm(nn.Module):
    """LN(x) = gamma * (x - mean) / sqrt(var + eps) + beta over the feature
    dimension, with the biased variance (same definition as nn.LayerNorm).
    Half-precision inputs (bf16 autocast) are normalised in float32."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        if dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return (self.gamma * y + self.beta).to(dtype)


class FeedForward(nn.Module):
    """Position-wise FFN: FFN(x) = max(0, x W1 + b1) W2 + b2,
    with dropout on the hidden activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(self.dropout(torch.relu(self.w1(x))))


class Residual(nn.Module):
    """Residual connection + layer normalisation around one sub-layer. Post-LN (baseline):
    LayerNorm(x + Dropout(Sublayer(x))); Pre-LN: x + Dropout(Sublayer(LayerNorm(x)))."""

    def __init__(self, d_model: int, dropout: float, norm_first: bool, eps: float = 1e-5):
        super().__init__()
        self.norm = LayerNorm(d_model, eps)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """Self-attention -> Add & Norm -> feed-forward -> Add & Norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_dropout: float,
                 norm_first: bool, eps: float = 1e-5):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.attn_block = Residual(d_model, dropout, norm_first, eps)
        self.ffn_block = Residual(d_model, dropout, norm_first, eps)

    def forward(self, x: Tensor, src_mask: Tensor) -> Tensor:
        x = self.attn_block(x, lambda h: self.self_attn(h, h, h, src_mask))
        return self.ffn_block(x, self.ffn)


class DecoderLayer(nn.Module):
    """Masked self-attention -> Add & Norm -> encoder-decoder attention -> Add & Norm
    -> feed-forward -> Add & Norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, attn_dropout: float,
                 norm_first: bool, eps: float = 1e-5):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.self_block = Residual(d_model, dropout, norm_first, eps)
        self.cross_block = Residual(d_model, dropout, norm_first, eps)
        self.ffn_block = Residual(d_model, dropout, norm_first, eps)

    def forward(self, y: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor) -> Tensor:
        y = self.self_block(y, lambda h: self.self_attn(h, h, h, tgt_mask))
        y = self.cross_block(y, lambda h: self.cross_attn(h, memory, memory, src_mask))
        return self.ffn_block(y, self.ffn)

    # ---------------------------------------------------------- incremental decoding
    def init_cache(self, memory: Tensor, max_len: int) -> dict[str, Tensor]:
        """Cache for up to max_len positions: cross-attention keys/values of the encoder output (computed once) and
        room for the self-attention keys/values, allocated once and filled in place (growing it with torch.cat
        at every step fragments the CUDA memory cache)."""
        k, v = self.cross_attn.project_kv(memory, memory)
        b, h, _, d_k = k.shape
        return {"cross_k": k, "cross_v": v,
                "self_k": k.new_empty(b, h, max_len, d_k), "self_v": v.new_empty(b, h, max_len, d_k)}

    def step(self, y: Tensor, cache: dict[str, Tensor], src_mask: Tensor, position: int) -> Tensor:
        """One generation step: y [B, 1, d_model] is the token at `position`; its self-attention key/value goes into
        `cache`, so earlier positions are not recomputed; equals forward() on the whole prefix at its last position.
        Every cache tensor has the batch on dim 0, so beam search can reorder it."""

        def self_attention(h: Tensor) -> Tensor:
            k, v = self.self_attn.project_kv(h, h)
            cache["self_k"][:, :, position] = k[:, :, 0]
            cache["self_v"][:, :, position] = v[:, :, 0]
            end = position + 1
            return self.self_attn.attend(h, cache["self_k"][:, :, :end], cache["self_v"][:, :, :end])

        y = self.self_block(y, self_attention)
        y = self.cross_block(y, lambda h: self.cross_attn.attend(h, cache["cross_k"], cache["cross_v"], src_mask))
        return self.ffn_block(y, self.ffn)
