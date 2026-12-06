"""Encoder-decoder Transformer for text -> linearised triples. Baseline = Transformer base: 6 + 6 layers,
d_model 512, 8 heads, d_ff 2048, dropout 0.1, Post-LN, sinusoidal positions, embeddings scaled by
sqrt(d_model) and tied with the output projection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from src.transformer.layers import DecoderLayer, EncoderLayer, LayerNorm, PositionalEncoding, TokenEmbedding
from src.transformer.masks import decoder_self_mask, padding_mask


@dataclass
class TransformerConfig:
    vocab_size: int
    pad_id: int = 0
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    dropout: float = 0.1  # embeddings + positions, every sub-layer output, FFN hidden layer
    attn_dropout: float = 0.1  # attention weights
    max_len: int = 512  # longest sequence the positional encoding covers
    norm_first: bool = False  # False = Post-LN (paper, baseline); True = Pre-LN
    ln_eps: float = 1e-5

    def to_dict(self) -> dict:
        return asdict(self)


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.attn_dropout, cfg.norm_first,
                         cfg.ln_eps)
            for _ in range(cfg.n_encoder_layers))
        # Pre-LN leaves the residual stream un-normalised, so the stack ends with one more LayerNorm.
        self.final_norm = LayerNorm(cfg.d_model, cfg.ln_eps) if cfg.norm_first else None

    def forward(self, x: Tensor, src_mask: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.final_norm(x) if self.final_norm is not None else x


class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.attn_dropout, cfg.norm_first,
                         cfg.ln_eps)
            for _ in range(cfg.n_decoder_layers))
        self.final_norm = LayerNorm(cfg.d_model, cfg.ln_eps) if cfg.norm_first else None

    def forward(self, y: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor) -> Tensor:
        for layer in self.layers:
            y = layer(y, memory, src_mask, tgt_mask)
        return self.final_norm(y) if self.final_norm is not None else y

    def step(self, y: Tensor, caches: list[dict[str, Tensor]], src_mask: Tensor, position: int) -> Tensor:
        for layer, cache in zip(self.layers, caches):
            y = layer.step(y, cache, src_mask, position)
        return self.final_norm(y) if self.final_norm is not None else y


class Seq2SeqTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.positional = PositionalEncoding(cfg.d_model, cfg.max_len)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.output_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Xavier-uniform weights and zero biases for every linear map; the
        embedding keeps its N(0, d_model^-0.5) initialisation."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def embed(self, ids: Tensor, offset: int = 0) -> Tensor:
        """Token embedding * sqrt(d_model) + positional encoding, then dropout."""
        return self.embed_dropout(self.positional(self.embedding(ids), offset))

    def encode(self, src_ids: Tensor, src_mask: Tensor | None = None) -> Tensor:
        if src_mask is None:
            src_mask = padding_mask(src_ids, self.cfg.pad_id)
        return self.encoder(self.embed(src_ids), src_mask)

    def decode(self, tgt_in: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor | None = None) -> Tensor:
        if tgt_mask is None:
            tgt_mask = decoder_self_mask(tgt_in, self.cfg.pad_id)
        return self.decoder(self.embed(tgt_in), memory, src_mask, tgt_mask)

    def project(self, hidden: Tensor) -> Tensor:
        """Decoder states -> logits over the vocabulary (tied output projection)."""
        return self.embedding.project(hidden, self.output_bias)

    def forward(self, src_ids: Tensor, tgt_in: Tensor) -> Tensor:
        """Teacher forcing: src [B, S], decoder input <bos> y1 .. yn [B, T] -> logits [B, T, V]."""
        src_mask = padding_mask(src_ids, self.cfg.pad_id)
        memory = self.encode(src_ids, src_mask)
        return self.project(self.decode(tgt_in, memory, src_mask))

    # ---------------------------------------------------------- incremental decoding
    def init_decoder_cache(self, memory: Tensor, max_len: int) -> list[dict[str, Tensor]]:
        """One cache per decoder layer for feeding up to max_len positions (<bos> included)."""
        if max_len > self.cfg.max_len:
            raise ValueError(f"max_len {max_len} exceeds the positional encoding's {self.cfg.max_len}")
        return [layer.init_cache(memory, max_len) for layer in self.decoder.layers]

    def decode_step(self, ids: Tensor, position: int, caches: list[dict[str, Tensor]], src_mask: Tensor) -> Tensor:
        """ids [B]: the token at `position` of every sequence (<bos> at position 0).
        Returns the logits [B, V] of the token at position + 1 and fills `caches`.
        Feeding a sequence token by token gives the logits of forward() on it."""
        y = self.embed(ids[:, None], offset=position)
        return self.project(self.decoder.step(y, caches, src_mask, position)[:, 0])

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
