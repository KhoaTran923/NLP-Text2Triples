"""Copy mechanism (pointer-generator): P(w) = p_gen P_vocab(w) + (1 - p_gen) * copy attention on source tokens w.
Byte-level BPE has no unknown token and an entity has the same ids in the text and the target, so copying adds the
attention mass to vocabulary ids and needs no extended vocabulary."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.transformer.attention import scaled_dot_product_attention


class PointerGenerator(nn.Module):
    """Single-head copy attention of the final decoder state over the encoder output, mixed with the vocabulary
    distribution by p_gen = sigmoid(w [state; context; decoder input] + b). Returns log-probabilities, which
    callers use as logits: log_softmax and argmax leave them unchanged."""

    def __init__(self, d_model: int):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(3 * d_model, 1)

    def keys(self, memory: Tensor) -> Tensor:
        """Keys of the copy attention [B, S, d_model]; generation computes them once per text."""
        return self.w_k(memory)

    def mix(self, logits: Tensor, hidden: Tensor, dec_input: Tensor, keys: Tensor, memory: Tensor,
            src_ids: Tensor, src_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """logits [B, T, V], decoder states and inputs [B, T, d], keys and memory [B, S, d], src_ids [B, S], src_mask
        [B, 1, 1, S] -> log P [B, T, V], p_gen [B, T, 1], copy attention [B, T, S]; at least float32, no epsilon."""
        dtype = torch.promote_types(logits.dtype, torch.float32)  # bf16 under autocast -> float32
        context, weights = scaled_dot_product_attention(self.w_q(hidden), keys, memory, src_mask[:, 0])
        gate = self.gate(torch.cat([hidden, context, dec_input], dim=-1)).to(dtype)
        weights = weights.to(dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True)  # CPU autocast leaves the softmax in bf16
        index = src_ids[:, None, :].expand(-1, weights.size(1), -1)
        copy = torch.zeros(logits.shape, dtype=dtype, device=logits.device).scatter_add_(-1, index, weights)
        present = copy > 0  # log(0) is never evaluated, so its gradient cannot turn into NaN
        log_copy = torch.log(torch.where(present, copy, torch.ones_like(copy))) + F.logsigmoid(-gate)
        log_copy = torch.where(present, log_copy, torch.full_like(log_copy, float("-inf")))
        log_gen = F.logsigmoid(gate) + torch.log_softmax(logits.to(dtype), dim=-1)
        return torch.logaddexp(log_gen, log_copy), torch.sigmoid(gate), weights

    def forward(self, logits: Tensor, hidden: Tensor, dec_input: Tensor, keys: Tensor, memory: Tensor,
                src_ids: Tensor, src_mask: Tensor) -> Tensor:
        return self.mix(logits, hidden, dec_input, keys, memory, src_ids, src_mask)[0]
