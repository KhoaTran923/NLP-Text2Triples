"""Cross-entropy with label smoothing."""

from __future__ import annotations

import torch
from torch import Tensor


def label_smoothed_nll(logits: Tensor, target: Tensor, ignore_index: int,
                       smoothing: float = 0.0) -> tuple[Tensor, Tensor, Tensor]:
    """Per target token (1 - eps) * (-log p[y]) + eps * mean_v(-log p[v]), averaged over non-padding targets, in
    float32; equals F.cross_entropy(..., ignore_index, label_smoothing=eps). Returns (smoothed loss, plain NLL,
    token count); the plain NLL is what the validation loss and perplexity report."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    keep = target != ignore_index
    safe_target = target.masked_fill(~keep, 0)
    nll = -log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    uniform = -log_probs.mean(dim=-1)
    per_token = (1.0 - smoothing) * nll + smoothing * uniform
    n_tokens = keep.sum()
    denom = n_tokens.clamp(min=1)
    return (per_token * keep).sum() / denom, (nll * keep).sum() / denom, n_tokens
