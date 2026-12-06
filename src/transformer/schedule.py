"""Learning-rate schedule of the original Transformer."""

from __future__ import annotations


def noam_lr(step: int, d_model: int, warmup: int, scale: float = 1.0) -> float:
    """lr = scale * d_model^-0.5 * min(step^-0.5, step * warmup^-1.5), step from 1: a linear rise for `warmup`
    steps to scale * (d_model * warmup)^-0.5 (7.0e-4 for 512 and 4000), then a decay as step^-0.5."""
    step = max(step, 1)
    return scale * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
