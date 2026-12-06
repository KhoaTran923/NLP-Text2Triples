"""Tokenised examples, length-bucketed token batches and padding with teacher forcing."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch
from torch import Tensor

if TYPE_CHECKING:
    from src.tokenizer.bpe import TripleTokenizer


@dataclass
class Example:
    id: str
    src: list[int]  # source text ids
    tgt: list[int]  # target ids, without <bos> / <eos>


def encode_rows(rows: Sequence[dict], tokenizer: TripleTokenizer, max_src_len: int,
                max_tgt_len: int) -> tuple[list[Example], dict]:
    """Tokenise processed rows. Sources longer than max_src_len and targets whose
    decoder sequence (target + <eos>) is longer than max_tgt_len are truncated;
    the counts come back so the caller can report them."""
    sources = tokenizer.encode_sources([r["text"] for r in rows])
    targets = tokenizer.encode_targets([r["target"] for r in rows])
    examples, cut_src, cut_tgt = [], 0, 0
    for r, src, tgt in zip(rows, sources, targets):
        if len(src) > max_src_len:
            src, cut_src = src[:max_src_len], cut_src + 1
        if len(tgt) + 1 > max_tgt_len:
            tgt, cut_tgt = tgt[:max_tgt_len - 1], cut_tgt + 1
        examples.append(Example(r["id"], src, tgt))
    return examples, {"truncated_sources": cut_src, "truncated_targets": cut_tgt}


def example_cost(e: Example) -> int:
    """Padded length an example adds per batch row: max(source, decoder sequence)."""
    return max(len(e.src), len(e.tgt) + 1)


def make_batches(examples: Sequence[Example], max_tokens: int, rng: random.Random | None = None) -> list[list[int]]:
    """Group example indices into batches of similar length with batch_size * max(src, tgt + 1) <= max_tokens.
    With `rng`, equal lengths are shuffled before sorting and the batch order is shuffled, so epochs differ."""
    order = list(range(len(examples)))
    if rng is not None:
        rng.shuffle(order)
    order.sort(key=lambda i: (len(examples[i].src), len(examples[i].tgt)))  # stable: ties stay shuffled
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        cost = example_cost(examples[i])
        if current and max(longest, cost) * (len(current) + 1) > max_tokens:
            batches.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, cost)
    if current:
        batches.append(current)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def pad_sources(examples: Sequence[Example], pad_id: int) -> Tensor:
    src = torch.full((len(examples), max(len(e.src) for e in examples)), pad_id, dtype=torch.long)
    for k, e in enumerate(examples):
        src[k, :len(e.src)] = torch.tensor(e.src, dtype=torch.long)
    return src


def collate(examples: Sequence[Example], pad_id: int, bos_id: int, eos_id: int) -> tuple[Tensor, Tensor, Tensor]:
    """Teacher forcing: returns source [B, S], decoder input <bos> y1 .. yn [B, T] and
    labels y1 .. yn <eos> [B, T], all padded with pad_id (T = longest target + 1)."""
    t = max(len(e.tgt) for e in examples) + 1
    tgt_in = torch.full((len(examples), t), pad_id, dtype=torch.long)
    tgt_out = torch.full((len(examples), t), pad_id, dtype=torch.long)
    for k, e in enumerate(examples):
        ids = torch.tensor(e.tgt, dtype=torch.long)
        tgt_in[k, 0] = bos_id
        tgt_in[k, 1:len(e.tgt) + 1] = ids
        tgt_out[k, :len(e.tgt)] = ids
        tgt_out[k, len(e.tgt)] = eos_id
    return pad_sources(examples, pad_id), tgt_in, tgt_out
