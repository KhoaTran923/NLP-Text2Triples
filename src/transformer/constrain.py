"""Constrained decoding of entities: a subject or object may only be a span of words of the text (outer punctuation
and quotes stripped, a final 's dropped) or an entity of the training targets. Every allowed string is encoded the
way a target field is, so the check runs on token ids; predicates are not constrained."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Callable, Iterable, Sequence

import torch
from torch import Tensor

from src.data.linearize import O, P, S
from src.tokenizer.bpe import TripleTokenizer

_LEAD = "\"'([{"
_TRAIL = "\"')]},.;:!?"
_POSSESSIVE = re.compile(r"['’]s$")
_EMPTY: frozenset[int] = frozenset()

Index = tuple[dict[tuple[int, ...], set[int]], set[tuple[int, ...]]]  # next tokens of each prefix; complete ones


def text_spans(text: str, max_words: int = 12) -> set[str]:
    """Every run of 1..max_words whitespace-separated words of the text, as is and with its outer punctuation,
    quotes and a final 's removed."""
    words = text.split()
    spans: set[str] = set()
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + max_words) + 1):
            span = " ".join(words[i:j])
            for v in (span, span.lstrip(_LEAD), span.rstrip(_TRAIL), span.strip(_LEAD + _TRAIL)):
                spans.add(v)
                spans.add(_POSSESSIVE.sub("", v).rstrip(_TRAIL))
    spans.discard("")
    return spans


def build_index(sequences: Iterable[Sequence[int]]) -> Index:
    children: dict[tuple[int, ...], set[int]] = defaultdict(set)
    complete: set[tuple[int, ...]] = set()
    for seq in sequences:
        seq = tuple(seq)
        if not seq:
            continue
        for k in range(len(seq)):
            children[seq[:k]].add(seq[k])
        complete.add(seq)
    return dict(children), complete


class EntityConstraint:
    """Holds the training entities and the texts to decode; batch() gives the per-step ban for some of the texts."""

    def __init__(self, tk: TripleTokenizer, train_entities: Iterable[str], texts: Sequence[str], max_words: int = 12):
        self.tk, self.texts, self.max_words = tk, list(texts), max_words
        self.s_id, self.p_id, self.o_id = (tk.marker_to_id[m] for m in (S, P, O))
        self.stop_ids = {tk.eos_id, tk.pad_id}
        self.train = build_index(self.encode(sorted({e.strip() for e in train_entities} - {""})))

    def encode(self, fields: Sequence[str]) -> list[list[int]]:
        """Fields -> ids, exactly as TripleTokenizer.encode_target encodes a (stripped) field."""
        return [e.ids for e in self.tk.tok.encode_batch(list(fields), add_special_tokens=False)] if fields else []

    def text_indexes(self, texts: Iterable[int]) -> dict[int, Index]:
        spans = {i: text_spans(self.texts[i], self.max_words) for i in set(texts)}
        unique = sorted(set().union(*spans.values()))
        ids = dict(zip(unique, map(tuple, self.encode(unique))))
        return {i: build_index(ids[s] for s in ss) for i, ss in spans.items()}

    def allowed(self, index: Index, generated: Sequence[int]) -> set[int] | None:
        """Tokens allowed next after `generated` (ids without <bos>) given a text's index, or None if unconstrained:
        outside a subject or object, after the output has ended, or off the index."""
        j = len(generated) - 1
        while j >= 0 and generated[j] not in (self.s_id, self.p_id, self.o_id):
            j -= 1
        if j < 0 or generated[j] == self.p_id:
            return None
        field = tuple(generated[j + 1:])
        if self.stop_ids.intersection(field):
            return None
        kids = index[0].get(field, _EMPTY) | self.train[0].get(field, _EMPTY)  # a new set: the index is not changed
        done = field in index[1] or field in self.train[1]
        if not kids and not done:
            return None
        if done:
            kids = kids | ({self.p_id} if generated[j] == self.s_id else {self.s_id, self.tk.eos_id})
        return set(kids)

    def batch(self, texts: Sequence[int], beam_size: int = 1) -> Callable[[Tensor], Tensor | None]:
        """Ban for a decoding batch whose row r belongs to text texts[r // beam_size]: history [R, t] of generated
        ids -> bool [R, vocab], True where a token is not allowed, or None if no row is constrained."""
        indexes, vocab = self.text_indexes(texts), self.tk.vocab_size

        def ban(history: Tensor) -> Tensor | None:
            rows, cols, constrained = [], [], []
            for r, generated in enumerate(history.tolist()):
                allowed = self.allowed(indexes[texts[r // beam_size]], generated)
                if allowed is not None:
                    constrained.append(r)
                    rows.extend([r] * len(allowed))
                    cols.extend(allowed)
            if not constrained:
                return None
            out = torch.zeros(history.size(0), vocab, dtype=torch.bool)
            out[constrained] = True
            out[rows, cols] = False
            return out.to(history.device)

        return ban
