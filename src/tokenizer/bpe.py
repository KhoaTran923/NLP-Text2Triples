"""Byte-level BPE shared by sources and targets, so no input is ever unknown. Target fields are encoded one by
one like words of running text, so an entity gets the same ids in the text and in the target. decode_target
is the inverse and keeps malformed sequences malformed, so the evaluator can flag them."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer

from src.data.linearize import MARKERS

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>") + MARKERS
_MARKER_SPLIT = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")


class TripleTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        ids = {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in ids.items() if i is None]
        if missing:
            raise ValueError(f"tokenizer lacks special tokens {missing}")
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (ids[t] for t in SPECIAL_TOKENS[:4])
        self.marker_to_id = {m: ids[m] for m in MARKERS}
        self.id_to_marker = {i: m for m, i in self.marker_to_id.items()}
        self._field_cache: dict[str, list[int]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "TripleTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    # ------------------------------------------------------------------ encoding
    def encode_source(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_sources(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(list(texts), add_special_tokens=False)]

    def _encode_field(self, field: str) -> list[int]:
        ids = self._field_cache.get(field)
        if ids is None:
            ids = self.tok.encode(field, add_special_tokens=False).ids  # prefix space added by ByteLevel
            self._field_cache[field] = ids
        return ids

    def encode_target(self, target: str) -> list[int]:
        """Linearised target -> ids (no <bos>/<eos>)."""
        ids: list[int] = []
        for piece in _MARKER_SPLIT.split(target):
            if piece in self.marker_to_id:
                ids.append(self.marker_to_id[piece])
            elif piece.strip():
                ids.extend(self._encode_field(piece.strip()))
        return ids

    def encode_targets(self, targets: Iterable[str]) -> list[list[int]]:
        return [self.encode_target(t) for t in targets]

    # ------------------------------------------------------------------ decoding
    def decode_target(self, ids: Iterable[int]) -> str:
        """Ids -> linearised string. Stops at <eos>; skips <pad> and <bos>."""
        out: list[str] = []
        span: list[int] = []

        def flush() -> None:
            if span:
                text = self.tok.decode(span, skip_special_tokens=True).strip()
                if text:
                    out.append(text)
                span.clear()

        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            if i in self.id_to_marker:
                flush()
                out.append(self.id_to_marker[i])
            else:
                span.append(i)
        flush()
        return " ".join(out)
