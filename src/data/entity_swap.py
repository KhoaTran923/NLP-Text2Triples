"""EntitySwap augmentation: rename entities consistently in a text and its triples, so that a name can only be
copied from the text, not recalled. Same idea as part 2's augment.py (used there for GRPO), written anew here."""

from __future__ import annotations

import random
import re
from typing import Sequence

from src.data.linearize import linearize

_WORD = re.compile(r"[^\W\d_]+|\d+")  # a run of letters (any script) or a run of digits
_DIGITS = "0123456789"
# capitalised function words, e.g. "The" in "The Velvet Underground": renaming them would rewrite sentence starts
_KEEP = {"the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "by", "with", "from"}


def is_verbatim(entity: str, text: str) -> bool:
    """True if `entity` occurs in `text` with the same case and not inside a longer word."""
    return bool(entity) and re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", text) is not None


def _renamable(word: str) -> bool:
    """Numbers and capitalised words carry the identity of a name; lower-case words stay."""
    return word.isdigit() or (word[0].isupper() and word.lower() not in _KEEP)


class EntitySwapper:
    """Made-up names come from pieces of the capitalised words of the train entities."""

    def __init__(self, train_rows: Sequence[dict]):
        pool = {w.capitalize() for r in train_rows for s, _, o in r["triples"]
                for w in _WORD.findall(s + " " + o) if len(w) >= 3 and w[0].isupper() and not w.isdigit()}
        if not pool:
            raise ValueError("no capitalised entity words in the train rows")
        self.words = sorted(pool)  # sorted: set order changes between processes

    def new_word(self, old: str, rng: random.Random) -> str:
        """1927 -> 3051 (same number of digits); FC -> BR (capitals, same length); Alan -> start of one pool
        word + end of another."""
        if old.isdigit():
            return "".join(rng.choice(_DIGITS) for _ in old)
        head, tail = rng.choice(self.words), rng.choice(self.words)
        made = head[:rng.randint(2, len(head))] + tail[rng.randint(1, len(tail) - 2):].lower()
        return made.upper()[:len(old)] if old.isupper() else made

    def swap(self, row: dict, rate: float, rng: random.Random) -> tuple[dict, int]:
        """Return (row with renamed entities, number of entities renamed). Each distinct subject/object written
        verbatim in the text is picked with probability `rate`; one word-for-word mapping then rewrites the text
        and every subject and object, so whatever was verbatim before stays verbatim. Predicates never change."""
        text = row["text"]
        mapping: dict[str, str] = {}
        picked = 0
        for entity in dict.fromkeys(e for s, _, o in row["triples"] for e in (s, o)):
            if not is_verbatim(entity, text) or rng.random() >= rate:
                continue
            words = [w for w in _WORD.findall(entity) if _renamable(w) and w not in mapping]
            if not words:
                continue
            picked += 1
            taken = set(_WORD.findall(text)) | set(mapping.values())
            for w in words:
                new = self.new_word(w, rng)
                for _ in range(20):  # two words must never merge into one name
                    if new != w and new not in taken:
                        break
                    new = self.new_word(w, rng)
                mapping[w] = new
                taken.add(new)
        if not mapping:
            return row, 0

        def rename(value: str) -> str:
            return _WORD.sub(lambda m: mapping.get(m.group(), m.group()), value)

        triples: list[list[str]] = []
        for s, p, o in row["triples"]:
            t = [rename(s), p, rename(o)]
            if t not in triples:
                triples.append(t)
        return dict(row, text=rename(text), triples=triples, target=linearize(triples)), picked
