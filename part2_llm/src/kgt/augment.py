"""Entity-swap data augmentation: teach the model to *copy* names it has never seen.

The training data repeats a small set of entities many times, so a model can fit it by
memorizing "text -> entity string" instead of copying the name from the input. Here a
random part of the entities gets a brand-new name, consistently in the text and in the
target triples; a new name cannot be recalled, only copied.

:meth:`EntitySwapper.swap` rewrites a sample in three steps:

1. Only subjects/objects written verbatim in the text are candidates (renaming
   ``United_States`` when the text says ``US`` would make an underivable target).
   **Known limitation:** the mapping of step 3 is per word, so an entity that is *not*
   verbatim but shares a word with a selected one is rewritten too (``United_States``
   can become ``Atlted_States`` while the text still says ``US``). A heuristic check
   flags 775 of 27,561 swaps on train at ``rate=0.5`` (with some false positives); the
   effect on training was not measured.
2. Each candidate is selected with probability ``rate``; each of its capitalized words
   and numbers is replaced by a made-up word (start of one training word + end of
   another) or random digits. Lower-case words and punctuation stay.
3. One word-for-word mapping rewrites the text and every subject and object, so
   anything verbatim before stays verbatim (also nested or partial mentions such as
   ``Texas`` in ``Wheeler, Texas`` or ``Bean`` for ``Alan Bean``).

Predicates never change; the word pool comes from the training samples only. Used by
GRPO v2 on the RL prompts (``kgt.llm.grpo``) and optionally by SFT
(``entity_swap_rate``, ``kgt.llm.sft.entity_swap_epochs``).
"""
from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Sequence

from .data import Sample

# One "word" for renaming: a run of letters (any alphabet) or a run of digits.
# "_" is excluded, so the words of the dataset form ``Alan_Bean`` are found as well.
_WORD = re.compile(r"[^\W\d_]+|\d+")
_DIGITS = "0123456789"


def entity_surface(component: str) -> str:
    """A subject/object as it would be written in a sentence: ``_`` -> space, no double quotes."""
    return component.replace("_", " ").replace('"', "").strip()


def is_verbatim(surface: str, text: str) -> bool:
    """True if ``surface`` occurs in ``text`` with the same letter case and not inside a longer word."""
    if not surface:
        return False
    return re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text) is not None


def _renamable(word: str) -> bool:
    """Words that carry the identity of a name: numbers and words starting with a capital letter."""
    return word.isdigit() or word[0].isupper()


class EntitySwapper:
    """Renames entities consistently in the text and the triples of a sample.

    ``train_samples`` supply the pool of word pieces for made-up names. All random
    choices come from one ``random.Random(seed)``, so a run is reproducible.
    """

    def __init__(self, train_samples: Sequence[Sample], seed: int = 0) -> None:
        self.rng = random.Random(seed)
        pool = set()
        for sample in train_samples:
            for subject, _, obj in sample.triples:
                for word in _WORD.findall(subject + " " + obj):
                    if len(word) >= 3 and word[0].isupper():
                        pool.add(word.capitalize())
        if not pool:
            raise ValueError("no capitalized entity words in the training samples")
        self.words = sorted(pool)   # sorted: the order of a set changes between Python processes

    def new_word(self, old: str) -> str:
        """A replacement with the look of ``old``.

        number             -> random digits, same count          ``1927`` -> ``3051``
        ALL CAPITALS       -> made-up capitals, same length       ``FC`` -> ``BR``
        Capitalized word   -> start of one pool word + end of another: ``Alek`` + ``mont``
        """
        if old.isdigit():
            return "".join(self.rng.choice(_DIGITS) for _ in old)
        head, tail = self.rng.choice(self.words), self.rng.choice(self.words)
        # at least 2 letters from each side (pool words have >= 3 letters)
        made = head[: self.rng.randint(2, len(head))] + tail[self.rng.randint(1, len(tail) - 2):].lower()
        return made.upper()[: len(old)] if old.isupper() else made

    def swap(self, sample: Sample, rate: float) -> Sample:
        """Return ``sample`` with each verbatim entity renamed with probability ``rate``.

        ``rate = 0`` returns the sample unchanged; ``rate = 1`` renames every entity
        that is written verbatim in the text.
        """
        # 1. pick entities and build the word -> new word mapping of this sample
        mapping: dict[str, str] = {}
        seen = set()
        for subject, _, obj in sample.triples:
            for component in (subject, obj):
                surface = entity_surface(component)
                if surface in seen:
                    continue
                seen.add(surface)
                if is_verbatim(surface, sample.text) and self.rng.random() < rate:
                    for word in _WORD.findall(surface):
                        if _renamable(word) and word not in mapping:
                            mapping[word] = self.new_word(word)
        if not mapping:
            return sample

        # 2. apply the same mapping, word by word, to the text and to all subjects/objects
        def rename(string: str) -> str:
            return _WORD.sub(lambda match: mapping.get(match.group(), match.group()), string)

        triples = tuple((rename(subject), predicate, rename(obj)) for subject, predicate, obj in sample.triples)
        return replace(sample, text=rename(sample.text), triples=triples)
