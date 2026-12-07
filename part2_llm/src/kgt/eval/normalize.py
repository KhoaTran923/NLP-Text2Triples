"""Triple normalization used by every metric in this project.

Follows the preprocessing of the official WebNLG+ 2020 Text-to-RDF script (re-implemented,
not copied): split camelCase and lower-case, ``_`` -> space, collapse whitespace, and drop
a trailing parenthetical of the **object only** (``Foo_(bar)`` -> ``foo``).
``quotes="strip"`` (default, headline numbers) removes every ``"`` first;
``quotes="keep"`` ("strict-raw") leaves them, as the official full-triple score appears to do.
Unicode is never stripped or folded (``Estadio`` and ``Estádio`` stay different).
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

Triple = tuple[str, str, str]

_CAMEL = re.compile(r"([a-z])([A-Z])")
_TRAILING_PAREN = re.compile(r"^(.*?)(\s\((.*?)\))$")
_VALID_QUOTES = ("strip", "keep")


def _normalize_text(text: str, quotes: str) -> str:
    if quotes == "strip":
        text = text.replace('"', "")
    text = _CAMEL.sub(r"\1 \2", text).lower()
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def normalize_triple(triple: Sequence[str], quotes: str = "strip") -> Triple:
    """Normalize one ``(subject, predicate, object)`` triple.

    Raises ``ValueError`` if it does not have exactly three components or if
    ``quotes`` is not ``"strip"``/``"keep"``.
    """
    if quotes not in _VALID_QUOTES:
        raise ValueError(f"quotes must be one of {_VALID_QUOTES}, got {quotes!r}")
    if len(triple) != 3:
        raise ValueError(f"a triple needs exactly 3 components, got {len(triple)}: {triple!r}")
    subj, pred, obj = (_normalize_text(part, quotes) for part in triple)
    match = _TRAILING_PAREN.match(obj)
    if match:
        obj = match.group(1)
    return subj, pred, obj


def normalize_label(text: str, quotes: str = "strip") -> str:
    """Normalize one entity or predicate label the same way in every position.

    Same text rules as :func:`normalize_triple` but **without** the object-only parenthetical
    rule, so ``Castle_(comics)`` and ``Castle_(novel)`` stay distinct and an entity gets the
    same id as subject and as object. Used for Knowledge Graph node ids, never for scoring.
    """
    if quotes not in _VALID_QUOTES:
        raise ValueError(f"quotes must be one of {_VALID_QUOTES}, got {quotes!r}")
    return _normalize_text(str(text), quotes)


def normalize_set(triples: Iterable[Sequence[str]], quotes: str = "strip") -> frozenset[Triple]:
    """Normalize and de-duplicate a collection of triples (order is irrelevant)."""
    return frozenset(normalize_triple(t, quotes) for t in triples)

