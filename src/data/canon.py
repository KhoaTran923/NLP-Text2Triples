"""Canonical form of triple fields, the same for gold and predictions. Strict (every reported score): "_" ->
space, whitespace runs collapsed, enclosing double quotes removed, case kept. Lenient (error analysis only)
also lowercases and drops parenthesised text and all double quotes."""

from __future__ import annotations

import re
from typing import Iterable, Sequence, Tuple

Triple = Tuple[str, str, str]

_WS = re.compile(r"\s+")
_PAREN = re.compile(r"\([^()]*\)")


def canon(value: str) -> str:
    """Strict canonical form of one subject, predicate or object."""
    value = _WS.sub(" ", value.replace("_", " ")).strip()
    while len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1].strip()
    return value


def canon_lenient(value: str) -> str:
    """Lenient form for analysis: strict form, lowercased, no (...) text, no quotes."""
    value = canon(value).lower()
    previous = None
    while previous != value:  # nested parentheses go innermost first
        previous, value = value, _PAREN.sub(" ", value)
    return _WS.sub(" ", value.replace('"', " ")).strip()


def canon_triple(triple: Sequence[str], lenient: bool = False) -> Triple:
    f = canon_lenient if lenient else canon
    s, p, o = triple
    return (f(s), f(p), f(o))


def unique_triples(triples: Iterable[Sequence[str]], lenient: bool = False) -> list[Triple]:
    """Canonicalise, drop triples with an empty field, keep the first of duplicates."""
    out: list[Triple] = []
    seen: set[Triple] = set()
    for t in triples:
        c = canon_triple(t, lenient)
        if all(c) and c not in seen:
            seen.add(c)
            out.append(c)
    return out
