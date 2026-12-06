"""Parse a linearised output "<S> s <P> p <O> o ..." into canonical triples. ok is False when the output is
empty, yields no valid triple or has a malformed piece (text before the first marker, markers out of order,
a missing or empty field); valid triples are still returned and scored. Duplicates are kept."""

from __future__ import annotations

import re

from src.data.canon import Triple, canon
from src.data.linearize import MARKERS, O, P, S

_SPLIT = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")


def parse(output: str) -> tuple[list[Triple], bool]:
    pieces = _SPLIT.split(output or "")
    ok = not pieces[0].strip()  # nothing may come before the first marker
    pairs = list(zip(pieces[1::2], pieces[2::2]))  # (marker, text after it)

    triples: list[Triple] = []
    i = 0
    while i < len(pairs):
        window = pairs[i:i + 3]
        if [m for m, _ in window] == [S, P, O]:
            s, p, o = (canon(text) for _, text in window)
            if s and p and o:
                triples.append((s, p, o))
            else:
                ok = False
            i += 3
        else:  # malformed: resynchronise at the next <S>
            ok = False
            i += 1
            while i < len(pairs) and pairs[i][0] != S:
                i += 1
    return triples, ok and bool(triples)
