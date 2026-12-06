"""Linearised target shared by both methods: "<S> subject <P> predicate <O> object <S> ...". Triples keep
their dataset order (the evaluator ignores order); src.eval.parse.parse is the inverse."""

from __future__ import annotations

from typing import Iterable, Sequence

S, P, O = "<S>", "<P>", "<O>"
MARKERS = (S, P, O)


def linearize(triples: Iterable[Sequence[str]]) -> str:
    return " ".join(f"{S} {s} {P} {p} {O} {o}" for s, p, o in triples)
