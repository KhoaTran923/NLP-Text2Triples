"""Re-implementation of the *official* full-triple score, for cross-checking only.

The official WebNLG+ 2020 script reports a "full triple" P/R/F1 that is **macro
over distinct triples** (every distinct normalized triple string is one binary
class; precision/recall/F1 are computed per class and averaged). The
assignment's headline metric is the *micro* variant in :mod:`kgt.eval.metrics`.
This module reproduces the official formula with our own code so that
``scripts/crosscheck_official.py`` can compare it with the real script's output
(quotes are kept, as the script does); that comparison has not been run yet.
It is never used to report project results.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from .normalize import _CAMEL, _TRAILING_PAREN


def official_style_joined(triple: Sequence[str], quotes: str = "keep") -> str:
    """Normalize the way the official script does: on the joined ``S | P | O`` string.

    Only used by tests and the cross-check to prove that the per-component
    implementation in :mod:`kgt.eval.normalize` is equivalent; it is not used by the metrics.
    """
    if len(triple) != 3:
        raise ValueError(f"a triple needs exactly 3 components, got {len(triple)}")
    text = " | ".join(triple)
    if quotes == "strip":
        text = text.replace('"', "")
    text = _CAMEL.sub(r"\1 \2", text).lower()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    parts = text.split(" | ")
    match = _TRAILING_PAREN.match(parts[-1])
    if match:
        parts[-1] = match.group(1)
    return " | ".join(parts)


def official_fulltriple_macro(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]]],
    quotes: str = "keep",
) -> dict[str, float]:
    """Macro P/R/F1 over distinct triple classes (sklearn ``average='macro'`` semantics).

    Classes are the union of all normalized triples in ``golds`` and ``preds``.
    Per class: precision = TP / predicted-positives, recall = TP / gold-positives
    (0 when the denominator is 0, sklearn's default), F1 = 2TP / (2TP + FP + FN).
    """
    if len(golds) != len(preds):
        raise ValueError("golds and preds differ in length")
    gold_sets = [{official_style_joined(t, quotes) for t in g} for g in golds]
    pred_sets = [{official_style_joined(t, quotes) for t in p} for p in preds]
    classes = set().union(*gold_sets, *pred_sets)
    tp: dict[str, int] = dict.fromkeys(classes, 0)
    gp: dict[str, int] = dict.fromkeys(classes, 0)  # gold positives
    pp: dict[str, int] = dict.fromkeys(classes, 0)  # predicted positives
    for g, p in zip(gold_sets, pred_sets):
        for c in g:
            gp[c] += 1
        for c in p:
            pp[c] += 1
        for c in g & p:
            tp[c] += 1
    if not classes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prec = sum(tp[c] / pp[c] if pp[c] else 0.0 for c in classes) / len(classes)
    rec = sum(tp[c] / gp[c] if gp[c] else 0.0 for c in classes) / len(classes)
    f1 = sum(2 * tp[c] / (pp[c] + gp[c]) if pp[c] + gp[c] else 0.0 for c in classes) / len(classes)
    return {"precision": prec, "recall": rec, "f1": f1}
