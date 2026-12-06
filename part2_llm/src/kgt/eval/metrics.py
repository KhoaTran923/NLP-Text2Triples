"""The single implementation of the project's metrics (assignment, section 5).

Definitions (normalization fixed before the first run, see :mod:`kgt.eval.normalize`):

* A sample is one input text. Its gold answer and its prediction are *sets* of
  normalized triples, so duplicates count once and order is irrelevant.
* A prediction that could not be parsed is ``None``: it contributes no
  predicted triples (hence no false positives), all its gold triples become
  false negatives, and it is counted in ``unparse_rate``.
* **Micro** P/R/F1 pool TP/FP/FN over all samples (the headline metric).
* **Macro-F1 per text** is the mean of the per-sample F1.
* **Exact-set accuracy** is the share of samples whose predicted set equals the
  gold set.

Conventions for degenerate cases: precision is 0 when nothing is predicted
(the Text2KGBench convention for empty output); a sample with empty gold and
empty prediction has F1 = 1 (never happens in WebNLG).
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Hashable, Iterable, Mapping, Sequence

from .normalize import Triple, normalize_set

Counts = tuple[int, int, int]  # (tp, fp, fn)


def _prepare(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]] | None],
    quotes: str,
) -> tuple[list[frozenset[Triple]], list[frozenset[Triple]], list[bool]]:
    if len(golds) != len(preds):
        raise ValueError(f"golds ({len(golds)}) and preds ({len(preds)}) differ in length")
    gold_sets = [normalize_set(g, quotes) for g in golds]
    pred_sets, parsed = [], []
    for p in preds:
        if p is None:
            pred_sets.append(frozenset())
            parsed.append(False)
        else:
            pred_sets.append(normalize_set(p, quotes))
            parsed.append(True)
    return gold_sets, pred_sets, parsed


def _counts(gold: frozenset[Triple], pred: frozenset[Triple]) -> Counts:
    tp = len(gold & pred)
    return tp, len(pred) - tp, len(gold) - tp


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else 1.0       # denom == 0 only when tp = fp = fn = 0
    return precision, recall, f1


def sample_f1(gold: frozenset[Triple], pred: frozenset[Triple]) -> float:
    return _prf(*_counts(gold, pred))[2]


def score(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]] | None],
    quotes: str = "strip",
) -> dict[str, float]:
    """Corpus-level metrics. ``preds[i] is None`` marks an unparsable output."""
    gold_sets, pred_sets, parsed = _prepare(golds, preds, quotes)
    n = len(gold_sets)
    tp = fp = fn = 0
    f1_sum = 0.0
    exact = 0
    for g, p in zip(gold_sets, pred_sets):
        a, b, c = _counts(g, p)
        tp, fp, fn = tp + a, fp + b, fn + c
        f1_sum += sample_f1(g, p)
        exact += g == p
    micro_p, micro_r, micro_f1 = _prf(tp, fp, fn)
    return {
        "n": n,
        "micro_p": micro_p,
        "micro_r": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": f1_sum / n if n else 0.0,
        "exact_set_acc": exact / n if n else 0.0,
        "unparse_rate": (n - sum(parsed)) / n if n else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def size_bucket(n_triples: int) -> str:
    """The assignment's breakdown buckets: ``1``, ``2`` and ``>=3`` triples."""
    return "1" if n_triples == 1 else "2" if n_triples == 2 else ">=3"


def breakdown(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]] | None],
    groups: Sequence[Hashable],
    quotes: str = "strip",
) -> dict[Hashable, dict[str, float]]:
    """``score`` computed separately for every distinct value in ``groups``.

    ``groups[i]`` is the group key of sample ``i`` (e.g. ``size_bucket(len(gold))``,
    the DBpedia category, or ``"seen"``/``"unseen"``).
    """
    if len(groups) != len(golds):
        raise ValueError("groups must have one entry per sample")
    index: dict[Hashable, list[int]] = defaultdict(list)
    for i, key in enumerate(groups):
        index[key].append(i)
    return {
        key: score([golds[i] for i in idx], [preds[i] for i in idx], quotes)
        for key, idx in index.items()
    }


def _per_sample_counts(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]] | None],
    quotes: str,
) -> list[Counts]:
    gold_sets, pred_sets, _ = _prepare(golds, preds, quotes)
    return [_counts(g, p) for g, p in zip(gold_sets, pred_sets)]


def paired_bootstrap(
    golds: Sequence[Iterable[Sequence[str]]],
    preds_a: Sequence[Iterable[Sequence[str]] | None],
    preds_b: Sequence[Iterable[Sequence[str]] | None],
    n_boot: int = 1000,
    seed: int = 0,
    quotes: str = "strip",
) -> Mapping[str, float]:
    """Paired bootstrap resampling (Koehn, 2004) on micro-F1.

    Resamples the *samples* with replacement, recomputes micro-F1 of both
    systems on the same resample, and reports the observed difference
    ``f1_a - f1_b``, its 95% percentile interval and the share of resamples in
    which system A is strictly better (``win_rate_a``) / equal (``tie_rate``).
    """
    ca = _per_sample_counts(golds, preds_a, quotes)
    cb = _per_sample_counts(golds, preds_b, quotes)
    n = len(ca)
    if n == 0:
        raise ValueError("no samples")

    def micro(cs: Sequence[Counts], idx: Sequence[int]) -> float:
        tp = sum(cs[i][0] for i in idx)
        fp = sum(cs[i][1] for i in idx)
        fn = sum(cs[i][2] for i in idx)
        return _prf(tp, fp, fn)[2]

    everything = range(n)
    observed = micro(ca, everything) - micro(cb, everything)
    rng = random.Random(seed)
    deltas, wins, ties = [], 0, 0
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = micro(ca, idx) - micro(cb, idx)
        deltas.append(d)
        wins += d > 0
        ties += d == 0
    deltas.sort()
    lo = deltas[int(0.025 * (n_boot - 1))]
    hi = deltas[int(0.975 * (n_boot - 1))]
    return {
        "delta_micro_f1": observed,
        "ci95_low": lo,
        "ci95_high": hi,
        "win_rate_a": wins / n_boot,
        "tie_rate": ties / n_boot,
        "n": n,
        "n_boot": n_boot,
    }
