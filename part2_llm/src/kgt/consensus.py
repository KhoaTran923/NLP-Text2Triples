"""Single-model triple-level self-consistency voting ("Consensus") and Set-MBR decoding.

Applies to ``K`` candidate triple sets produced by **one single checkpoint**
(e.g. ``K`` sampled outputs; never mixed across training seeds, which are
reserved for ``mean +- std``). Every candidate has the same vote ``1/K``.

Two set decoders and one threshold tuner are provided:

* :func:`consensus_vote`: keeps every unique triple whose marginal probability
  ``p(t) = |{k: t in Y_k}| / K`` is at least ``tau``, mapping each canonical
  triple back to its most frequent surface form.
* :func:`mbr_set_f1`: maximizes the expected sample F1 ``(1/K) sum_k F1(Y, Y_k)``;
  it searches prefix sets ordered by ``p(t)`` (approximate), calling ``kgt.eval.sample_f1``.
* :func:`tune_tau_on_val`: sweeps ``tau`` on ``val`` / ``val_hard`` using
  ``kgt.eval.score`` so that ``tau*`` is frozen before any test evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

from kgt.eval import normalize_set, normalize_triple, sample_f1, score
from kgt.eval.normalize import Triple

_EPS = 1e-12

Candidates = Sequence[Iterable[Sequence[str]] | None]


def _tally(
    candidates: Candidates, quotes: str
) -> tuple[list[frozenset[Triple]], dict[Triple, float], dict[Triple, Triple], list[Triple]]:
    """Normalize the ``K`` candidates (``kgt.eval.normalize_set``) and count the votes.

    Returns ``(cand_sets, share, surface, ranked)``: the canonical set of every
    candidate (``None`` -> empty), the vote share ``p(t)`` of every canonical triple,
    its display surface (most frequent raw form, ties -> lexicographically smallest)
    and the canonical triples ranked by ``(-p(t), first candidate containing t, t)``.
    """
    vote = 1.0 / len(candidates)
    cand_sets: list[frozenset[Triple]] = []
    share: dict[Triple, float] = defaultdict(float)
    surfaces: dict[Triple, Counter[Triple]] = defaultdict(Counter)
    first_seen: dict[Triple, int] = {}
    for k, cand in enumerate(candidates):
        if cand is None:
            cand_sets.append(frozenset())
            continue
        raw_list = list(cand)
        cset = normalize_set(raw_list, quotes=quotes)
        cand_sets.append(cset)
        # One surface per canonical triple and candidate: intra-candidate duplicates
        # cannot inflate a surface's count.
        seen: set[Triple] = set()
        for raw in raw_list:
            canon = normalize_triple(raw, quotes=quotes)
            if canon in seen:
                continue
            seen.add(canon)
            surfaces[canon][(str(raw[0]).strip(), str(raw[1]).strip(), str(raw[2]).strip())] += 1
            first_seen.setdefault(canon, k)
        for canon in cset:
            share[canon] += vote
    surface = {canon: min(cnt, key=lambda s: (-cnt[s], s)) for canon, cnt in surfaces.items()}
    ranked = sorted(share, key=lambda t: (-share[t], first_seen[t], t))
    return cand_sets, share, surface, ranked


def consensus_vote(candidates: Candidates, tau: float = 0.5, quotes: str = "strip") -> list[Triple] | None:
    """Keep every unique triple with marginal probability ``p(t) >= tau``.

    ``candidates`` are the ``K`` outputs for one text (each a collection of triples,
    or ``None`` if that candidate failed to parse); ``quotes`` is passed to
    ``kgt.eval.normalize``. When no triple reaches ``tau`` the highest-ranked
    triple is returned; when no candidate has any triple the result is ``None``
    if candidate 0 is ``None`` (unparsed), else ``[]``.
    """
    if not (0.0 <= tau <= 1.0):
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    if not candidates:
        return []
    _, share, surface, ranked = _tally(candidates, quotes)
    if not ranked:
        return None if candidates[0] is None else []
    selected = [surface[t] for t in ranked if share[t] + _EPS >= tau]
    return selected or [surface[ranked[0]]]


def mbr_set_f1(candidates: Candidates, quotes: str = "strip") -> list[Triple] | None:
    """Set-MBR decoder: maximize the expected sample F1 against the ``K`` candidates.

    Evaluates ``(1/K) sum_k sample_f1(Y_k, Y^(m))`` for every prefix ``Y^(m)`` of the
    canonical triples ranked by decreasing ``p(t)`` (including ``m = 0``) and keeps
    the first best one. Only prefix sets are searched, so this is an approximation
    of the full set search. Returns ``None`` if every candidate is ``None``.
    """
    if not candidates:
        return []
    if all(c is None for c in candidates):
        return None
    cand_sets, _, surface, ranked = _tally(candidates, quotes)
    vote = 1.0 / len(candidates)
    best_m, best_utility = 0, -1.0
    for m in range(len(ranked) + 1):
        pred_set = frozenset(ranked[:m])
        utility = sum(vote * sample_f1(y_k, pred_set) for y_k in cand_sets)
        if utility > best_utility + _EPS:
            best_m, best_utility = m, utility
    return [surface[t] for t in ranked[:best_m]]


def tune_tau_on_val(
    all_candidates: Sequence[Candidates],
    golds: Sequence[Iterable[Sequence[str]]],
    taus: Sequence[float],
    quotes: str = "strip",
) -> dict[str, Any]:
    """Sweep ``tau`` on a validation set using ``kgt.eval.score`` and return ``tau*``.

    ``tau*`` maximizes micro-F1; ties go to the higher exact-set accuracy, then to
    the ``tau`` closest to 0.5, then to the smaller ``tau``, then to the earlier
    entry of ``taus``. Raises ``ValueError`` if ``all_candidates`` and ``golds``
    differ in length or if ``taus`` is empty.
    """
    if len(all_candidates) != len(golds):
        raise ValueError(
            f"all_candidates ({len(all_candidates)}) and golds ({len(golds)}) differ in length"
        )
    if not taus:
        raise ValueError("taus must be non-empty")

    table: list[dict[str, Any]] = []
    for tau in taus:
        preds = [consensus_vote(cands, tau=tau, quotes=quotes) for cands in all_candidates]
        table.append({"tau": float(tau), **score(golds, preds, quotes=quotes)})

    best = max(
        table, key=lambda r: (r["micro_f1"], r["exact_set_acc"], -abs(r["tau"] - 0.5), -r["tau"])
    )
    return {
        "best_tau": best["tau"],
        "best_score": best["micro_f1"],
        "best_metrics": {k: v for k, v in best.items() if k != "tau"},
        "table": table,
    }
