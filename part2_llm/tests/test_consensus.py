"""Unit tests for single-model triple-level self-consistency voting (Consensus) and Set-MBR."""
from __future__ import annotations

import itertools
import math

import pytest

from kgt.consensus import _tally, consensus_vote, mbr_set_f1, tune_tau_on_val
from kgt.eval import normalize_set, sample_f1

T1 = ("Alan_Bean", "birthPlace", "Wheeler,_Texas")
T1_ALT = ("Alan Bean", "birth place", "Wheeler, Texas")
T2 = ("Alan_Bean", "occupation", "Test_pilot")
T3 = ("Alan_Bean", "almaMater", "UT_Austin")
T4 = ("Alan_Bean", "nationality", "United_States")


def test_marginals_dedup_within_candidate_and_handle_none():
    # Candidate 0 repeats T1 in two surface spellings; it must only count once (weight 1/4).
    cands = [
        [T1, T1_ALT, T2],
        [T1_ALT],
        None,
        [T1_ALT, T3],
    ]
    _, m, _, _ = _tally(cands, "strip")
    k1 = next(iter(normalize_set([T1])))
    k2 = next(iter(normalize_set([T2])))
    k3 = next(iter(normalize_set([T3])))

    assert math.isclose(m[k1], 3 / 4)
    assert math.isclose(m[k2], 1 / 4)
    assert math.isclose(m[k3], 1 / 4)


def test_consensus_vote_threshold_and_surface():
    # T1 appears in 3/4 candidates (surface T1_ALT twice, T1 once -> T1_ALT wins).
    cands = [
        [T1, T2],
        [T1_ALT, T2],
        [T1_ALT, T3],
        [T3],
    ]
    out_half = consensus_vote(cands, tau=0.5)
    assert out_half == [T1_ALT, T2, T3]

    out_strict = consensus_vote(cands, tau=0.75)
    assert out_strict == [T1_ALT]


def test_consensus_vote_fallbacks_and_validation():
    # No triple reaches tau=0.9 -> the highest-marginal triple is returned.
    cands = [[T1, T2], [T1, T3], [T4]]
    assert consensus_vote(cands, tau=0.9) == [T1]

    # All candidates empty or None: None only if candidate 0 is unparsed.
    assert consensus_vote([None, None], tau=0.5) is None
    assert consensus_vote([[], None], tau=0.5) == []
    assert consensus_vote([None, []], tau=0.5) is None
    assert consensus_vote([], tau=0.5) == []

    # Validation errors.
    with pytest.raises(ValueError):
        consensus_vote(cands, tau=-0.1)
    with pytest.raises(ValueError):
        consensus_vote(cands, tau=1.1)


def test_mbr_set_f1_matches_exact_expected_f1_and_handles_edge_cases():
    # 5 candidates with clear consensus on {T1, T2} and noisy extras T3, T4.
    cands = [
        [T1, T2, T3],
        [T1_ALT, T2],
        [T1_ALT, T2, T4],
        [T1_ALT, T2],
        [T1_ALT, T3],
    ]
    weights = [1 / len(cands)] * len(cands)
    chosen = mbr_set_f1(cands)
    chosen_set = normalize_set(chosen)

    # Brute-force verify over all 2^4 subsets of the 4 unique triples.
    cand_sets = [normalize_set(c) for c in cands]
    all_triples = sorted(set().union(*cand_sets))
    best_bruteforce_u = -1.0
    for r in range(len(all_triples) + 1):
        for subset in itertools.combinations(all_triples, r):
            s = frozenset(subset)
            u = sum(w * sample_f1(y_k, s) for w, y_k in zip(weights, cand_sets))
            best_bruteforce_u = max(best_bruteforce_u, u)

    chosen_u = sum(w * sample_f1(y_k, chosen_set) for w, y_k in zip(weights, cand_sets))
    assert math.isclose(chosen_u, best_bruteforce_u, rel_tol=1e-9, abs_tol=1e-9)
    assert chosen == [T1_ALT, T2]

    # When empty candidates dominate (2/3 empty, 1/3 has T1), empty set maximizes expected F1 (2/3 vs 1/3).
    assert mbr_set_f1([[], [], [T1]]) == []
    assert mbr_set_f1([None, None]) is None
    assert mbr_set_f1([]) == []


def test_tune_tau_on_val_selects_optimal_threshold():
    # Two validation samples:
    # - Sample 0: gold={T1, T2}; 4 beams agree on T1 (1.0), T2 (0.75), spurious T3 (0.25)
    # - Sample 1: gold={T3}; 4 beams agree on T3 (0.75), spurious T4 (0.25)
    all_cands = [
        [[T1, T2, T3], [T1, T2], [T1, T2], [T1]],
        [[T3, T4], [T3], [T3], []],
    ]
    golds = [
        [T1, T2],
        [T3],
    ]

    result = tune_tau_on_val(all_cands, golds, taus=[0.2, 0.5, 0.75, 0.9])
    assert result["best_score"] == 1.0
    assert result["best_tau"] == 0.5  # both 0.5 and 0.75 get F1=1.0; tie-breaker picks closest to 0.5
    assert result["best_metrics"]["micro_f1"] == 1.0
    assert result["best_metrics"]["exact_set_acc"] == 1.0
    assert len(result["table"]) == 4

    # tau=0.2 keeps spurious T3/T4 (lower precision); tau=0.9 drops T2/T3 (lower recall).
    by_tau = {row["tau"]: row for row in result["table"]}
    assert by_tau[0.2]["micro_p"] < 1.0
    assert by_tau[0.9]["micro_r"] < 1.0

    with pytest.raises(ValueError):
        tune_tau_on_val(all_cands, golds[:1], taus=[0.5])
    with pytest.raises(ValueError):
        tune_tau_on_val(all_cands, golds, taus=[])
