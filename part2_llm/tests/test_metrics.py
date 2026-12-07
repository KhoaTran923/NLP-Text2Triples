import pytest

from kgt.eval import breakdown, paired_bootstrap, score, size_bucket
from kgt.eval.crosscheck import official_fulltriple_macro

A = ("a", "p", "x")
B = ("b", "p", "y")
C = ("c", "q", "z")
D = ("d", "q", "w")


def test_perfect_prediction():
    r = score([[A, B], [C]], [[A, B], [C]])
    assert r["micro_p"] == r["micro_r"] == r["micro_f1"] == r["macro_f1"] == r["exact_set_acc"] == 1.0
    assert r["unparse_rate"] == 0.0


def test_hand_computed_example_with_a_parse_failure():
    # sample 1: gold {A,B}, pred {A,C} -> tp1 fp1 fn1 ; sample 2: gold {D}, unparsable -> fn1
    r = score([[A, B], [D]], [[A, C], None])
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 2)
    assert r["micro_p"] == pytest.approx(1 / 2)
    assert r["micro_r"] == pytest.approx(1 / 3)
    assert r["micro_f1"] == pytest.approx(2 / 5)           # 2*1 / (2*1 + 1 + 2)
    assert r["macro_f1"] == pytest.approx((0.5 + 0.0) / 2)  # sample F1s: 2/(2+1+1)=0.5 and 0
    assert r["exact_set_acc"] == 0.0
    assert r["unparse_rate"] == 0.5


def test_duplicates_count_once_and_order_is_irrelevant():
    once = score([[A, B]], [[A, B]])
    dup = score([[A, B]], [[B, A, A, B, A]])
    assert dup == once


def test_parse_failure_adds_false_negatives_not_false_positives():
    r = score([[A, B]], [None])
    assert (r["tp"], r["fp"], r["fn"]) == (0, 0, 2)
    assert r["micro_p"] == 0.0 and r["micro_r"] == 0.0 and r["micro_f1"] == 0.0
    assert r["unparse_rate"] == 1.0


def test_empty_but_parsed_prediction_is_not_an_unparse():
    r = score([[A]], [[]])
    assert r["unparse_rate"] == 0.0 and r["micro_f1"] == 0.0 and r["fn"] == 1


def test_micro_differs_from_macro_when_samples_have_different_sizes():
    big_gold = [("g%d" % i, "p", "o") for i in range(10)]
    r = score([big_gold, [A]], [big_gold, [B]])       # big sample perfect, small sample wrong
    assert r["micro_f1"] == pytest.approx(2 * 10 / (2 * 10 + 1 + 1))
    assert r["macro_f1"] == pytest.approx(0.5)


def test_normalization_is_applied_before_comparison():
    gold = [[("Alan_Bean", "birthPlace", "Wheeler,_Texas")]]
    pred = [[("alan bean", "birth place", "wheeler, texas")]]
    assert score(gold, pred)["micro_f1"] == 1.0


def test_quote_option_changes_the_score_as_documented():
    gold = [[("A", "p", '"Aarhus, Denmark"')]]
    pred = [[("A", "p", "Aarhus, Denmark")]]
    assert score(gold, pred, quotes="strip")["micro_f1"] == 1.0
    assert score(gold, pred, quotes="keep")["micro_f1"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score([[A]], [[A], [B]])


def test_breakdown_partitions_the_samples():
    golds = [[A], [A, B], [A, B, C]]
    preds = [[A], [A], [A, B, C]]
    groups = [size_bucket(len(g)) for g in golds]
    out = breakdown(golds, preds, groups)
    assert set(out) == {"1", "2", ">=3"}
    assert sum(v["n"] for v in out.values()) == 3
    assert out["2"]["micro_r"] == pytest.approx(0.5)
    assert out[">=3"]["micro_f1"] == 1.0


def test_size_bucket():
    assert [size_bucket(n) for n in (1, 2, 3, 7)] == ["1", "2", ">=3", ">=3"]


def test_paired_bootstrap_identical_systems():
    golds = [[A], [B], [C], [D]]
    preds = [[A], [B], [C], None]
    r = paired_bootstrap(golds, preds, preds, n_boot=200, seed=1)
    assert r["delta_micro_f1"] == 0.0 and r["ci95_low"] == 0.0 and r["ci95_high"] == 0.0
    assert r["win_rate_a"] == 0.0 and r["tie_rate"] == 1.0


def test_paired_bootstrap_clear_winner_and_determinism():
    golds = [[("g%d" % i, "p", "o")] for i in range(30)]
    perfect = [list(g) for g in golds]
    empty = [[] for _ in golds]
    r1 = paired_bootstrap(golds, perfect, empty, n_boot=200, seed=3)
    r2 = paired_bootstrap(golds, perfect, empty, n_boot=200, seed=3)
    assert r1 == r2
    assert r1["delta_micro_f1"] == 1.0 and r1["win_rate_a"] == 1.0 and r1["ci95_low"] > 0


def test_official_style_macro_matches_a_hand_computed_value():
    # classes x, y, z. x: P=R=F1=1; y: gold only -> 0; z: predicted only -> 0  => macro 1/3 each
    golds = [[("x", "p", "o"), ("y", "p", "o")], [("x", "p", "o")]]
    preds = [[("x", "p", "o")], [("x", "p", "o"), ("z", "p", "o")]]
    r = official_fulltriple_macro(golds, preds)
    assert r["precision"] == pytest.approx(1 / 3)
    assert r["recall"] == pytest.approx(1 / 3)
    assert r["f1"] == pytest.approx(1 / 3)


def test_micro_and_official_style_macro_are_different_quantities():
    golds = [[("x", "p", "o")] * 1 + [("r%d" % i, "p", "o") for i in range(9)], [("y", "p", "o")]]
    preds = [list(golds[0]), [("w", "p", "o")]]
    micro = score(golds, preds)["micro_f1"]
    macro = official_fulltriple_macro(golds, preds)["f1"]
    assert micro > macro   # the single wrong sample weighs much more in the macro-over-classes average
