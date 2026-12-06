"""Evaluator tests. The numbers of the toy corpus are worked out by hand below."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.data.jsonl import read_jsonl, write_jsonl
from src.data.linearize import linearize
from src.eval.metrics import corpus_scores, evaluate, freq_bin, main, score_example

A = ("Trane", "location", "Ireland")
B = ("Trane", "foundingDate", "1913-01-01")
C = ("Trane", "location", "Wisconsin")  # right subject and predicate, wrong object
D = ("Aarhus Airport", "cityServed", "Aarhus, Denmark")
E = ("Alan Bean", "nationality", "United States")
F = ("Alan Bean", "birthPlace", "Wheeler, Texas")
G = ("Alan Bean", "occupation", "Test pilot")
H = ("Aarhus Airport", "runwayLength", "2702.0")  # in no gold set

# x2 and x4 are two reference texts of the same triple set {D}.
GOLD = [
    {"id": "x1", "text": "t1", "triples": [A, B], "category": "Company", "seen_category": True},
    {"id": "x2", "text": "t2", "triples": [D], "category": "Airport", "seen_category": True},
    {"id": "x3", "text": "t3", "triples": [E, F, G], "category": "Astronaut", "seen_category": False},
    {"id": "x4", "text": "t4", "triples": [D], "category": "Airport", "seen_category": True},
]
OUTPUTS = {
    "x1": linearize([A, C]),
    "x2": linearize([D]),
    "x3": "",
    # D in raw WebNLG spelling, then D again (a duplicate), then H
    "x4": '<S> Aarhus_Airport <P> cityServed <O> "Aarhus, Denmark" ' + linearize([D, H]),
}
# Worked by hand. (|P|, |G|, tp): x1 (2, 2, 1), x2 (1, 1, 1), x3 (0, 3, 0; empty), x4 (2, 1, 1; a duplicate dropped).
# Micro P 3/5, R 3/7, F1 0.5; macro (0.5 + 1 + 0 + 2/3) / 4; 1-triple texts tp 2, |P| 3, |G| 2; seen tp 3, |P| 5, |G| 4.
# KG edges: 2 shared, 4 predicted, 6 gold (D counts once); KG nodes: 4 shared, 6 predicted, 9 gold.

# Toy train split: "location" seen 12 times, "cityServed" once, everything else never.
TRAIN = [{"triples": [A]}] * 12 + [{"triples": [D]}]
# Predicate bins: "0" gold B,E,F,G, predicted H, tp 0; "1-9" gold D,D, predicted D,D, tp 2; "10-99" gold A,
# predicted A,C, tp 1. Triples in train: gold A,D,D / predicted A,D,D (F1 1); unseen: gold 4, predicted C,H, tp 0.


class TestScoreExample(unittest.TestCase):
    def test_duplicates_count_once(self):
        s = score_example(linearize([A, A, A]), [A])
        self.assertEqual((s.tp, s.n_pred, s.n_gold, s.duplicates), (1, 1, 1, 2))
        self.assertEqual(s.f1, 1.0)
        self.assertTrue(s.exact)

    def test_order_does_not_matter(self):
        s1 = score_example(linearize([A, B, C]), [B, A])
        s2 = score_example(linearize([C, B, A]), [A, B])
        self.assertEqual((s1.tp, s1.n_pred, s1.n_gold, s1.f1), (s2.tp, s2.n_pred, s2.n_gold, s2.f1))

    def test_empty_output_scores_zero_and_is_flagged(self):
        s = score_example("", [A])
        self.assertEqual((s.tp, s.n_pred, s.f1, s.parse_ok), (0, 0, 0.0, False))

    def test_malformed_output_is_flagged_but_valid_triples_count(self):
        s = score_example("<S> Trane <P> location <O> Ireland <S> Trane <P> foundingDate", [A, B])
        self.assertFalse(s.parse_ok)
        self.assertEqual((s.tp, s.n_pred, s.n_gold), (1, 1, 2))
        self.assertAlmostEqual(s.f1, 2 / 3)

    def test_partial_match_gets_no_credit(self):
        self.assertEqual(score_example(linearize([C]), [A]).tp, 0)

    def test_canonicalisation_on_both_sides(self):
        raw_gold = [("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"')]
        self.assertEqual(score_example("<S> Aarhus Airport <P> cityServed <O> Aarhus,_Denmark", raw_gold).tp, 1)

    def test_strict_is_case_sensitive_lenient_is_not(self):
        out = "<S> trane <P> location <O> ireland (country)"
        self.assertEqual(score_example(out, [A]).tp, 0)
        self.assertEqual(score_example(out, [A], lenient=True).tp, 1)

    def test_both_empty(self):
        s = score_example("", [])
        self.assertEqual(s.f1, 1.0)
        self.assertTrue(s.exact)

    def test_freq_bin(self):
        self.assertEqual([freq_bin(n) for n in (0, 1, 9, 10, 99, 100, 999, 1000, 7747)],
                         ["0", "1-9", "1-9", "10-99", "10-99", "100-999", "100-999", ">=1000", ">=1000"])


class TestHandWorkedCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.rows = evaluate(GOLD, OUTPUTS, TRAIN)

    def test_overall(self):
        s = self.m["strict"]
        self.assertEqual((s["tp"], s["n_pred"], s["n_gold"]), (3, 5, 7))
        self.assertEqual((s["micro_precision"], s["micro_recall"], s["micro_f1"]), (0.6, 0.4286, 0.5))
        self.assertEqual(s["macro_f1"], 0.5417)
        self.assertEqual((s["exact_set_accuracy"], s["unparseable_rate"]), (0.25, 0.25))
        self.assertEqual(s["duplicate_pred_triples"], 1)

    def test_by_n_triples(self):
        b = self.m["by_n_triples"]
        self.assertEqual(list(b), ["1", "2", ">=3"])
        self.assertEqual((b["1"]["micro_precision"], b["1"]["micro_recall"], b["1"]["micro_f1"]), (0.6667, 1.0, 0.8))
        self.assertEqual((b["2"]["micro_f1"], b[">=3"]["micro_f1"]), (0.5, 0.0))
        self.assertEqual(list(self.m["by_n_triples_fine"]), ["1", "2", "3"])

    def test_by_seen_category(self):
        b = self.m["by_seen_category"]
        self.assertEqual((b["seen"]["micro_precision"], b["seen"]["micro_recall"], b["seen"]["micro_f1"]),
                         (0.6, 0.75, 0.6667))
        self.assertEqual(b["unseen"]["micro_f1"], 0.0)

    def test_by_category_largest_first(self):
        self.assertEqual(list(self.m["by_category"]), ["Airport", "Astronaut", "Company"])

    def test_triple_level_groups(self):
        f = self.m["by_predicate_train_freq"]
        self.assertEqual(list(f), ["0", "1-9", "10-99"])
        self.assertEqual((f["0"]["n_gold"], f["0"]["n_pred"], f["0"]["tp"]), (4, 1, 0))
        self.assertEqual(f["1-9"]["f1"], 1.0)
        self.assertEqual((f["10-99"]["precision"], f["10-99"]["recall"], f["10-99"]["f1"]), (0.5, 1.0, 0.6667))
        t = self.m["by_triple_in_train"]
        self.assertEqual(t["seen"]["f1"], 1.0)
        self.assertEqual((t["unseen"]["n_gold"], t["unseen"]["n_pred"], t["unseen"]["tp"]), (4, 2, 0))

    def test_knowledge_graph(self):
        e, n = self.m["kg"]["edges"], self.m["kg"]["nodes"]
        self.assertEqual((e["n_gold"], e["n_pred"], e["tp"]), (6, 4, 2))
        self.assertEqual((e["precision"], e["recall"], e["f1"]), (0.5, 0.3333, 0.4))
        self.assertEqual((n["n_gold"], n["n_pred"], n["tp"], n["f1"]), (9, 6, 4, 0.5333))

    def test_scored_rows(self):
        x3, x4 = self.rows[2], self.rows[3]
        self.assertLessEqual({"id", "text", "gold", "raw_output", "pred", "parse_ok", "category", "n_triples"},
                             x4.keys())
        self.assertEqual(x4["pred"], [list(D), list(H)])
        self.assertEqual((x4["tp"], x4["f1"], x4["exact"], x4["parse_ok"]), (1, 0.6667, False, True))
        self.assertEqual((x3["parse_ok"], x3["f1"]), (False, 0.0))

    def test_corpus_scores_agrees_with_evaluate(self):
        got = corpus_scores([OUTPUTS[r["id"]] for r in GOLD], [r["triples"] for r in GOLD])
        for key, value in got.items():
            self.assertEqual(value, self.m["strict"][key], key)


class TestCommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write_jsonl(self.dir / "toy.jsonl", GOLD)
        write_jsonl(self.dir / "train.jsonl", TRAIN)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, pred_rows, *extra):
        write_jsonl(self.dir / "run1.toy.jsonl", pred_rows)
        argv = ["--pred", str(self.dir / "run1.toy.jsonl"), "--gold", str(self.dir / "toy.jsonl"),
                "--out", str(self.dir / "metrics" / "run1.toy.json"), "--train", str(self.dir / "train.jsonl"),
                *extra]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(argv)
        return json.loads((self.dir / "metrics" / "run1.toy.json").read_text(encoding="utf-8"))

    @staticmethod
    def preds(outputs):
        return [{"id": k, "raw_output": v} for k, v in outputs.items()]

    def test_writes_metrics_and_scored_rows(self):
        report = self.run_main(self.preds(OUTPUTS))
        self.assertEqual((report["run"], report["split"], report["missing_predictions"]), ("run1", "toy", 0))
        self.assertEqual(report["strict"]["micro_f1"], 0.5)
        self.assertEqual(report["by_predicate_train_freq"]["10-99"]["f1"], 0.6667)
        self.assertEqual(len(report["evaluator"]["fingerprint"]), 16)
        rows = read_jsonl(self.dir / "metrics" / "run1.toy.examples.jsonl")
        self.assertEqual([r["id"] for r in rows], ["x1", "x2", "x3", "x4"])

    def test_missing_prediction_fails(self):
        partial = {k: v for k, v in OUTPUTS.items() if k != "x2"}
        with self.assertRaises(SystemExit):
            self.run_main(self.preds(partial))

    def test_missing_prediction_allowed_scores_as_empty(self):
        partial = {k: v for k, v in OUTPUTS.items() if k != "x2"}
        report = self.run_main(self.preds(partial), "--allow-missing")
        self.assertEqual((report["missing_predictions"], report["strict"]["tp"]), (1, 2))
        self.assertEqual(report["strict"]["unparseable_rate"], 0.5)

    def test_unknown_id_fails(self):
        with self.assertRaises(SystemExit):
            self.run_main(self.preds({**OUTPUTS, "y9": ""}))

    def test_duplicate_id_fails(self):
        with self.assertRaises(SystemExit):
            self.run_main(self.preds(OUTPUTS) + [{"id": "x1", "raw_output": ""}])

    def test_missing_raw_output_key_fails(self):
        with self.assertRaises(SystemExit):
            self.run_main([{"id": k} for k in OUTPUTS])


PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


@unittest.skipUnless((PROCESSED / "val.jsonl").exists(), "run: python -m src.data.build_pairs")
class TestOnRealVal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.val = read_jsonl(PROCESSED / "val.jsonl")

    def score(self, make_output, lenient=False):
        return corpus_scores([make_output(r) for r in self.val], [r["triples"] for r in self.val], lenient)

    def test_gold_targets_score_perfectly(self):
        s = self.score(lambda r: r["target"])
        self.assertEqual((s["micro_f1"], s["macro_f1"], s["exact_set_accuracy"], s["unparseable_rate"]),
                         (1.0, 1.0, 1.0, 0.0))

    def test_raw_webnlg_spelling_scores_perfectly(self):
        def raw_style(r):
            return " ".join("<S> {} <P> {} <O> {}".format(*t.split(" | ")) for t in r["raw_triples"])
        self.assertEqual(self.score(raw_style)["micro_f1"], 1.0)

    def test_reversed_and_repeated_triples_score_perfectly(self):
        self.assertEqual(self.score(lambda r: linearize(list(reversed(r["triples"])) * 2))["micro_f1"], 1.0)

    def test_lowercasing_hurts_strict_only(self):
        def lower(r):
            return r["target"].lower().replace("<s>", "<S>").replace("<p>", "<P>").replace("<o>", "<O>")
        self.assertLess(self.score(lower)["micro_f1"], 0.5)
        self.assertEqual(self.score(lower, lenient=True)["micro_f1"], 1.0)

    def test_empty_outputs(self):
        s = self.score(lambda r: "")
        self.assertEqual((s["micro_f1"], s["macro_f1"], s["unparseable_rate"]), (0.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
