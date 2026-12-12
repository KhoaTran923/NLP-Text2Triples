"""Tests of src/eval/ablation.py: p-values of the paired t-test, and tables built from metrics files."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.eval import ablation


def metrics(f1: float, unseen_recall: float = 0.0, test: bool = False) -> dict:
    strict = {"micro_precision": f1 + 0.01, "micro_recall": f1 - 0.01, "micro_f1": f1, "macro_f1": f1 - 0.02,
              "exact_set_accuracy": 0.4, "unparseable_rate": 0.0}
    by_cat = {"seen": {"micro_f1": f1 + 0.1}}
    if test:
        by_cat["unseen"] = {"micro_f1": f1 - 0.3}
    return {"strict": strict, "by_seen_category": by_cat, "by_triple_in_train": {"unseen": {"recall": unseen_recall}}}


class TestPairedT(unittest.TestCase):
    def test_closed_forms(self):
        for t in (0.2, 1.0, 3.1, 12.0):  # df 1: 1 - 2 atan(|t|) / pi; df 2: 1 - |t| / sqrt(2 + t^2)
            self.assertAlmostEqual(ablation.betainc(0.5, 0.5, 1 / (1 + t * t)), 1 - 2 / math.pi * math.atan(t), 12)
            self.assertAlmostEqual(ablation.betainc(1.0, 0.5, 2 / (2 + t * t)), 1 - t / math.sqrt(2 + t * t), 12)
        self.assertAlmostEqual(ablation.betainc(5.0, 0.5, 10 / (10 + 2.228 ** 2)), 0.05, 4)  # t table, df 10

    def test_paired_t(self):
        t, p = ablation.paired_t([0.0397, 0.0392, 0.0219])
        self.assertAlmostEqual(t, 5.7418, 4)
        self.assertAlmostEqual(p, 0.0290, 4)
        self.assertTrue(math.isnan(ablation.paired_t([0.01])[1]))
        self.assertEqual(ablation.paired_t([0.01, 0.01, 0.01])[1], 0.0)


class TestTables(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results" / "metrics").mkdir(parents=True)
            f1s = {"base": [0.80, 0.81, 0.79], "new": [0.82, 0.84, 0.80], "half": [0.9, None, None]}
            for variant, values in f1s.items():
                for seed, f1 in zip(("s1", "s2", "s3"), values):
                    if f1 is not None:
                        path = root / "results" / "metrics" / f"{variant}-{seed}.greedy.test.json"
                        path.write_text(json.dumps(metrics(f1, 0.5, test=True)), encoding="utf-8")
            argv = ["--split", "test", "--method", "greedy", "--out", "table.md"]
            for variant in f1s:
                argv += ["--variant", variant.upper()] + [f"{variant}-{s}" for s in ("s1", "s2", "s3")]
            with mock.patch.object(ablation, "ROOT", root), mock.patch("sys.stdout"):
                self.assertEqual(ablation.main(argv), 0)
            lines = (root / "table.md").read_text(encoding="utf-8").splitlines()
        header = next(line for line in lines if line.startswith("| Variant"))
        self.assertIn("F1 unseen cat.", header)
        self.assertIn("R triples not in train", header)
        base = next(line for line in lines if line.startswith("| BASE"))
        self.assertIn("| 0.8000 ± 0.0100 |", base)  # F1: mean and sample std
        new = next(line for line in lines if line.startswith("| NEW"))
        self.assertIn("| +0.0200 / +0.0300 / +0.0100 | +0.0200 | 0.074 |", new)  # t = 3.46, df 2
        half = next(line for line in lines if line.startswith("| HALF"))
        self.assertIn("| 1 | ", half)
        self.assertIn("(missing: half-s2, half-s3)", half)
        self.assertTrue(half.split("(missing")[0].rstrip().endswith("| - | - | - |"))  # no pairs to compare

    def test_run_at_method(self):
        """RUN@METHOD compares another decoding of the same runs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results" / "metrics").mkdir(parents=True)
            for seed, (f1, f1_ent) in zip(("s1", "s2", "s3"), [(0.80, 0.82), (0.81, 0.84), (0.79, 0.80)]):
                for method, value in (("greedy", f1), ("greedy-ent", f1_ent)):
                    path = root / "results" / "metrics" / f"run-{seed}.{method}.val.json"
                    path.write_text(json.dumps(metrics(value)), encoding="utf-8")
            argv = ["--split", "val", "--method", "greedy",
                    "--variant", "free", "run-s1", "run-s2", "run-s3",
                    "--variant", "constrained", "run-s1@greedy-ent", "run-s2@greedy-ent", "run-s3@greedy-ent"]
            with mock.patch.object(ablation, "ROOT", root), mock.patch("sys.stdout") as out:
                self.assertEqual(ablation.main(argv), 0)
            text = "".join(call.args[0] for call in out.write.call_args_list)
        row = next(line for line in text.splitlines() if line.startswith("| constrained"))
        self.assertIn("| +0.0200 / +0.0300 / +0.0100 | +0.0200 | 0.074 |", row)


if __name__ == "__main__":
    unittest.main()
