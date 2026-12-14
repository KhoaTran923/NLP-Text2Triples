"""Tests of src/eval/breakdown.py (tables by group) and src/eval/figures.py (figures from training logs)."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.eval import breakdown, figures

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def group(f1: float, n: int) -> dict:
    return {"n_texts": n, "n_gold": n * 2, "micro_f1": f1, "f1": f1}


def metrics(f1: float) -> dict:
    return {"by_n_triples": {"1": group(f1, 10), "2": group(f1 + 0.1, 5), ">=3": group(f1 + 0.2, 4)},
            "by_n_triples_fine": {"1": group(f1, 10), "2": group(f1 + 0.1, 5), "3": group(f1 + 0.2, 4)},
            "by_seen_category": {"seen": group(f1, 12), "unseen": group(f1 / 2, 7)},
            "by_category": {"Airport": group(f1, 12), "Film": group(f1 / 2, 7)},
            "by_predicate_train_freq": {"0": group(0.0, 3), ">=1000": group(f1, 30)},
            "by_triple_in_train": {"seen": group(f1, 20), "unseen": group(0.1, 13)}}


def examples(pred: list) -> list:
    return [{"id": "t0", "category": "Airport", "seen_category": True,
             "gold": [["A", "location", "B"], ["A", "country", "C"]], "pred": pred},
            {"id": "t1", "category": "Film", "seen_category": False,
             "gold": [["F", "director", "D"]], "pred": [["F", "director", "D"]]}]


class TestBreakdown(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "results" / "metrics"
            d.mkdir(parents=True)
            outputs = {"a1.greedy": (0.4, [["A", "location", "B"]]),
                       "a2.greedy": (0.6, [["A", "location", "B"], ["A", "country", "C"]]),
                       "b.greedy": (0.8, [["A", "location", "X"], ["A", "location", "X"]])}
            for stem, (f1, pred) in outputs.items():
                (d / f"{stem}.test.json").write_text(json.dumps(metrics(f1)), encoding="utf-8")
                (d / f"{stem}.test.examples.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in examples(pred)), encoding="utf-8")
            argv = ["--split", "test", "--system", "A", "a1.greedy", "a2.greedy", "--system", "B", "b.greedy",
                    "--out", "t.md"]
            with mock.patch.object(breakdown, "ROOT", root), mock.patch("sys.stdout"):
                self.assertEqual(breakdown.main(argv), 0)
            lines = (root / "t.md").read_text(encoding="utf-8").splitlines()
            with mock.patch.object(breakdown, "ROOT", root), mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    breakdown.main(["--system", "C", "missing.greedy"])
        row = lambda first: next(line for line in lines if line.startswith(f"| {first} |"))
        self.assertEqual(row("≥ 3"), "| ≥ 3 | 4 | 0.700 | 1.000 |")  # A: mean of 0.6 and 0.8
        self.assertEqual(row("unseen"), "| unseen | 7 | 0.250 | 0.400 |")
        self.assertIn("| Film (unseen) | 7 |", "\n".join(lines))
        self.assertLess(lines.index(row("Airport")), lines.index(row("Film (unseen)")))  # seen categories first
        self.assertEqual(row("not in train"), "| not in train | 26 | 0.100 | 0.100 |")
        # per predicate: location F1 is 1.0 (a1) and 1.0 (a2) for A, 0 for B (a duplicate counts once)
        self.assertEqual(row("location"), "| location | 1 | 1.000 | 0.000 |")
        self.assertEqual(row("country"), "| country | 1 | 0.500 | 0.000 |")  # a1 0, a2 1
        self.assertEqual(row("director"), "| director | 1 | 1.000 | 1.000 |")

    def test_f1(self):
        self.assertEqual(breakdown.f1(0, 0, 0), 0.0)
        self.assertAlmostEqual(breakdown.f1(1, 2, 2), 0.5)


@unittest.skipUnless(HAS_MPL, "matplotlib is not installed")
class TestFigures(unittest.TestCase):
    def test_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in ("r1", "r2"):
                d = root / "results" / "runs" / run
                d.mkdir(parents=True)
                with (d / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["epoch", "train_nll", "val_nll", "val1k_micro_f1"])
                    w.writerows([[1, 5.0, 4.0, 0.1], [2, 1.0, 0.9, 0.6], [3, 0.3, 0.4, 0.6]])
                with (d / "steps.csv").open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["step", "nll", "grad_norm_max"])
                    w.writerows([[100, 6.0, 10.0], [200, 3.0, 1000.0], [300, 2.0, ""]])
            argv = ["--curve", "one", "r1", "--curve", "two", "r2", "--warmup", "one", "r1", "--out", str(root / "f")]
            with mock.patch.object(figures, "ROOT", root), mock.patch("sys.stdout"):
                self.assertEqual(figures.main(argv), 0)
            for name in ("loss_curves.pdf", "loss_curves.png", "warmup.pdf", "warmup.png"):
                self.assertGreater((root / "f" / name).stat().st_size, 1000, name)
            log = figures.read_csv(root / "results" / "runs" / "r1" / "steps.csv")
            self.assertEqual(log["step"], [100.0, 200.0, 300.0])
            self.assertNotEqual(log["grad_norm_max"][2], log["grad_norm_max"][2])  # an empty cell is NaN
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                figures.main(["--curve", "a", "r1", "--curve", "b", "r1", "--curve", "c", "r1", "--curve", "d", "r1"])


if __name__ == "__main__":
    unittest.main()
