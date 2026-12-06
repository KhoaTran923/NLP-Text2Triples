"""Integrity checks on data/processed/ (skipped until build_pairs has been run)."""

import json
import unittest
from pathlib import Path

from src.data.canon import canon_triple
from src.data.download import sha256_of
from src.data.jsonl import read_jsonl
from src.data.linearize import linearize
from src.eval.parse import parse

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EXPECTED_TEXTS = {"train": 35426, "val": 4464, "test": 5150}
CONTRACT = {"id", "text", "triples", "target", "category", "n_triples", "seen_category"}


@unittest.skipUnless((PROCESSED / "test.jsonl").exists(), "run: python -m src.data.build_pairs")
class TestProcessedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {s: read_jsonl(PROCESSED / f"{s}.jsonl") for s in EXPECTED_TEXTS}
        cls.val_1k = read_jsonl(PROCESSED / "val_1k.jsonl")

    def test_counts(self):
        for split, n in EXPECTED_TEXTS.items():
            self.assertEqual(len(self.data[split]), n, split)

    def test_contract_fields(self):
        for split, rows in self.data.items():
            for r in rows:
                self.assertLessEqual(CONTRACT, r.keys(), (split, r["id"]))

    def test_ids_unique(self):
        ids = [r["id"] for rows in self.data.values() for r in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_targets_parse_back_to_their_triples(self):
        for rows in self.data.values():
            for r in rows:
                triples = [tuple(t) for t in r["triples"]]
                self.assertEqual(r["target"], linearize(triples), r["id"])
                self.assertEqual(parse(r["target"]), (triples, True), r["id"])
                self.assertEqual(r["n_triples"], len(triples), r["id"])
                self.assertEqual(len(set(triples)), len(triples), r["id"])
                self.assertTrue(1 <= len(triples) <= 7, r["id"])
                for t in triples:
                    self.assertEqual(canon_triple(t), t, r["id"])

    def test_texts_are_clean(self):
        for rows in self.data.values():
            for r in rows:
                self.assertTrue(r["text"], r["id"])
                self.assertEqual(r["text"], " ".join(r["text"].split()), r["id"])

    def test_seen_categories(self):
        self.assertTrue(all(r["seen_category"] for r in self.data["train"]))
        self.assertTrue(all(r["seen_category"] for r in self.data["val"]))
        unseen = {r["category"] for r in self.data["test"] if not r["seen_category"]}
        self.assertEqual(unseen, {"Film", "Scientist", "MusicalWork"})

    def test_val_1k(self):
        self.assertEqual(len(self.val_1k), 1000)
        self.assertLessEqual({r["id"] for r in self.val_1k}, {r["id"] for r in self.data["val"]})
        self.assertEqual(len({r["set_id"] for r in self.val_1k}), 1000)

    def test_val_1k_prefix_is_spread_out(self):
        # val.jsonl is grouped by category; a shuffled prefix must still cover them all
        self.assertEqual({r["category"] for r in self.val_1k[:500]},
                         {r["category"] for r in self.data["val"]})

    def test_files_match_recorded_checksums(self):
        stats = json.loads((ROOT / "data" / "stats.json").read_text(encoding="utf-8"))
        for name, info in stats["processed_files"].items():
            self.assertEqual(sha256_of(PROCESSED / name), info["sha256"], name)


if __name__ == "__main__":
    unittest.main()
