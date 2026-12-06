"""Tests of the BPE tokenizer wrapper (skipped until data/tokenizer/bpe_8000.json exists)."""

import importlib.util
import unittest
from pathlib import Path

from src.data.jsonl import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data" / "tokenizer" / "bpe_8000.json"
TRAIN = ROOT / "data" / "processed" / "train.jsonl"
READY = importlib.util.find_spec("tokenizers") is not None and TOKENIZER.exists()

if READY:
    from src.tokenizer.bpe import TripleTokenizer

TARGETS = [  # canonical form, as in data/processed (see src/data/canon.py)
    "<S> Aarhus Airport <P> cityServed <O> Aarhus, Denmark",
    "<S> Ajoblanco <P> country <O> Spain <S> Ajoblanco <P> editor <O> Lucía Moreno",
    "<S> Alan Bean <P> birthDate <O> 1932-03-15",
    "<S> Łódź <P> leaderName <O> Hanna Zdanowska",
]


@unittest.skipUnless(READY, "run: python -m src.tokenizer.train_bpe --vocab-size 8000")
class TestTripleTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = TripleTokenizer.load(TOKENIZER)

    def test_special_token_ids(self):
        tk = self.tk
        self.assertEqual((tk.pad_id, tk.bos_id, tk.eos_id, tk.unk_id), (0, 1, 2, 3))
        self.assertEqual(tk.marker_to_id, {"<S>": 4, "<P>": 5, "<O>": 6})
        self.assertEqual(tk.vocab_size, 8000)

    def test_markers_are_single_ids(self):
        ids = self.tk.encode_target("<S> Spain <P> capital <O> Madrid")
        markers = [i for i in ids if i in self.tk.id_to_marker]
        self.assertEqual(markers, [4, 5, 6])
        self.assertEqual(ids[0], 4)

    def test_round_trip(self):
        for target in TARGETS:
            self.assertEqual(self.tk.decode_target(self.tk.encode_target(target)), target)

    @unittest.skipUnless(TRAIN.exists(), "run: python -m src.data.build_pairs")
    def test_round_trip_on_train_targets(self):
        for row in read_jsonl(TRAIN)[:2000]:
            self.assertEqual(self.tk.decode_target(self.tk.encode_target(row["target"])), row["target"], row["id"])

    def test_field_ids_match_the_source_text(self):
        ireland = self.tk._encode_field("Ireland")
        self.assertEqual(self.tk.encode_target("<O> Ireland"), [6] + ireland)
        source = self.tk.encode_source("The company is based in Ireland.")
        self.assertIn(ireland, [source[i:i + len(ireland)] for i in range(len(source))])

    def test_decode_stops_at_eos_and_skips_padding(self):
        tk = self.tk
        ids = tk.encode_target(TARGETS[0])
        self.assertEqual(tk.decode_target([tk.bos_id] + ids + [tk.eos_id] + ids + [tk.pad_id]), TARGETS[0])
        self.assertEqual(tk.decode_target(ids + [tk.pad_id] * 3), TARGETS[0])

    def test_malformed_sequences_stay_malformed(self):
        self.assertEqual(self.tk.decode_target([4, 4, 5]), "<S> <S> <P>")
        self.assertEqual(self.tk.decode_target([]), "")

    def test_no_unknown_tokens_for_rare_characters(self):
        ids = self.tk.encode_source("Zürich, Đà Nẵng, 東京 and ½ ✓")
        self.assertNotIn(self.tk.unk_id, ids)
        self.assertEqual(self.tk.tok.decode(ids).strip(), "Zürich, Đà Nẵng, 東京 and ½ ✓")


if __name__ == "__main__":
    unittest.main()
