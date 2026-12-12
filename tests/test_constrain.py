"""Tests of src/transformer/constrain.py (entities only as text spans or training entities) and of the constraint
hook of greedy decoding and beam search; skipped without PyTorch."""

import importlib.util
import math
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from src.tokenizer.bpe import TripleTokenizer
    from src.transformer.constrain import EntityConstraint, build_index, text_spans
    from src.transformer.decode import beam_hypotheses, beam_search, gnmt_length_penalty, greedy_decode
    from tests.test_transformer import BOS, EOS, PAD, UNK, ScriptedModel, random_ids, tiny_model

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data" / "tokenizer" / "bpe_8000.json"
TEXT = "The album \"The Wildweeds\" (1999) was by Aaron S. Daggett's band, from Abilene, Texas."
skip_no_torch = unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")


class TestTextSpans(unittest.TestCase):
    def test_spans(self):
        spans = text_spans(TEXT)
        for s in ("The Wildweeds", "1999", "Aaron S. Daggett", "Daggett", "Abilene, Texas", "Texas", "The album"):
            self.assertIn(s, spans)
        self.assertIn("Texas.", spans)  # spans are also kept as written
        self.assertNotIn("", spans)
        self.assertNotIn("Daggett's band", {s for s in text_spans(TEXT, max_words=1)})

    def test_max_words(self):
        spans = text_spans("a b c d e", max_words=2)
        self.assertIn("d e", spans)
        self.assertNotIn("c d e", spans)

    def test_build_index(self):
        children, complete = build_index([(1, 2), (1, 3, 4), (5,), ()])
        self.assertEqual(children[()], {1, 5})
        self.assertEqual(children[(1,)], {2, 3})
        self.assertEqual(complete, {(1, 2), (1, 3, 4), (5,)})
        self.assertNotIn((1, 3, 4), children)


@skip_no_torch
@unittest.skipUnless(TOKENIZER.exists(), "data/tokenizer/bpe_8000.json is missing")
class TestEntityConstraint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = TripleTokenizer.load(TOKENIZER)
        cls.c = EntityConstraint(cls.tk, ["United States", " Texas "], [TEXT, "Alan Bean was born in Ohio."])
        cls.index = cls.c.text_indexes([0])[0]
        cls.S, cls.P, cls.O = cls.c.s_id, cls.c.p_id, cls.c.o_id

    def ids(self, field: str) -> list:
        return self.tk._encode_field(field)

    def test_fields_are_encoded_like_targets(self):
        target = self.tk.encode_target("<S> The Wildweeds <P> genre <O> Abilene, Texas")
        self.assertEqual(self.c.encode(["The Wildweeds"])[0], target[1:1 + len(self.ids("The Wildweeds"))])
        self.assertEqual(self.c.encode(["Abilene, Texas"])[0], target[-len(self.ids("Abilene, Texas")):])
        self.assertNotEqual(self.ids("The Wildweeds")[0], self.tk.encode_source(TEXT)[5])  # "The" after a quote

    def test_subject_and_object_fields(self):
        root = self.c.allowed(self.index, [self.S])
        self.assertIn(self.ids("Aaron S. Daggett")[0], root)
        self.assertIn(self.ids("United States")[0], root)  # a training entity, not in the text
        self.assertNotIn(self.ids("Ohio")[0], root)  # a span of another text only
        self.assertNotIn(self.P, root)
        subject = [self.S] + self.ids("Aaron S. Daggett")
        self.assertIn(self.P, self.c.allowed(self.index, subject))
        album = [self.S] + self.ids("The album")  # "album" is several tokens; a part of it is no span
        self.assertGreater(len(album), 3)
        self.assertIn(self.P, self.c.allowed(self.index, album))
        self.assertNotIn(self.P, self.c.allowed(self.index, album[:-1]))
        obj = subject + [self.P] + self.ids("bandMember") + [self.O] + self.ids("Abilene, Texas")
        self.assertTrue({self.S, self.tk.eos_id} <= self.c.allowed(self.index, obj))
        self.assertNotIn(self.P, self.c.allowed(self.index, obj))

    def test_unconstrained_places(self):
        self.assertIsNone(self.c.allowed(self.index, []))
        self.assertIsNone(self.c.allowed(self.index, [self.S] + self.ids("Texas") + [self.P]))
        self.assertIsNone(self.c.allowed(self.index, [self.S] + self.ids("Texas") + [self.P] + self.ids("x")))
        ended = [self.S] + self.ids("Texas") + [self.P] + self.ids("x") + [self.O] + self.ids("Texas")
        self.assertIsNone(self.c.allowed(self.index, ended + [self.tk.eos_id, self.tk.pad_id]))
        self.assertIsNone(self.c.allowed(self.index, [self.S] + self.ids("Zzyzx Qwerty")))  # off the index

    def test_batch_ban(self):
        ban = self.c.batch([1, 0], beam_size=2)
        history = torch.tensor([[self.S], [self.P], [self.S], [self.S]])
        out = ban(history)
        self.assertEqual(tuple(out.shape), (4, self.tk.vocab_size))
        self.assertFalse(out[1].any())  # after <P>: unconstrained
        ohio, aaron = self.ids("Ohio")[0], self.ids("Aaron S. Daggett")[0]
        self.assertFalse(out[0, ohio])  # rows 0-1 decode text 1, rows 2-3 text 0
        self.assertTrue(out[2, ohio])
        self.assertFalse(out[3, aaron])
        self.assertIsNone(ban(torch.empty((4, 0), dtype=torch.long)))

    def test_decoding_only_writes_allowed_entities(self):
        """A random model pushed towards the markers: every complete subject and object it writes is allowed."""
        model = tiny_model(seed=3, vocab_size=self.tk.vocab_size)
        with torch.no_grad():
            model.output_bias[self.O] = 30.0
            model.output_bias[self.S] = 20.0
        src = torch.tensor([self.tk.encode_source(TEXT)])
        children, complete = self.index
        for ids in (greedy_decode(model, src, self.tk.bos_id, self.tk.eos_id, 40, (PAD, BOS, UNK),
                                  self.c.batch([0])),
                    beam_search(model, src, self.tk.bos_id, self.tk.eos_id, 40, 3, 0.6, (PAD, BOS, UNK),
                                constraint=self.c.batch([0], 3))):
            seq, fields, last = ids[0].tolist(), 0, None
            for k, t in enumerate(seq):
                if t in (self.S, self.P, self.O, self.tk.eos_id):
                    start = next((j for j in range(k - 1, -1, -1) if seq[j] in (self.S, self.P, self.O)), None)
                    if start is not None and seq[start] in (self.S, self.O):
                        field = tuple(seq[start + 1:k])
                        self.assertTrue(field in complete or field in self.c.train[1], field)
                        fields += 1
            self.assertGreater(fields, 1)


@skip_no_torch
class TestConstraintHook(unittest.TestCase):
    banned = (PAD, BOS, UNK)

    def test_greedy_follows_the_ban(self):
        model = tiny_model(seed=4)
        forced = [9, 12, 15, EOS]

        def ban(history):
            out = torch.ones(history.size(0), 40, dtype=torch.bool)
            out[:, forced[min(history.size(1), len(forced) - 1)]] = False
            return out

        out = greedy_decode(model, random_ids(2, 5), BOS, EOS, 10, self.banned, ban)
        self.assertEqual(out.tolist(), [forced] * 2)

    def test_no_ban_changes_nothing(self):
        model = tiny_model(seed=5)
        src = random_ids(3, 6)
        self.assertEqual(greedy_decode(model, src, BOS, EOS, 12, self.banned, lambda h: None).tolist(),
                         greedy_decode(model, src, BOS, EOS, 12, self.banned).tolist())
        self.assertEqual(beam_search(model, src, BOS, EOS, 12, 3, 0.6, self.banned, constraint=lambda h: None).tolist(),
                         beam_search(model, src, BOS, EOS, 12, 3, 0.6, self.banned).tolist())

    def test_beam_takes_the_best_allowed_path_with_its_model_score(self):
        script = {(): {10: 0.6, 11: 0.3}, (10,): {EOS: 0.9}, (11,): {EOS: 0.9}}
        src = torch.full((1, 3), 7)
        free = beam_hypotheses(ScriptedModel(script, 16), src, BOS, EOS, 4, 2, 1.0, self.banned)
        self.assertEqual(free[0][0][1], [10, EOS])

        def ban(history):
            out = torch.zeros(history.size(0), 16, dtype=torch.bool)
            if history.size(1) == 0:
                out[:, 10] = True
            return out

        hyps = beam_hypotheses(ScriptedModel(script, 16), src, BOS, EOS, 4, 2, 1.0, self.banned, constraint=ban)[0]
        self.assertEqual(hyps[0][1], [11, EOS])
        self.assertAlmostEqual(hyps[0][0], (math.log(0.3) + math.log(0.9)) / gnmt_length_penalty(2, 1.0), 6)
        self.assertTrue(all(h[1][0] != 10 for h in hyps))


if __name__ == "__main__":
    unittest.main()
