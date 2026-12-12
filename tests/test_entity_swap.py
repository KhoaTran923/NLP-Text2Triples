"""EntitySwap augmentation (src/data/entity_swap.py) and the fit / val_hard split (src/data/val_hard.py)."""

import random
import unittest

from src.data.canon import canon_triple
from src.data.entity_swap import EntitySwapper, is_verbatim
from src.data.linearize import linearize
from src.data.val_hard import split


def row(text, triples, category="Astronaut", set_id="train-00000", idx=0):
    triples = [list(t) for t in triples]
    return {"id": f"{set_id}-{idx}", "text": text, "triples": triples, "target": linearize(triples),
            "category": category, "seen_category": True, "set_id": set_id}


ALAN = row("Alan Bean was born in Wheeler, Texas in 1932. He is from the United States.",
           [("Alan Bean", "birthPlace", "Wheeler, Texas"), ("Alan Bean", "birthYear", "1932"),
            ("Alan Bean", "nationality", "United States"), ("Wheeler, Texas", "country", "USA")])
POOL = [row("x", [("Neil Armstrong", "p", "Buzz Aldrin"), ("Apollo Program", "p", "Kennedy Space Center")])]


class TestEntitySwap(unittest.TestCase):
    def setUp(self):
        self.swapper = EntitySwapper(POOL + [ALAN])

    def test_verbatim(self):
        self.assertTrue(is_verbatim("Wheeler, Texas", ALAN["text"]))
        self.assertFalse(is_verbatim("USA", ALAN["text"]))
        self.assertFalse(is_verbatim("Bea", ALAN["text"]))  # inside a longer word
        self.assertFalse(is_verbatim("alan bean", ALAN["text"]))  # case matters

    def test_rate_zero_returns_the_row(self):
        out, n = self.swapper.swap(ALAN, 0.0, random.Random(0))
        self.assertIs(out, ALAN)
        self.assertEqual(n, 0)

    def test_rate_one_renames_every_verbatim_entity_consistently(self):
        for seed in range(30):
            out, n = self.swapper.swap(ALAN, 1.0, random.Random(seed))
            self.assertEqual(n, 4)  # Alan Bean, Wheeler Texas, 1932, United States; USA is not verbatim
            self.assertEqual([t[1] for t in out["triples"]], [t[1] for t in ALAN["triples"]])  # predicates stay
            self.assertEqual(out["target"], linearize(out["triples"]))
            for before, after in zip(ALAN["triples"], out["triples"]):
                for b, a in ((before[0], after[0]), (before[2], after[2])):
                    self.assertEqual(is_verbatim(b, ALAN["text"]), is_verbatim(a, out["text"]))
                    self.assertEqual(canon_triple([a, "p", a])[0], a)  # still canonical
                    if is_verbatim(b, ALAN["text"]):
                        self.assertNotEqual(a, b)
            self.assertEqual(out["triples"][3][2], "USA")
            self.assertEqual(len(out["triples"][1][2]), 4)  # a number keeps its length
            self.assertTrue(out["triples"][1][2].isdigit())
            # one mapping: the subject is renamed the same way in every triple
            self.assertEqual(len({t[0] for t in out["triples"][:3]}), 1)
            self.assertEqual(out["triples"][0][2], out["triples"][3][0])
            self.assertIn(" the ", out["text"])  # lower-case words stay

    def test_partial_rate_and_reproducibility(self):
        a = [self.swapper.swap(ALAN, 0.5, random.Random(s)) for s in range(200)]
        b = [self.swapper.swap(ALAN, 0.5, random.Random(s)) for s in range(200)]
        self.assertEqual(a, b)
        counts = [n for _, n in a]
        self.assertTrue(0 < sum(counts) / len(counts) < 4)
        self.assertIn(0, counts)

    def test_capitalised_function_words_stay(self):
        r = row("The Wildweeds play country music.", [("The Wildweeds", "genre", "Country music")])
        out, _ = self.swapper.swap(r, 1.0, random.Random(0))
        self.assertTrue(out["text"].startswith("The "))
        self.assertTrue(out["triples"][0][0].startswith("The "))
        self.assertNotIn("Wildweeds", out["text"])

    def test_two_words_never_merge(self):
        r = row("AB and CD met EF and GH.", [("AB", "p", "CD"), ("EF", "p", "GH")])  # capitals keep length 2
        for seed in range(50):
            out, _ = self.swapper.swap(r, 1.0, random.Random(seed))
            names = [t[0] for t in out["triples"]] + [t[2] for t in out["triples"]]
            self.assertEqual(len(set(names)), 4)
            self.assertFalse({"AB", "CD", "EF", "GH"} & set(names))


class TestValHard(unittest.TestCase):
    def test_split(self):
        rows = []
        for k in range(30):
            rows.append(row(f"t{k}", [(f"S{k}", "p", f"O{k}")], "Astronaut", f"train-{k:05d}"))
            for i in range(3):
                rows.append(row(f"w{k} {i}", [(f"W{k}", "p", "x")], "WrittenWork", f"train-{100 + k:05d}", i))
        rows.append(row("shared", [("S0", "p", "O0")], "Politician", "train-00999"))  # same set as in fit
        parts = split(rows, dev_size=10)
        self.assertEqual({r["category"] for r in parts["fit"]}, {"Astronaut"})
        dev, ev = parts["val_hard_dev"], parts["val_hard_eval"]
        self.assertEqual(len(dev), 10)
        self.assertEqual(len({r["set_id"] for r in dev}), 10)  # one text per triple set
        self.assertFalse({r["set_id"] for r in dev} & {r["set_id"] for r in ev})
        self.assertEqual(len(ev), 20 * 3)
        self.assertNotIn("train-00999", {r["set_id"] for r in dev + ev})
        self.assertTrue(all(r["seen_category"] is False for r in dev + ev))


if __name__ == "__main__":
    unittest.main()
