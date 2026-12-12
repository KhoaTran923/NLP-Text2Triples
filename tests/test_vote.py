"""Tests of src/eval/vote.py: majority vote over the predictions of several runs."""

import json
import tempfile
import unittest
from pathlib import Path

from src.eval import vote
from src.eval.parse import parse


class TestVote(unittest.TestCase):
    a = "<S> Alan <P> birthPlace <O> Ohio"
    b = "<S> Alan <P> employer <O> NASA"
    c = "<S> Alan <P> almaMater <O> MIT"

    def test_majority(self):
        out = vote.vote([f"{self.a} {self.b}", f"{self.a} {self.c}", f"{self.b} {self.a}"], 2)
        self.assertEqual(parse(out)[0], [("Alan", "birthPlace", "Ohio"), ("Alan", "employer", "NASA")])

    def test_union_and_unanimity(self):
        outputs = [f"{self.a} {self.b}", self.a, f"{self.a} {self.c}"]
        self.assertEqual(len(parse(vote.vote(outputs, 1))[0]), 3)
        self.assertEqual(parse(vote.vote(outputs, 3))[0], [("Alan", "birthPlace", "Ohio")])

    def test_a_repeated_triple_counts_once_and_forms_are_canonical(self):
        out = vote.vote([f"{self.b} {self.b}", '<S> Alan <P> employer <O> "NASA"', self.c], 2)
        self.assertEqual(parse(out)[0], [("Alan", "employer", "NASA")])
        self.assertEqual(vote.vote([f"{self.b} {self.b}", self.c, "unparseable"], 2), "")

    def test_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths = []
            for k, outputs in enumerate([(self.a, self.b), (self.a, self.c), (self.c, self.b)]):
                path = tmp / f"run{k}.jsonl"
                path.write_text("".join(json.dumps({"id": f"t{i}", "raw_output": o}) + "\n"
                                        for i, o in enumerate(outputs)), encoding="utf-8")
                paths.append(str(path))
            self.assertEqual(vote.main(["--pred", *paths, "--out", str(tmp / "vote.jsonl")]), 0)
            rows = [json.loads(line) for line in (tmp / "vote.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, [{"id": "t0", "raw_output": vote.vote([self.a, self.a, self.c], 2)},
                                    {"id": "t1", "raw_output": vote.vote([self.b, self.c, self.b], 2)}])
            meta = json.loads((tmp / "vote.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["min_votes"], 2)
            self.assertEqual(len(meta["inputs"]), 3)
            (tmp / "short.jsonl").write_text(json.dumps({"id": "t0", "raw_output": self.a}) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                vote.main(["--pred", paths[0], str(tmp / "short.jsonl"), "--out", str(tmp / "bad.jsonl")])


if __name__ == "__main__":
    unittest.main()
