"""Triple-level vote over the predictions of several runs (e.g. seeds of one variant): a triple, in its strict
canonical form, is kept when at least --min-votes of the runs predict it for that text. Writes predictions in the
usual format (score them with src.eval.metrics) and a .meta.json with the inputs and their SHA-256."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Sequence

from src.data.canon import Triple, unique_triples
from src.data.download import sha256_of
from src.data.jsonl import read_jsonl, write_jsonl
from src.data.linearize import linearize
from src.eval.parse import parse


def vote(outputs: Sequence[str], min_votes: int) -> str:
    """Raw outputs of one text, one per run -> linearised triples that at least min_votes runs predict, in order of
    first appearance. A run that repeats a triple still gives it one vote."""
    votes: Counter[Triple] = Counter()
    for output in outputs:
        votes.update(unique_triples(parse(output)[0]))
    return linearize(t for t, n in votes.items() if n >= min_votes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Majority vote over the predictions of several runs.")
    ap.add_argument("--pred", type=Path, nargs="+", required=True, help="prediction files, one per run")
    ap.add_argument("--min-votes", type=int, help="runs that must predict a triple (default: a strict majority)")
    ap.add_argument("--out", type=Path, required=True, help="voted predictions, e.g. "
                                                            "results/predictions/vote_<variant>.<method>.<split>.jsonl")
    args = ap.parse_args(argv)
    min_votes = args.min_votes or len(args.pred) // 2 + 1
    if not 1 <= min_votes <= len(args.pred):
        ap.error(f"--min-votes must be between 1 and {len(args.pred)}")

    runs = [{r["id"]: r["raw_output"] for r in read_jsonl(path)} for path in args.pred]
    ids = list(runs[0])
    for path, run in zip(args.pred[1:], runs[1:]):
        if set(run) != set(ids):
            ap.error(f"{path} does not cover the same texts as {args.pred[0]}")
    write_jsonl(args.out, [{"id": i, "raw_output": vote([run[i] for run in runs], min_votes)} for i in ids])

    meta = {"predictions": str(args.out), "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "min_votes": min_votes, "inputs": [{"file": str(p), "sha256": sha256_of(p)} for p in args.pred]}
    meta_path = args.out.with_name(args.out.name.removesuffix(".jsonl") + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ids)} texts: kept triples predicted by at least {min_votes} of {len(runs)} runs; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
