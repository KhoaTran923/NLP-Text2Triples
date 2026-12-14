"""Build data/processed/{fit,val_hard_dev,val_hard_eval}.jsonl from train.jsonl: a validation set of unseen
categories, to measure generalisation without the test split. Same held-out categories as part 2 (LLM).
Run from the repository root after src.data.build_pairs: python -m src.data.val_hard"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data.build_pairs import val_subset
from src.data.download import sha256_of
from src.data.jsonl import read_jsonl, write_jsonl

HOLDOUT = ("WrittenWork", "Politician")
DEV_SIZE = 1000
DEV_SALT = "webnlg-val-hard-dev"


def split(train: list[dict], holdout: tuple[str, ...] = HOLDOUT, dev_size: int = DEV_SIZE) -> dict[str, list[dict]]:
    """fit = train without the held-out categories. val_hard = their texts, minus texts whose triple set also
    occurs in fit; split by triple set into dev (one text per set, chosen by hash) and eval (all other sets)."""
    fit = [r for r in train if r["category"] not in holdout]
    fit_sets = {frozenset(map(tuple, r["triples"])) for r in fit}
    held = [dict(r, seen_category=False) for r in train
            if r["category"] in holdout and frozenset(map(tuple, r["triples"])) not in fit_sets]
    dev = val_subset(held, dev_size, DEV_SALT)
    dev_sets = {r["set_id"] for r in dev}
    return {"fit": fit, "val_hard_dev": dev, "val_hard_eval": [r for r in held if r["set_id"] not in dev_sets]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build fit / val_hard_dev / val_hard_eval from train.jsonl.")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = ap.parse_args(argv)
    train_path = args.processed / "train.jsonl"
    if not train_path.exists():
        print(f"missing {train_path}; run first: python -m src.data.build_pairs", file=sys.stderr)
        return 1
    train = read_jsonl(train_path)
    parts = split(train)
    held_out = sum(r["category"] in HOLDOUT for r in train)
    for name, rows in parts.items():
        write_jsonl(args.processed / f"{name}.jsonl", rows)
        print(f"{name}.jsonl: {len(rows)} texts, {len({r['set_id'] for r in rows})} triple sets, "
              f"sha256 {sha256_of(args.processed / f'{name}.jsonl')[:16]}")
    dropped = held_out - len(parts["val_hard_dev"]) - len(parts["val_hard_eval"])
    print(f"held out {', '.join(HOLDOUT)}: {held_out} texts; {dropped} dropped (their triple set is also in fit "
          f"or, for dev, they are other texts of a dev triple set)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
