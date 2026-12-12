"""Breakdown tables for the report, from the files src/eval/metrics.py wrote: micro F1 by number of triples, by
seen/unseen category, by category, by how often the predicate occurs in train, for triples in / not in train, and
per predicate (from the per-text .examples.jsonl). A system is a label and one or more scored outputs (e.g. its
seeds), given as <run>.<method>; their scores are averaged. Prints Markdown."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from src.data.canon import unique_triples

ROOT = Path(__file__).resolve().parents[2]
FREQ_ORDER = ("0", "1-9", "10-99", "100-999", ">=1000")


def load(stem: str, split: str) -> dict:
    path = ROOT / "results" / "metrics" / f"{stem}.{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; score the predictions with src.eval.metrics first")
    return json.loads(path.read_text(encoding="utf-8"))


def read_examples(stem: str, split: str) -> tuple[dict[str, Counter], dict[str, bool]]:
    """tp / n_pred / n_gold per predicate over all texts (strict canonical forms, duplicates dropped), and whether
    each category was seen in train."""
    counts = {"tp": Counter(), "n_pred": Counter(), "n_gold": Counter()}
    seen: dict[str, bool] = {}
    path = ROOT / "results" / "metrics" / f"{stem}.{split}.examples.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            seen[x["category"]] = x["seen_category"]
            pred, gold = set(unique_triples(x["pred"])), set(unique_triples(x["gold"]))
            counts["n_pred"].update(p for _, p, _ in pred)
            counts["n_gold"].update(p for _, p, _ in gold)
            counts["tp"].update(p for _, p, _ in pred & gold)
    return counts, seen


def f1(tp: int, n_pred: int, n_gold: int) -> float:
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0


def cell(values: Sequence[float | None]) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.mean(values):.3f}" if values else "-"


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def group_table(systems, metrics, key: str, keys: Sequence[str], name: str, size: str, score: str,
                labels: dict[str, str] | None = None) -> list[str]:
    """One row per group of metrics[...][key]; the size column comes from the first system's first file."""
    first = metrics[systems[0][0]][0][key]
    rows = []
    for k in keys:
        if k not in first:
            continue
        rows.append([(labels or {}).get(k, k), f"{first[k][size]:,}"]
                    + [cell([m[key][k][score] if k in m[key] else None for m in metrics[label]])
                       for label, _ in systems])
    return table([name, size.replace("n_", "").replace("_", " "), *(label for label, _ in systems)], rows)


def build(systems: Sequence[tuple[str, Sequence[str]]], split: str, top_predicates: int = 15) -> list[str]:
    metrics = {label: [load(s, split) for s in stems] for label, stems in systems}
    examples = {label: [read_examples(s, split) for s in stems] for label, stems in systems}
    first, (gold_counts, seen) = metrics[systems[0][0]][0], examples[systems[0][0]][0]
    runs = "; ".join(f"{label}: {len(stems)}" for label, stems in systems)
    out = [f"**{split}: micro F1 by group** (strict; scores averaged over the outputs of each system - {runs})", ""]

    out += ["*By number of gold triples per text: 1, 2, 3 or more*", ""]
    out += group_table(systems, metrics, "by_n_triples", ["1", "2", ">=3"], "Triples", "n_texts", "micro_f1",
                       {">=3": "≥ 3"}) + [""]
    out += ["*By number of gold triples per text, one row per count*", ""]
    out += group_table(systems, metrics, "by_n_triples_fine", sorted(first["by_n_triples_fine"], key=int),
                       "Triples", "n_texts", "micro_f1") + [""]

    if len(first["by_seen_category"]) > 1:
        out += ["*Categories seen and not seen in train*", ""]
        out += group_table(systems, metrics, "by_seen_category", ["seen", "unseen"], "Categories", "n_texts",
                           "micro_f1") + [""]

    order = sorted(first["by_category"], key=lambda c: (not seen.get(c, True), -first["by_category"][c]["n_texts"], c))
    out += ["*By category*", ""]
    out += group_table(systems, metrics, "by_category", order, "Category", "n_texts", "micro_f1",
                       {c: f"{c} (unseen)" for c in order if not seen.get(c, True)}) + [""]

    out += ["*By how often the predicate occurs in train*", ""]
    out += group_table(systems, metrics, "by_predicate_train_freq", FREQ_ORDER, "Occurrences in train", "n_gold",
                       "f1") + [""]
    out += ["*Triples that occur in train and triples that do not*", ""]
    out += group_table(systems, metrics, "by_triple_in_train", ["seen", "unseen"], "Triple", "n_gold", "f1",
                       {"seen": "in train", "unseen": "not in train"}) + [""]

    rows = []
    for p, n in sorted(gold_counts["n_gold"].items(), key=lambda kv: (-kv[1], kv[0]))[:top_predicates]:
        rows.append([p, f"{n:,}"] + [cell([f1(c["tp"][p], c["n_pred"][p], c["n_gold"][p]) for c, _ in examples[label]])
                                     for label, _ in systems])
    out += [f"*The {len(rows)} most frequent gold predicates of {split}*", ""]
    out += table(["Predicate", "gold", *(label for label, _ in systems)], rows) + [""]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Breakdown tables (micro F1 by group) for one or more systems.")
    ap.add_argument("--split", default="test", help="metrics files results/metrics/<run>.<method>.<split>.json")
    ap.add_argument("--system", action="append", nargs="+", required=True, metavar=("LABEL", "RUN.METHOD"),
                    help="a label and its scored outputs, e.g. Pre-LN transformer_preln.beam4-lp1 "
                         "transformer_preln-s2.beam4-lp1")
    ap.add_argument("--top-predicates", type=int, default=15, help="rows of the per-predicate table")
    ap.add_argument("--out", type=Path, help="also write the tables to this Markdown file")
    args = ap.parse_args(argv)
    if any(len(s) < 2 for s in args.system):
        ap.error("--system needs a label and at least one RUN.METHOD")
    try:
        lines = build([(s[0], s[1:]) for s in args.system], args.split, args.top_predicates)
    except FileNotFoundError as e:
        ap.error(str(e))
    text = "\n".join(lines)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        out = args.out if args.out.is_absolute() else ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
