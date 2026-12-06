"""Build data/processed/{train,val,test,val_1k}.jsonl and data/stats.json from the raw GEM WebNLG JSON.
Follows the GEM loading script, except that every reference text becomes its own example in every split.
Run from the repository root: python -m src.data.build_pairs"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.data.canon import Triple, canon_triple
from src.data.download import FILES, sha256_of
from src.data.jsonl import write_jsonl
from src.data.linearize import MARKERS, linearize

SPLITS = ("train", "val", "test")
# (triple sets, texts) per split, as published for WebNLG 3.0 English
EXPECTED = {"train": (13211, 35426), "val": (1667, 4464), "test": (1779, 5150)}
VAL_SUBSET_SIZE = 1000
VAL_SUBSET_SALT = "webnlg-val-1k"  # changing it changes which pairs are picked


def split_raw_triple(raw: str) -> tuple[str, str, str]:
    parts = raw.split(" | ")
    if len(parts) != 3:
        raise ValueError(f"expected 'subject | predicate | object', got {raw!r}")
    return parts[0], parts[1], parts[2]


def build_split(split: str, entries: list[dict], train_categories: set[str]) -> tuple[list[dict], Counter]:
    rows: list[dict] = []
    notes: Counter = Counter()
    for set_idx, entry in enumerate(entries):
        raw_triples = list(entry["input"])
        triples: list[Triple] = []
        for raw in raw_triples:
            t = canon_triple(split_raw_triple(raw))
            if not all(t):
                raise ValueError(f"{split}: empty field after canonicalisation in {raw!r}")
            if any(m in field for field in t for m in MARKERS):
                raise ValueError(f"{split}: a field contains an output marker in {raw!r}")
            if t not in triples:
                triples.append(t)
        if len(triples) < len(raw_triples):
            notes["sets_with_duplicates_after_canon"] += 1
        target = linearize(triples)
        set_id = f"{split}-{set_idx:05d}"
        for ref_idx, text in enumerate(entry["target"]):
            clean = " ".join(text.split())
            if clean != text:
                notes["texts_whitespace_normalised"] += 1
            if not clean:
                notes["empty_texts_dropped"] += 1
                continue
            rows.append({
                "id": f"{set_id}-{ref_idx}",
                "text": clean,
                "triples": [list(t) for t in triples],
                "target": target,
                "category": entry["category"],
                "n_triples": len(triples),
                "seen_category": entry["category"] in train_categories,
                "set_id": set_id,
                "webnlg_id": entry["webnlg-id"],
                "raw_triples": raw_triples,
            })
    return rows, notes


def _hash_int(*parts: str) -> int:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def val_subset(rows: list[dict], size: int = VAL_SUBSET_SIZE, salt: str = VAL_SUBSET_SALT) -> list[dict]:
    """One text from each of `size` val triple sets, chosen by SHA-256 hashes rather than an RNG, so the
    choice does not depend on the Python version. Rows stay in hash order: any prefix is a random subset."""
    by_set: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_set[r["set_id"]].append(r)
    chosen = sorted(by_set, key=lambda s: _hash_int(salt, s))[:size]
    return [by_set[s][_hash_int(salt, s, "text") % len(by_set[s])] for s in chosen]


# stats

def describe(values: list[int]) -> dict:
    v = sorted(values)

    def at(q: float) -> int:
        return v[min(len(v) - 1, int(q * len(v)))]

    return {"mean": round(statistics.fmean(v), 1), "p50": at(0.50), "p95": at(0.95), "p99": at(0.99), "max": v[-1]}


def pct(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 2) if whole else 0.0


def bucket(n: int) -> str:
    return "1" if n == 1 else "2" if n == 2 else ">=3"


def one_row_per_set(rows: list[dict]) -> list[dict]:
    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(r["set_id"], r)
    return list(first.values())


def split_stats(rows: list[dict], notes: Counter) -> dict:
    sets = one_row_per_set(rows)
    triples = [tuple(t) for r in sets for t in r["triples"]]
    n_triples = Counter(r["n_triples"] for r in rows)
    buckets = Counter(bucket(r["n_triples"]) for r in rows)
    cats = Counter(r["category"] for r in rows)
    texts = Counter(r["text"] for r in rows)
    return {
        "triple_sets": len(sets),
        "texts": len(rows),
        "triples_in_sets": len(triples),
        "distinct_triples": len(set(triples)),
        "distinct_predicates": len({t[1] for t in triples}),
        "distinct_entities": len({x for t in triples for x in (t[0], t[2])}),
        "texts_by_n_triples": {str(k): n_triples[k] for k in sorted(n_triples)},
        "texts_by_bucket": {k: buckets[k] for k in ("1", "2", ">=3")},
        "texts_seen_category": sum(r["seen_category"] for r in rows),
        "texts_unseen_category": sum(not r["seen_category"] for r in rows),
        "texts_by_category": {c: cats[c] for c in sorted(cats, key=lambda c: (-cats[c], c))},
        "text_words": describe([len(r["text"].split()) for r in rows]),
        "target_words": describe([len(r["target"].split()) for r in rows]),
        "texts_occurring_more_than_once": sum(1 for n in texts.values() if n > 1),
        "notes": {k: notes[k] for k in sorted(notes)},
    }


def overlap_with_train(rows: list[dict], train_rows: list[dict]) -> dict:
    """How much of `rows` was already seen in train (set level for triples)."""
    train_sets = one_row_per_set(train_rows)
    train_texts = {r["text"] for r in train_rows}
    train_triple_sets = {frozenset(map(tuple, r["triples"])) for r in train_sets}
    train_triples = {tuple(t) for r in train_sets for t in r["triples"]}
    train_preds = {t[1] for t in train_triples}
    sets = one_row_per_set(rows)
    triples = [tuple(t) for r in sets for t in r["triples"]]
    return {
        "texts": len(rows),
        "texts_also_in_train": sum(r["text"] in train_texts for r in rows),
        "triple_sets_also_in_train": sum(frozenset(map(tuple, r["triples"])) in train_triple_sets for r in sets),
        "triples_seen_in_train_pct": pct(sum(t in train_triples for t in triples), len(triples)),
        "triples_with_unseen_predicate_pct": pct(sum(t[1] not in train_preds for t in triples), len(triples)),
        "predicates_unseen_in_train": len({t[1] for t in triples} - train_preds),
    }


def print_summary(stats: dict, out_dir: Path) -> None:
    head = ("split", "sets", "texts", "1", "2", ">=3", "unseen_cat", "words_p95", "target_p95")
    print("{:<6}{:>7}{:>8}{:>7}{:>7}{:>7}{:>12}{:>11}{:>12}".format(*head))
    for s, st in stats["splits"].items():
        b = st["texts_by_bucket"]
        print("{:<6}{:>7}{:>8}{:>7}{:>7}{:>7}{:>12}{:>11}{:>12}".format(
            s, st["triple_sets"], st["texts"], b["1"], b["2"], b[">=3"],
            st["texts_unseen_category"], st["text_words"]["p95"], st["target_words"]["p95"]))
    for name, ov in stats["overlap_with_train"].items():
        print(f"{name}: triples seen in train {ov['triples_seen_in_train_pct']}%, "
              f"unseen predicate {ov['triples_with_unseen_predicate_pct']}%, "
              f"texts also in train {ov['texts_also_in_train']}/{ov['texts']}")
    for name, info in stats["processed_files"].items():
        print(f"wrote {(out_dir / name).as_posix()}: {info['rows']} rows, sha256 {info['sha256'][:16]}...")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build (text -> triples) pairs from raw WebNLG.")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--stats", type=Path, default=Path("data/stats.json"))
    args = ap.parse_args(argv)

    raw: dict[str, list[dict]] = {}
    for split in SPLITS:
        path = args.raw / FILES[split][0]
        if not path.exists():
            print(f"missing {path}; run first: python -m src.data.download", file=sys.stderr)
            return 1
        with path.open(encoding="utf-8") as f:
            raw[split] = json.load(f)["values"]

    train_categories = {e["category"] for e in raw["train"]}
    rows: dict[str, list[dict]] = {}
    notes: dict[str, Counter] = {}
    for split in SPLITS:
        rows[split], notes[split] = build_split(split, raw[split], train_categories)
        got = (len(raw[split]), len(rows[split]))
        if got != EXPECTED[split]:
            print(f"{split}: expected {EXPECTED[split]} (sets, texts), got {got}", file=sys.stderr)
            return 1

    outputs = {f"{s}.jsonl": rows[s] for s in SPLITS}
    outputs["val_1k.jsonl"] = val_subset(rows["val"])
    files = {}
    for name, data in outputs.items():
        write_jsonl(args.out / name, data)
        files[name] = {"rows": len(data), "sha256": sha256_of(args.out / name)}

    test_seen = [r for r in rows["test"] if r["seen_category"]]
    test_unseen = [r for r in rows["test"] if not r["seen_category"]]
    stats = {
        "source_files": {s: {"file": FILES[s][0], "sha256": sha256_of(args.raw / FILES[s][0])} for s in SPLITS},
        "processed_files": files,
        "val_1k": {"size": VAL_SUBSET_SIZE, "salt": VAL_SUBSET_SALT,
                   "rule": "one text from each of 1000 val triple sets, both chosen by SHA-256 hash; "
                           "rows in hash order, so any prefix is a random subset"},
        "splits": {s: split_stats(rows[s], notes[s]) for s in SPLITS},
        "overlap_with_train": {
            "val": overlap_with_train(rows["val"], rows["train"]),
            "test": overlap_with_train(rows["test"], rows["train"]),
            "test_seen_category": overlap_with_train(test_seen, rows["train"]),
            "test_unseen_category": overlap_with_train(test_unseen, rows["train"]),
        },
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    with args.stats.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print_summary(stats, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
