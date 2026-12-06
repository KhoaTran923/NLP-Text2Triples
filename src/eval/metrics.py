"""Score Text-to-Triples outputs; every reported number comes from this file. Outputs and gold become sets of
canonical triples (a triple counts only if all three fields match). Writes micro P/R/F1, macro F1, exact-set
accuracy, unparseable rate, breakdowns and KG scores, plus one scored line per text."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from src.data.canon import Triple, canon_triple
from src.data.download import sha256_of
from src.data.jsonl import read_jsonl, write_jsonl
from src.eval.parse import parse

EVALUATOR_VERSION = "1.0"
# The files that decide every score. Their hash goes into each metrics file, so
# anyone can check which evaluator produced a number. Changing any of them after
# the freeze means: bump EVALUATOR_VERSION and re-score every run.
SCORING_FILES = ("src/data/canon.py", "src/data/linearize.py", "src/eval/parse.py", "src/eval/metrics.py")
ROOT = Path(__file__).resolve().parents[2]
BUCKETS = ("1", "2", ">=3")
FREQ_BINS = ("0", "1-9", "10-99", "100-999", ">=1000")
NDIGITS = 4


def _r(x: float) -> float:
    return round(x, NDIGITS)


@dataclass(frozen=True)
class ExampleScore:
    pred: tuple[Triple, ...]  # canonical, de-duplicated, in order of first appearance
    gold: tuple[Triple, ...]  # canonical, de-duplicated
    parse_ok: bool
    duplicates: int  # predicted triples dropped because they repeat an earlier one
    tp: int

    @property
    def n_pred(self) -> int:
        return len(self.pred)

    @property
    def n_gold(self) -> int:
        return len(self.gold)

    @property
    def f1(self) -> float:
        total = self.n_pred + self.n_gold
        return 2 * self.tp / total if total else 1.0

    @property
    def exact(self) -> bool:
        return set(self.pred) == set(self.gold)


def _dedup(triples: Iterable[Triple]) -> tuple[tuple[Triple, ...], int]:
    out: list[Triple] = []
    seen: set[Triple] = set()
    dropped = 0
    for t in triples:
        if t in seen:
            dropped += 1
        else:
            seen.add(t)
            out.append(t)
    return tuple(out), dropped


def score_example(raw_output: str | None, gold: Iterable[Sequence[str]], lenient: bool = False) -> ExampleScore:
    """Score one output against its gold triples (raw or canonical, any order). For a GRPO reward,
    .f1 is the triple F1 of one completion and .parse_ok tells whether its format is clean."""
    parsed, ok = parse(raw_output or "")
    if lenient:
        parsed = [canon_triple(t, lenient=True) for t in parsed]
    pred, duplicates = _dedup(parsed)
    gold_c, _ = _dedup(canon_triple(t, lenient) for t in gold)
    return ExampleScore(pred, gold_c, ok, duplicates, len(set(pred) & set(gold_c)))


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": _r(p), "recall": _r(r), "f1": _r(f), "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def aggregate(scores: Sequence[ExampleScore]) -> dict:
    """Micro P/R/F1, macro F1, exact-set accuracy and unparseable rate."""
    n = len(scores)
    micro = prf(sum(s.tp for s in scores), sum(s.n_pred for s in scores), sum(s.n_gold for s in scores))
    return {
        "n_texts": n,
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_f1": _r(sum(s.f1 for s in scores) / n) if n else 0.0,
        "exact_set_accuracy": _r(sum(s.exact for s in scores) / n) if n else 0.0,
        "unparseable_rate": _r(sum(not s.parse_ok for s in scores) / n) if n else 0.0,
        "tp": micro["tp"],
        "n_pred": micro["n_pred"],
        "n_gold": micro["n_gold"],
    }


def corpus_scores(outputs: Sequence[str | None], golds: Sequence[Iterable[Sequence[str]]],
                  lenient: bool = False) -> dict:
    """`aggregate` for parallel lists of outputs and gold triples (validation loops)."""
    if len(outputs) != len(golds):
        raise ValueError(f"{len(outputs)} outputs but {len(golds)} gold entries")
    return aggregate([score_example(o, g, lenient) for o, g in zip(outputs, golds)])


def text_groups(scores: Sequence[ExampleScore], labels: Sequence[str],
                order: Sequence[str] | None = None) -> dict:
    """`aggregate` per group of texts; groups without texts are left out."""
    groups: dict[str, list[ExampleScore]] = defaultdict(list)
    for s, label in zip(scores, labels):
        groups[label].append(s)
    keys = order if order is not None else sorted(groups, key=lambda g: (-len(groups[g]), g))
    return {g: aggregate(groups[g]) for g in keys if g in groups}


def triple_groups(scores: Sequence[ExampleScore], label: Callable[[Triple], str], order: Sequence[str]) -> dict:
    """Triple-level P/R/F1 per group. Gold and predicted triples are each grouped
    by their own label; a matched triple has the same label on both sides."""
    tp: Counter = Counter()
    n_pred: Counter = Counter()
    n_gold: Counter = Counter()
    for s in scores:
        pred = set(s.pred)
        for t in s.gold:
            g = label(t)
            n_gold[g] += 1
            if t in pred:
                tp[g] += 1
        for t in s.pred:
            n_pred[label(t)] += 1
    return {g: prf(tp[g], n_pred[g], n_gold[g]) for g in order if n_pred[g] or n_gold[g]}


def freq_bin(count: int) -> str:
    if count == 0:
        return "0"
    if count < 10:
        return "1-9"
    if count < 100:
        return "10-99"
    if count < 1000:
        return "100-999"
    return ">=1000"


def kg_scores(pred_sets: Iterable[Iterable[Triple]], gold_sets: Iterable[Iterable[Triple]]) -> dict:
    """Merge the triples of all texts into one graph per side (duplicates removed)
    and compare edges (triples), nodes (subjects and objects) and predicates."""
    pred = {tuple(t) for ts in pred_sets for t in ts}
    gold = {tuple(t) for ts in gold_sets for t in ts}

    def compare(p: set, g: set) -> dict:
        return prf(len(p & g), len(p), len(g))

    def nodes(kg: set) -> set:
        return {x for s, _, o in kg for x in (s, o)}

    return {
        "edges": compare(pred, gold),
        "nodes": compare(nodes(pred), nodes(gold)),
        "predicates": compare({t[1] for t in pred}, {t[1] for t in gold}),
    }


def bucket(n_gold: int) -> str:
    return "1" if n_gold == 1 else "2" if n_gold == 2 else ">=3"


def evaluate(gold_rows: Sequence[Mapping], outputs: Mapping[str, str | None],
             train_rows: Sequence[Mapping] | None = None) -> tuple[dict, list[dict]]:
    """Score `outputs` (id -> raw output) against every gold row. An id without an
    output scores as an empty output. Returns (metrics, one scored row per text)."""
    raw = [outputs.get(r["id"]) or "" for r in gold_rows]
    strict = [score_example(o, r["triples"]) for o, r in zip(raw, gold_rows)]
    lenient = [score_example(o, r["triples"], lenient=True) for o, r in zip(raw, gold_rows)]
    n = len(strict)

    overall = aggregate(strict)
    overall["pred_triples_per_text"] = _r(overall["n_pred"] / n) if n else 0.0
    overall["gold_triples_per_text"] = _r(overall["n_gold"] / n) if n else 0.0
    overall["duplicate_pred_triples"] = sum(s.duplicates for s in strict)
    sizes = [str(s.n_gold) for s in strict]
    metrics = {
        "n_texts": n,
        "strict": overall,
        "lenient": aggregate(lenient),
        "by_n_triples": text_groups(strict, [bucket(s.n_gold) for s in strict], BUCKETS),
        "by_n_triples_fine": text_groups(strict, sizes, sorted(set(sizes), key=int)),
        "by_seen_category": text_groups(
            strict, ["seen" if r.get("seen_category", True) else "unseen" for r in gold_rows], ("seen", "unseen")),
        "by_category": text_groups(strict, [str(r.get("category", "unknown")) for r in gold_rows]),
        "by_predicate_train_freq": None,
        "by_triple_in_train": None,
        "kg": kg_scores((s.pred for s in strict), (s.gold for s in strict)),
    }
    if train_rows is not None:
        train_triples = [canon_triple(t) for r in train_rows for t in r["triples"]]
        freq = Counter(t[1] for t in train_triples)  # text level: how often training shows it
        seen = set(train_triples)
        metrics["by_predicate_train_freq"] = triple_groups(strict, lambda t: freq_bin(freq[t[1]]), FREQ_BINS)
        metrics["by_triple_in_train"] = triple_groups(
            strict, lambda t: "seen" if t in seen else "unseen", ("seen", "unseen"))

    examples = [{
        "id": r["id"],
        "text": r.get("text", ""),
        "gold": [list(t) for t in s.gold],
        "raw_output": o,
        "pred": [list(t) for t in s.pred],
        "parse_ok": s.parse_ok,
        "category": r.get("category"),
        "n_triples": s.n_gold,
        "seen_category": r.get("seen_category"),
        "tp": s.tp,
        "tp_lenient": ls.tp,
        "f1": _r(s.f1),
        "exact": s.exact,
    } for r, o, s, ls in zip(gold_rows, raw, strict, lenient)]
    return metrics, examples


def load_predictions(path: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for k, row in enumerate(read_jsonl(path), 1):
        if "id" not in row or "raw_output" not in row:
            raise ValueError(f"{path.name}: record {k} needs the keys 'id' and 'raw_output'")
        out = row["raw_output"]
        if out is not None and not isinstance(out, str):
            raise ValueError(f"{path.name}: raw_output of {row['id']} is not a string")
        if row["id"] in outputs:
            raise ValueError(f"{path.name}: duplicate id {row['id']}")
        outputs[row["id"]] = out or ""
    return outputs


def scorer_fingerprint() -> str:
    """Hash of the scoring code, line endings normalised so that Windows and Linux
    checkouts agree."""
    h = hashlib.sha256()
    for rel in SCORING_FILES:
        h.update(rel.encode("utf-8") + b"\0")
        h.update((ROOT / rel).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def print_summary(report: dict) -> None:
    s, le = report["strict"], report["lenient"]
    print(f"{report['run']} on {report['split']}: {report['n_texts']} texts, "
          f"evaluator {report['evaluator']['version']} ({report['evaluator']['fingerprint']})")
    print(f"  strict  micro P/R/F1 {s['micro_precision']:.4f} / {s['micro_recall']:.4f} / {s['micro_f1']:.4f}"
          f" | macro F1 {s['macro_f1']:.4f} | exact {s['exact_set_accuracy']:.4f}"
          f" | unparseable {s['unparseable_rate']:.4f}")
    print(f"  lenient micro F1 {le['micro_f1']:.4f}")
    for name in ("by_n_triples", "by_seen_category"):
        print(f"  {name} (micro F1): " + ", ".join(f"{k} {v['micro_f1']:.4f}" for k, v in report[name].items()))
    for name in ("by_predicate_train_freq", "by_triple_in_train"):
        if report[name] is not None:
            print(f"  {name} (F1): " + ", ".join(f"{k} {v['f1']:.4f}" for k, v in report[name].items()))
    e = report["kg"]["edges"]
    print(f"  KG edges P/R/F1 {e['precision']:.4f} / {e['recall']:.4f} / {e['f1']:.4f}"
          f" ({e['n_pred']} predicted, {e['n_gold']} gold)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Text-to-Triples predictions against a processed split.")
    ap.add_argument("--pred", type=Path, required=True, help="JSONL with id and raw_output per text")
    ap.add_argument("--gold", type=Path, required=True, help="e.g. data/processed/test.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="metrics JSON, e.g. results/metrics/RUN.test.json")
    ap.add_argument("--examples", type=Path, help="per-text scored JSONL (default: <out>.examples.jsonl)")
    ap.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"),
                    help="train split for the frequency breakdowns (skipped if the file is missing)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="score gold ids without a prediction as empty outputs instead of failing")
    args = ap.parse_args(argv)

    gold_rows = read_jsonl(args.gold)
    try:
        outputs = load_predictions(args.pred)
    except ValueError as e:
        ap.error(str(e))
    gold_ids = [r["id"] for r in gold_rows]
    if len(set(gold_ids)) != len(gold_ids):
        ap.error(f"{args.gold.name}: duplicate ids")
    extra = sorted(outputs.keys() - set(gold_ids))
    if extra:
        ap.error(f"{len(extra)} prediction ids are not in {args.gold.name} (first: {extra[0]}); wrong split?")
    missing = [i for i in gold_ids if i not in outputs]
    if missing and not args.allow_missing:
        ap.error(f"{len(missing)} gold ids have no prediction (first: {missing[0]}); "
                 "pass --allow-missing to score them as empty outputs")
    train_rows = read_jsonl(args.train) if args.train.exists() else None

    metrics, examples = evaluate(gold_rows, outputs, train_rows)
    split = args.gold.stem
    report = {
        "run": args.pred.name.removesuffix(".jsonl").removesuffix("." + split),
        "split": split,
        "evaluator": {"version": EVALUATOR_VERSION, "fingerprint": scorer_fingerprint()},
        "inputs": {
            "pred": args.pred.name,
            "pred_sha256": sha256_of(args.pred),
            "gold": args.gold.name,
            "gold_sha256": sha256_of(args.gold),
            "train": args.train.name if train_rows is not None else None,
            "train_sha256": sha256_of(args.train) if train_rows is not None else None,
        },
        "missing_predictions": len(missing),
        **metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    examples_path = args.examples or args.out.with_name(args.out.name.removesuffix(".json") + ".examples.jsonl")
    write_jsonl(examples_path, examples)
    print_summary(report)
    print(f"wrote {args.out.as_posix()} and {examples_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
