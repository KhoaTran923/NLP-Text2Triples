"""Train the shared byte-level BPE on the train split only (texts and triple fields; markers are special
tokens), write token-length statistics per split and check that every target survives encode -> decode.
Run: python -m src.tokenizer.train_bpe --vocab-size 8000 (writes data/tokenizer/bpe_8000.json, .stats.json)"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from src.data.download import sha256_of
from src.data.jsonl import read_jsonl
from src.tokenizer.bpe import SPECIAL_TOKENS, TripleTokenizer


def training_corpus(rows: list[dict]) -> Iterator[str]:
    for r in rows:
        yield r["text"]
        yield " ".join(field for triple in r["triples"] for field in triple)


def train(rows: list[dict], vocab_size: int, min_frequency: int = 2) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(training_corpus(rows), trainer=trainer, length=2 * len(rows))
    return tok


def describe(values: Iterable[int]) -> dict:
    v = sorted(values)

    def at(q: float) -> int:
        return v[min(len(v) - 1, int(q * len(v)))]

    return {"mean": round(sum(v) / len(v), 1), "p50": at(0.50), "p95": at(0.95), "p99": at(0.99), "max": v[-1]}


def length_stats(tk: TripleTokenizer, rows: list[dict]) -> dict:
    src = tk.encode_sources([r["text"] for r in rows])
    tgt = tk.encode_targets([r["target"] for r in rows])
    failures = [r["id"] for r, ids in zip(rows, tgt) if tk.decode_target(ids) != r["target"]]
    return {
        "source_tokens": describe(len(ids) for ids in src),
        "target_tokens": describe(len(ids) for ids in tgt),  # without <bos>/<eos>
        "unk_tokens": sum(i == tk.unk_id for ids in src + tgt for i in ids),
        "round_trip_failures": len(failures),
        "round_trip_failure_ids": failures[:10],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the shared BPE tokenizer on train only.")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/tokenizer"))
    args = ap.parse_args(argv)

    train_path = args.data / "train.jsonl"
    rows = {s: read_jsonl(args.data / f"{s}.jsonl") for s in ("train", "val", "test")}
    tok = train(rows["train"], args.vocab_size, args.min_frequency)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"bpe_{args.vocab_size}.json"
    tok.save(str(out))

    tk = TripleTokenizer.load(out)
    stats = {
        "tokenizer": out.name,
        "tokenizer_sha256": sha256_of(out),
        "trained_on": {"file": train_path.name, "sha256": sha256_of(train_path)},
        "vocab_size": tk.vocab_size,
        "min_frequency": args.min_frequency,
        "special_tokens": {t: tk.tok.token_to_id(t) for t in SPECIAL_TOKENS},
        "splits": {s: length_stats(tk, r) for s, r in rows.items()},
    }
    stats_path = args.out_dir / f"bpe_{args.vocab_size}.stats.json"
    with stats_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"vocab {tk.vocab_size} -> {out.as_posix()}")
    for s, st in stats["splits"].items():
        a, b = st["source_tokens"], st["target_tokens"]
        print(f"{s:<5} source p50/p95/p99/max {a['p50']}/{a['p95']}/{a['p99']}/{a['max']}"
              f" | target {b['p50']}/{b['p95']}/{b['p99']}/{b['max']}"
              f" | unk {st['unk_tokens']} | round-trip failures {st['round_trip_failures']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
