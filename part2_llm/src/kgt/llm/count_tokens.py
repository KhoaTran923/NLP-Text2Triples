"""Experiment A1 without a GPU: how many tokens does each answer format cost?

    python -m kgt.llm.count_tokens --models Qwen/Qwen3-1.7B google/flan-t5-large --n 2000

Only the tokenizers are downloaded (a few MB each), never the model weights.
For every tokenizer and every way of writing the answer it reports

* the answer length in tokens (mean, median, 95th percentile, max), and
* ``survive``: the share of answers whose triple set is unchanged after
  encode -> decode -> parse. Below 100% means the tokenizer cannot write the
  format (unknown characters), so the model could never produce those answers.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from kgt.data import load_samples
from kgt.eval import normalize_set

from .format import ALT_SEP, PromptSpec, decode_ids, encode_prompt

# (label, format, spaces, separator)
VARIANTS = [
    ("gem", "gem", False, "\n"),
    ("gem+spaces", "gem", True, "\n"),
    ("gem ||", "gem", False, ALT_SEP),
    ("gem+spaces ||", "gem", True, ALT_SEP),
    ("rebel", "rebel", False, "\n"),
    ("json", "json", False, "\n"),
]


def count_for_tokenizer(tokenizer, samples) -> list[dict]:
    rows = []
    for label, fmt, spaces, sep in VARIANTS:
        spec = PromptSpec(fmt=fmt, spaces=spaces, sep=sep)
        lengths, survived = [], 0
        for sample in samples:
            ids = tokenizer(spec.answer(sample.triples), add_special_tokens=False).input_ids
            lengths.append(len(ids))
            parsed = spec.parse(decode_ids(tokenizer, ids))
            survived += parsed is not None and normalize_set(parsed) == normalize_set(sample.triples)
        prompt_lengths = [len(encode_prompt(tokenizer, s.text, spec)) for s in samples[:200]]
        lengths.sort()
        rows.append({
            "variant": label,
            "answer_mean": statistics.mean(lengths),
            "answer_median": statistics.median(lengths),
            "answer_p95": lengths[int(0.95 * (len(lengths) - 1))],
            "answer_max": lengths[-1],
            "survive": survived / len(samples),
            "prompt_mean": statistics.mean(prompt_lengths),
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help="HF model ids (tokenizer only)")
    parser.add_argument("--n", type=int, default=2000, help="number of train samples to measure")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="write the table as JSON to this file")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    train = load_samples("train")
    samples = random.Random(args.seed).sample(train, min(args.n, len(train)))
    table = {}
    for name in args.models:
        tokenizer = AutoTokenizer.from_pretrained(name)
        table[name] = count_for_tokenizer(tokenizer, samples)
        print(f"\n{name}  (n={len(samples)} train samples)")
        print(f"{'variant':<16}{'mean':>8}{'median':>8}{'p95':>6}{'max':>6}{'survive':>9}{'prompt':>8}")
        for row in table[name]:
            print(f"{row['variant']:<16}{row['answer_mean']:>8.1f}{row['answer_median']:>8.0f}"
                  f"{row['answer_p95']:>6}{row['answer_max']:>6}{row['survive']:>9.1%}{row['prompt_mean']:>8.1f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(table, indent=2), encoding="utf-8")
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
