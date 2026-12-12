"""Decode a split with a trained scratch Transformer (greedy or beam search; float32 unless --bf16). Writes
results/predictions/<run>.<method>.<split>.jsonl and .meta.json; --score also runs the evaluator. <method> is
greedy or beamK, plus beam settings other than the defaults, e.g. beam4-lp1-first_k, and -ent with
--constrain-entities."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from src.data.download import sha256_of
from src.data.jsonl import read_jsonl, write_jsonl
from src.eval import metrics
from src.tokenizer.bpe import TripleTokenizer
from src.transformer.constrain import EntityConstraint
from src.transformer.data import encode_rows
from src.transformer.decode import STOPPING
from src.transformer.runtime import (ROOT, environment, generate, git_state, load_checkpoint, now, rel, resolve,
                                     write_json)

SPLITS = ("train", "val", "val_1k", "test")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write predictions of a trained scratch Transformer.")
    ap.add_argument("--run", type=Path, help="run directory, e.g. results/runs/transformer_base")
    ap.add_argument("--checkpoint", type=Path, help="default: <run>/best.pt")
    ap.add_argument("--split", choices=SPLITS, default="val", help="data/processed/<split>.jsonl (default: val)")
    ap.add_argument("--data", type=Path, help="another processed JSONL file instead of --split")
    ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy decoding (default)")
    ap.add_argument("--length-penalty", type=float, default=0.6, help="alpha of the GNMT length penalty (beam only)")
    ap.add_argument("--stopping", choices=STOPPING, default="bound",
                    help="when beam search stops a text (default: bound; first_k = fairseq's rule)")
    ap.add_argument("--constrain-entities", action="store_true",
                    help="subjects and objects only as spans of the text or entities of the run's training data")
    ap.add_argument("--max-len", type=int, help="generation cap (default: decoding.max_len of the run)")
    ap.add_argument("--batch-size", type=int, help="decoder rows per batch, i.e. texts x beams "
                                                    "(default: decoding.batch_size of the run)")
    ap.add_argument("--bf16", action="store_true", help="decode under bf16 autocast (default: float32)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", help="prediction name (default: <run>.<greedy|beamK>)")
    ap.add_argument("--out", type=Path, help="predictions file (default: results/predictions/<name>.<split>.jsonl)")
    ap.add_argument("--score", action="store_true", help="score the predictions with src.eval.metrics")
    ap.add_argument("--overwrite", action="store_true", help="replace existing predictions")
    args = ap.parse_args(argv)

    if args.checkpoint is None and args.run is None:
        ap.error("give --run or --checkpoint")
    if args.beam_size < 1:
        ap.error("--beam-size must be at least 1")
    checkpoint = resolve(args.checkpoint or args.run / "best.pt")
    run_dir = resolve(args.run) if args.run else checkpoint.parent
    data = resolve(args.data or Path("data/processed") / f"{args.split}.jsonl")
    split = data.stem
    method = "greedy" if args.beam_size == 1 else f"beam{args.beam_size}"
    if args.beam_size > 1 and args.length_penalty != 0.6:
        method += f"-lp{args.length_penalty:g}"
    if args.beam_size > 1 and args.stopping != "bound":
        method += f"-{args.stopping}"
    if args.constrain_entities:
        method += "-ent"
    name = args.name or f"{run_dir.name}.{method}"
    out = resolve(args.out or Path("results/predictions") / f"{name}.{split}.jsonl")
    if out.exists() and not args.overwrite:
        ap.error(f"{rel(out)} exists; pass --overwrite to replace it")

    device = torch.device(args.device)
    model, ckpt = load_checkpoint(checkpoint, device)
    cfg = ckpt["config"]
    tk_path = resolve(cfg["data"]["tokenizer"])
    tk_sha = sha256_of(tk_path)
    run_meta = run_dir / "meta.json"
    if run_meta.exists():  # the tokenizer must be the one the model was trained with
        trained_with = json.loads(run_meta.read_text(encoding="utf-8"))["tokenizer"]["sha256"]
        if trained_with != tk_sha:
            ap.error(f"{rel(tk_path)} differs from the tokenizer of {rel(run_dir)} (SHA-256 mismatch)")
    tk = TripleTokenizer.load(tk_path)
    rows = read_jsonl(data)
    examples, cut = encode_rows(rows, tk, cfg["data"]["max_src_len"], cfg["data"]["max_tgt_len"])
    max_len = args.max_len or cfg["decoding"]["max_len"]
    batch_size = args.batch_size or cfg["decoding"]["batch_size"]
    constraint = None
    if args.constrain_entities:
        train_path = resolve(cfg["data"]["train"])
        entities = {e for r in read_jsonl(train_path) for s, _, o in r["triples"] for e in (s, o)}
        constraint = EntityConstraint(tk, entities, [r["text"] for r in rows])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    outputs, no_eos = generate(model, examples, tk, device, args.bf16, max_len, batch_size, args.beam_size,
                               args.length_penalty, args.stopping, constraint)
    elapsed = time.perf_counter() - start
    write_jsonl(out, [{"id": r["id"], "raw_output": o} for r, o in zip(rows, outputs)])

    decoding = {"method": method, "beam_size": args.beam_size, "max_len": max_len, "batch_size": batch_size,
                "precision": "bf16" if args.bf16 else "float32", "banned": ["<pad>", "<bos>", "<unk>"]}
    if args.beam_size > 1:
        decoding.update(length_penalty=args.length_penalty, stopping=args.stopping)
    if constraint is not None:
        decoding["constrain_entities"] = {"train": rel(train_path), "train_entities": len(entities),
                                          "max_words": constraint.max_words}
    meta = {
        "predictions": rel(out), "date": now(), "command": " ".join(["python", "-m", "src.predict_transformer",
                                                                      *(argv or sys.argv[1:])]),
        "checkpoint": {"file": rel(checkpoint), "epoch": ckpt["epoch"], "step": ckpt["step"],
                       "val1k_micro_f1": ckpt["metrics"].get("val1k_micro_f1")},
        "data": {"file": rel(data), "sha256": sha256_of(data), "texts": len(rows),
                 "truncated_sources": cut["truncated_sources"]},
        "tokenizer": {"file": rel(tk_path), "sha256": tk_sha},
        "decoding": decoding, "no_eos": no_eos,
        "time_s": round(elapsed, 1), "texts_per_s": round(len(rows) / elapsed, 1),
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                         if device.type == "cuda" else None),
        "environment": environment(device), "git": git_state(),
    }
    write_json(out.with_name(out.name.removesuffix(".jsonl") + ".meta.json"), meta)
    print(f"{len(rows)} texts of {split} decoded ({method}) in {elapsed:.1f}s; {no_eos} cut at max_len "
          f"without <eos>; wrote {rel(out)}")

    if args.score:
        metrics_out = ROOT / "results" / "metrics" / (out.name.removesuffix(".jsonl") + ".json")
        if args.out:  # predictions written elsewhere: keep their scores next to them
            metrics_out = out.with_name(out.name.removesuffix(".jsonl") + ".metrics.json")
        # "seen in train" breakdowns refer to the data the model was trained on (fit.jsonl for val_hard runs)
        return metrics.main(["--pred", str(out), "--gold", str(data), "--out", str(metrics_out),
                             "--train", str(resolve(cfg["data"]["train"]))])
    return 0


if __name__ == "__main__":
    sys.exit(main())
