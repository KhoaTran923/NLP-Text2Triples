"""Batched generation -> parse -> score, and the zero/few-shot CLI (experiment A4).

    python -m kgt.llm.generate --config configs/llm/a4_qwen3_1.7b_nothink.yaml
    python -m kgt.llm.generate --config <training config> --set adapter=outputs/<exp>/adapter

Scoring always goes through ``kgt.eval.score`` (the project's single metric
implementation). An answer from which no triple can be parsed is passed as
``None``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import random
import time
from pathlib import Path
from typing import Sequence

import torch

from kgt.data import Sample, load_samples, val_hard_split
from kgt.eval import breakdown, score, size_bucket

from .config import LLMConfig, load_config
from .format import FewShot, decode_ids, encode_prompt
from .modeling import (
    autocast,
    count_parameters,
    get_device,
    is_seq2seq,
    limit_gpu_memory,
    load_model_and_tokenizer,
)


# --------------------------------------------------------------------------- #
# Padding
# --------------------------------------------------------------------------- #
def pad_batch(seqs: Sequence[Sequence[int]], pad_id: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length id lists into ``(input_ids, attention_mask)``.

    ``side="left"`` is required for a decoder-only model at generation time: the
    model continues from the *last* position of every row, so the real prompt
    must end there and the padding has to go in front. (Right padding would make
    the model continue after a run of pad tokens.) An encoder input can be
    padded on the right as usual.
    """
    width = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, seq in enumerate(seqs):
        if side == "left":
            input_ids[row, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, width - len(seq):] = 1
        else:
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, : len(seq)] = 1
    return input_ids, attention_mask


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def eos_ids(model, tokenizer) -> list[int]:
    """Every token id that ends an answer (tokenizer EOS plus the model's own list)."""
    ids = {tokenizer.eos_token_id}
    extra = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(extra, int):
        ids.add(extra)
    elif extra:
        ids.update(extra)
    return sorted(i for i in ids if i is not None)


@torch.inference_mode()
def generate_batch(
    model, tokenizer, prompts: Sequence[Sequence[int]], cfg: LLMConfig, device: torch.device, precision: str
) -> list[dict]:
    """Generate one answer per prompt. Returns ``[{"ids", "n_tokens", "hit_max", "stop_token"}, ...]``.

    ``ids`` are the generated token ids up to (not including) the first EOS,
    ``n_tokens`` counts the generated tokens including that EOS, ``hit_max`` is
    True when the answer was cut off by ``max_new_tokens``. ``stop_token`` is
    the EOS id that ended the answer (``None`` when cut off); ``kgt.llm.grpo``
    needs it to score exactly the sequence that was sampled.
    """
    seq2seq = is_seq2seq(model)
    stop = eos_ids(model, tokenizer)
    input_ids, attention_mask = pad_batch(prompts, tokenizer.pad_token_id, "right" if seq2seq else "left")

    # Explicit decoding settings: the generation_config shipped with a model
    # (Qwen: sampling, repetition_penalty 1.05) must not leak into a greedy run.
    kwargs = dict(
        max_new_tokens=cfg.max_new_tokens,
        do_sample=cfg.do_sample,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop,
        use_cache=True,
    )
    if cfg.do_sample:
        kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k)
    else:
        kwargs.update(temperature=None, top_p=None, top_k=None)

    with autocast(device, precision):
        output = model.generate(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), **kwargs
        )
    # Keep only the new tokens: a decoder-only model returns prompt + answer,
    # an encoder-decoder returns the decoder start token + answer.
    new_tokens = output[:, 1:] if seq2seq else output[:, input_ids.shape[1]:]

    results = []
    stop_set = set(stop)
    for row in new_tokens.tolist():
        end = next((i for i, token in enumerate(row) if token in stop_set), None)
        if end is None:      # never produced EOS -> ran into max_new_tokens
            results.append({"ids": row, "n_tokens": len(row), "hit_max": True, "stop_token": None})
        else:
            results.append({"ids": row[:end], "n_tokens": end + 1, "hit_max": False, "stop_token": row[end]})
    return results


# --------------------------------------------------------------------------- #
# Evaluation set
# --------------------------------------------------------------------------- #
def pick_eval_samples(name: str, cfg: LLMConfig, train: Sequence[Sample] | None = None) -> list[Sample]:
    """A fixed random subset of an evaluation set (same ids for every experiment).

    ``val`` is the official validation split; ``val_hard`` is the part of train
    held out by category (``kgt.data.val_hard_split``), which a model may only
    be scored on if it was trained on the ``fit`` part.
    """
    if name == "val":
        pool = load_samples("validation")
    elif name == "val_hard":
        pool = val_hard_split(train if train is not None else load_samples("train"))[1]
    elif name == "test":
        if not cfg.allow_test:
            raise ValueError("test split refused: allow_test is false")
        pool = load_samples("test")
    else:
        raise ValueError(f"unknown eval set {name!r}")
    pool = sorted(pool, key=lambda s: s.sample_id)
    if cfg.eval_samples and cfg.eval_samples < len(pool):
        pool = random.Random(cfg.eval_seed).sample(pool, cfg.eval_samples)
    return pool


def pick_few_shot(cfg: LLMConfig, train: Sequence[Sample]) -> FewShot:
    """``cfg.few_shot`` solved examples from the fit part of train (never from an eval set)."""
    if cfg.few_shot <= 0:
        return ()
    fit, _ = val_hard_split(train)
    chosen = random.Random(cfg.seed).sample(sorted(fit, key=lambda s: s.sample_id), cfg.few_shot)
    return tuple((s.text, s.triples) for s in chosen)


# --------------------------------------------------------------------------- #
# Generate -> parse -> score
# --------------------------------------------------------------------------- #
def evaluate(
    model,
    tokenizer,
    samples: Sequence[Sample],
    cfg: LLMConfig,
    device: torch.device,
    precision: str,
    few_shot: FewShot = (),
    train_categories: Sequence[str] | set[str] | None = None,
) -> tuple[dict, list[dict]]:
    """Return ``(metrics, rows)``; ``rows`` has one dict per sample for the predictions file."""
    spec = cfg.prompt_spec()
    model.eval()
    if cfg.do_sample:
        torch.manual_seed(cfg.seed)    # reproducible sampling; a greedy evaluation leaves the random state alone
    prompts = [encode_prompt(tokenizer, s.text, spec, few_shot) for s in samples]

    # Longest prompts first: prompts of similar length share a batch (little
    # padding, and long texts have long answers, so a batch finishes together),
    # and an out-of-memory error shows up in the first batch instead of the last.
    order = sorted(range(len(samples)), key=lambda i: -len(prompts[i]))
    generated: list[dict | None] = [None] * len(samples)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds = 0.0
    batch_size, start = cfg.gen_batch_size, 0
    while start < len(order):
        batch = order[start : start + batch_size]
        tic = time.perf_counter()
        try:
            outputs = generate_batch(model, tokenizer, [prompts[i] for i in batch], cfg, device, precision)
        except torch.cuda.OutOfMemoryError:
            # Do not lose a trained model to an evaluation batch that is too
            # large: halve the batch and try the same samples again.
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f"[eval] out of GPU memory, retrying with gen_batch_size={batch_size}")
            continue
        if device.type == "cuda":
            torch.cuda.synchronize()   # wait for the GPU so the timing is real
        seconds += time.perf_counter() - tic
        for i, out in zip(batch, outputs):
            generated[i] = out
        start += len(batch)

    rows, golds, preds = [], [], []
    for sample, out in zip(samples, generated):
        text = decode_ids(tokenizer, out["ids"])
        pred = spec.parse(text)
        golds.append(sample.triples)
        preds.append(pred)
        rows.append({
            "sample_id": sample.sample_id,
            "category": sample.category,
            "text": sample.text,
            "gold": [list(t) for t in sample.triples],
            "output": text,
            "pred": None if pred is None else [list(t) for t in pred],
            "n_gen_tokens": out["n_tokens"],
            "hit_max": out["hit_max"],
        })

    metrics = dict(score(golds, preds, quotes="strip"))                     # ADR-004 headline numbers
    metrics["micro_f1_strict_raw"] = score(golds, preds, quotes="keep")["micro_f1"]
    bd: dict[str, dict] = {
        "by_size": breakdown(golds, preds, [size_bucket(s.n_triples) for s in samples]),
        "by_category": breakdown(golds, preds, [s.category for s in samples]),
    }
    if train_categories is not None:
        seen_cats = set(train_categories)
        bd["by_seen_unseen"] = breakdown(
            golds, preds, ["seen" if s.category in seen_cats else "unseen" for s in samples]
        )
    metrics["breakdown"] = bd
    total_tokens = sum(r["n_gen_tokens"] for r in rows)
    metrics["avg_gen_tokens"] = total_tokens / max(len(rows), 1)
    metrics["hit_max_rate"] = sum(r["hit_max"] for r in rows) / max(len(rows), 1)
    metrics["gen_tokens_per_sec"] = total_tokens / seconds if seconds > 0 else 0.0
    metrics["gen_seconds"] = seconds
    metrics["gen_batch_size"] = batch_size          # smaller than the config if memory ran out
    metrics["gen_peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    return metrics, rows


def generate_k_samples(
    model,
    tokenizer,
    samples: Sequence[Sample],
    cfg: LLMConfig,
    device: torch.device,
    precision: str,
    k: int = 8,
    temperature: float = 0.65,
    top_p: float = 0.9,
    few_shot: FewShot = (),
) -> list[list[dict]]:
    """Generate ``k`` sampled candidate outputs per sample (for test-time triple consensus).

    Returns a list of length ``len(samples)``, where entry ``i`` holds ``k`` dicts with
    keys ``output``, ``pred``, ``n_gen_tokens``, and ``hit_max``.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    spec = cfg.prompt_spec()
    model.eval()
    torch.manual_seed(cfg.seed)
    sampling_cfg = dataclasses.replace(
        cfg, do_sample=True, temperature=temperature, top_p=top_p,
    )
    prompts = [encode_prompt(tokenizer, s.text, spec, few_shot) for s in samples]
    # Flatten (sample_idx, candidate_idx) pairs sorted by prompt length descending to minimize padding.
    jobs = [(i, c) for i in range(len(samples)) for c in range(k)]
    jobs.sort(key=lambda pair: -len(prompts[pair[0]]))

    candidates: list[list[dict | None]] = [[None] * k for _ in range(len(samples))]
    batch_size, start = cfg.gen_batch_size, 0
    while start < len(jobs):
        batch = jobs[start : start + batch_size]
        try:
            outputs = generate_batch(
                model, tokenizer, [prompts[i] for i, _ in batch], sampling_cfg, device, precision
            )
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f"[sample_k] out of GPU memory, retrying with gen_batch_size={batch_size}")
            continue
        for (i, c), out in zip(batch, outputs):
            text = decode_ids(tokenizer, out["ids"])
            pred = spec.parse(text)
            candidates[i][c] = {
                "output": text,
                "pred": None if pred is None else [list(t) for t in pred],
                "n_gen_tokens": out["n_tokens"],
                "hit_max": out["hit_max"],
            }
        start += len(batch)
    return candidates  # type: ignore[return-value]


def evaluate_all(
    model, tokenizer, cfg: LLMConfig, device, precision, train: Sequence[Sample], out_dir: Path | None = None
) -> dict:
    """Run every eval set of the config; write predictions and the id lists; return flat metrics.

    ``out_dir`` defaults to the run folder; the per-epoch evaluations of
    ``eval_every_epoch`` pass a sub-folder so they do not overwrite each other.
    """
    out_dir = Path(out_dir or cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    few_shot = pick_few_shot(cfg, train)
    train_subset = val_hard_split(train)[0] if cfg.train_split == "fit" else train
    train_cats = {s.category for s in train_subset}
    flat: dict = {}
    for name in cfg.eval_sets:
        samples = pick_eval_samples(name, cfg, train)
        metrics, rows = evaluate(
            model, tokenizer, samples, cfg, device, precision, few_shot, train_categories=train_cats
        )
        with open(out_dir / f"predictions_{name}.jsonl", "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / f"eval_ids_{name}.json").write_text(
            json.dumps([s.sample_id for s in samples]), encoding="utf-8"
        )
        print(f"[eval {name}] n={metrics['n']} micro_f1={metrics['micro_f1']:.4f} "
              f"unparse={metrics['unparse_rate']:.3f} avg_tokens={metrics['avg_gen_tokens']:.1f} "
              f"tok/s={metrics['gen_tokens_per_sec']:.0f}")
        for key, value in metrics.items():
            flat[f"{name}_{key}"] = value
    return flat


# --------------------------------------------------------------------------- #
# Result line
# --------------------------------------------------------------------------- #
def describe_run(cfg: LLMConfig, model, device: torch.device, precision: str) -> dict:
    """The part of a result line that does not depend on training or evaluation."""
    import transformers

    total, trainable = count_parameters(model)
    return {
        "exp": cfg.exp,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": cfg.model,
        "method": cfg.method,
        "format": cfg.format,
        "spaces": cfg.spaces,
        "enable_thinking": cfg.enable_thinking,
        "few_shot": cfg.few_shot,
        "seed": cfg.seed,
        "n_params": total,
        "n_trainable": trainable if cfg.method != "none" else 0,
        "precision": precision,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "config": cfg.to_dict(),
    }


def append_result(cfg: LLMConfig, result: dict) -> None:
    """Append one JSON line to the shared results file and keep a copy in the run folder."""
    line = json.dumps(result, ensure_ascii=False)
    results_path = Path(cfg.results_file)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(line + "\n", encoding="utf-8")
    print(f"[result] appended to {results_path}")


def add_wall_time(result: dict, started: float) -> None:
    """Wall time of the whole run, in minutes."""
    minutes = (time.time() - started) / 60
    result["wall_minutes"] = minutes
    print(f"[time] {minutes:.1f} min wall time")


# --------------------------------------------------------------------------- #
# CLI: evaluation without training (zero-shot / few-shot / saved adapter)
# --------------------------------------------------------------------------- #
def run(cfg: LLMConfig) -> dict:
    started = time.time()
    device = get_device()
    limit_gpu_memory(cfg, device)
    train = load_samples("train")            # needed for val_hard and for few-shot examples
    eval_only = LLMConfig(**{**cfg.to_dict(), "method": "none"})   # never train or add a fresh adapter here
    model, tokenizer, precision = load_model_and_tokenizer(
        eval_only, device, tiny_corpus=[s.text for s in train[:2000]]
    )
    result = describe_run(cfg, model, device, precision)
    result.update(evaluate_all(model, tokenizer, cfg, device, precision, train))
    add_wall_time(result, started)
    append_result(cfg, result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML or JSON config file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    args = parser.parse_args(argv)
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
