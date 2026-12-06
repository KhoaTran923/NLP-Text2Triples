"""Supervised fine-tuning (SFT) of a pretrained LLM on text -> triples.

    python -m kgt.llm.sft --config configs/llm/a2_qwen3_1.7b_full.yaml
    python -m kgt.llm.sft --config configs/llm/smoke_tiny.yaml          # CPU, seconds

One run = load model -> tokenize -> train -> generate on the eval sets -> score
-> append one JSON line to the results file. With ``eval_every_epoch`` the eval
sets are scored after every epoch and the epoch that is best on the first eval
set (val) is the one reported and saved.

The training loop is written by hand (``train`` below) instead of using the
HuggingFace ``Trainer``: every step is visible and explainable, the wall-time
budget (``max_minutes``) is a plain ``if``, and nothing depends on ``Trainer``
argument names that change between transformers releases.

The key idea of SFT for a decoder-only model: the model reads
``prompt + answer`` as one sequence, but the loss is computed **only on the
answer tokens**. Prompt positions get the label ``-100``, which cross-entropy
ignores. Otherwise the model would also be trained to reproduce the instruction
and the input text, which wastes capacity on something it never has to generate.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Callable, Sequence

import torch

from kgt.data import Sample, load_samples, val_hard_split

from .config import LLMConfig, load_config
from .format import PromptSpec, decode_ids, encode_prompt
from .generate import add_wall_time, append_result, describe_run, evaluate_all, pad_batch
from .modeling import (
    autocast,
    get_device,
    is_seq2seq,
    limit_gpu_memory,
    load_model_and_tokenizer,
    make_grad_scaler,
    make_optimizer,
)

IGNORE = -100   # label value that torch's cross-entropy skips


# --------------------------------------------------------------------------- #
# Tokenization: one (text, triples) pair -> input_ids + labels
# --------------------------------------------------------------------------- #
def build_example(tokenizer, text: str, triples, spec: PromptSpec, seq2seq: bool) -> dict[str, list[int]]:
    """Turn one training pair into token ids and labels.

    Decoder-only (Qwen)::

        input_ids = [ prompt tokens ........ ][ answer tokens ][EOS]
        labels    = [ -100 -100 ... -100     ][ answer tokens ][EOS]

    The prompt and the answer are tokenized separately and concatenated, so the
    boundary is exact and the prompt ids are identical to what generation sees.
    The EOS token is part of the labels: that is how the model learns to stop.

    Encoder-decoder (T5): the prompt is the encoder input and the answer is the
    decoder target, so every label is an answer token by construction.
    """
    prompt_ids = encode_prompt(tokenizer, text, spec)
    answer = spec.answer(triples)
    if seq2seq:
        target_ids = tokenizer(answer, add_special_tokens=True).input_ids
        if not target_ids or target_ids[-1] != tokenizer.eos_token_id:
            target_ids = target_ids + [tokenizer.eos_token_id]
        return {"input_ids": prompt_ids, "labels": target_ids}
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [IGNORE] * len(prompt_ids) + answer_ids,
    }


def _too_long(example: dict[str, list[int]], max_length: int) -> bool:
    return max(len(example["input_ids"]), len(example["labels"])) > max_length


def build_examples(
    tokenizer, samples: Sequence[Sample], spec: PromptSpec, seq2seq: bool, max_length: int
) -> tuple[list[Sample], list[dict[str, list[int]]], int]:
    """Tokenize all samples; drop (never truncate) the ones longer than ``max_length``.

    Returns ``(kept samples, their examples, number dropped)``. Cutting an answer
    would teach the model to stop early, and cutting a prompt would remove the
    part of the template the answer has to follow.
    """
    kept, examples, dropped = [], [], 0
    for sample in samples:
        example = build_example(tokenizer, sample.text, sample.triples, spec, seq2seq)
        if _too_long(example, max_length):
            dropped += 1
        else:
            kept.append(sample)
            examples.append(example)
    return kept, examples, dropped


def entity_swap_epochs(
    tokenizer, samples: Sequence[Sample], base_examples: Sequence[dict[str, list[int]]], spec: PromptSpec,
    seq2seq: bool, max_length: int, rate: float, seed: int,
) -> tuple[Callable[[int], list[dict[str, list[int]]]], dict]:
    """Entity-swap augmentation for SFT (see :mod:`kgt.augment`).

    Returns ``examples_for_epoch(epoch)``, which gives a *fresh* random renaming of
    the training pairs every time it is called, and a dict of counters.

    * ``samples`` and ``base_examples`` are the pairs that fit ``max_length`` in
      their original form (aligned lists). Every epoch therefore has exactly the
      same number of examples, so the number of optimizer steps and the learning
      rate schedule do not change.
    * A renamed pair that no longer fits ``max_length`` (made-up names can take
      more tokens) falls back to its original form.
    * The pool of word pieces for new names comes from ``samples`` only (the
      training split), so nothing from val/val_hard/test is used.
    """
    from kgt.augment import EntitySwapper

    swapper = EntitySwapper(samples, seed=seed)
    stats = {"entity_swap_rate": rate, "epochs": 0, "renamed": 0, "fallback_too_long": 0, "pairs": len(samples)}

    def examples_for_epoch(epoch: int) -> list[dict[str, list[int]]]:
        out, renamed, fallback = [], 0, 0
        for sample, base in zip(samples, base_examples):
            swapped = swapper.swap(sample, rate)
            if swapped is sample:                      # nothing renamed in this pair
                out.append(base)
                continue
            example = build_example(tokenizer, swapped.text, swapped.triples, spec, seq2seq)
            if _too_long(example, max_length):
                fallback += 1
                out.append(base)
            else:
                renamed += 1
                out.append(example)
        stats["epochs"] += 1
        stats["renamed"] += renamed
        stats["fallback_too_long"] += fallback
        print(f"[swap] epoch {epoch}: renamed entities in {renamed}/{len(samples)} pairs "
              f"({fallback} too long after renaming, kept original)")
        return out

    return examples_for_epoch, stats


def check_answers_survive_tokenizer(tokenizer, samples: Sequence[Sample], spec: PromptSpec, limit: int = 200) -> float:
    """Share of answers that come back unchanged (as triple sets) after encode -> decode -> parse.

    Catches a format the tokenizer cannot write, before any training: T5 has no
    newline, ``{``, ``}`` or ``<`` in its vocabulary, so the default gem format
    (one triple per line), JSON and the REBEL markers do not survive it.
    """
    from kgt.eval import normalize_set

    # Evenly spaced over the whole set: the data is ordered by category, so the
    # first rows alone (one category) say little about the rest.
    subset = list(samples[:: max(1, len(samples) // limit)][:limit])
    ok = 0
    for sample in subset:
        ids = tokenizer(spec.answer(sample.triples), add_special_tokens=False).input_ids
        parsed = spec.parse(decode_ids(tokenizer, ids))
        ok += parsed is not None and normalize_set(parsed) == normalize_set(sample.triples)
    return ok / max(len(subset), 1)


def collate(batch: Sequence[dict[str, list[int]]], pad_id: int, seq2seq: bool) -> dict[str, torch.Tensor]:
    """Pad a list of examples to one tensor batch (right padding; padded labels are ignored)."""
    input_ids, attention_mask = pad_batch([ex["input_ids"] for ex in batch], pad_id, "right")
    labels, _ = pad_batch([ex["labels"] for ex in batch], IGNORE, "right")
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def make_batches(
    lengths: Sequence[int], batch_size: int, rng: random.Random, bucket: bool = True, longest_first: bool = False
) -> list[list[int]]:
    """Split the example indices ``0..n-1`` into the batches of one epoch.

    A batch is padded to its longest example, so mixing short and long examples
    wastes computation on padding. With ``bucket`` the shuffled examples are cut
    into chunks of 50 batches, each chunk is sorted by length and then cut into
    batches, and finally the batches are shuffled: every batch holds examples
    of similar length, yet the order still changes from epoch to epoch.

    ``longest_first`` moves the most expensive batch to the front, so that a
    batch size that does not fit in GPU memory fails at step 1, not after an hour.
    """
    order = list(range(len(lengths)))
    rng.shuffle(order)
    if bucket:
        chunk = batch_size * 50
        order = [
            i
            for start in range(0, len(order), chunk)
            for i in sorted(order[start : start + chunk], key=lambda i: lengths[i])
        ]
    batches = [order[start : start + batch_size] for start in range(0, len(order), batch_size)]
    if bucket:
        rng.shuffle(batches)
    if longest_first and batches:
        biggest = max(range(len(batches)), key=lambda b: len(batches[b]) * max(lengths[i] for i in batches[b]))
        batches.insert(0, batches.pop(biggest))
    return batches


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up from 0 to 1, then linear decay back to 0 at ``total_steps``."""
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    return max(0.0, (total_steps - step) / max(total_steps - warmup_steps, 1))


def train(
    model, tokenizer, examples: Sequence[dict[str, list[int]]], cfg: LLMConfig,
    device: torch.device, precision: str, log_path: Path | None = None,
    on_epoch_end: Callable[[int], None] | None = None,
    examples_for_epoch: Callable[[int], Sequence[dict[str, list[int]]]] | None = None,
) -> dict:
    """Fine-tune ``model`` in place and return training statistics.

    ``on_epoch_end(epoch)`` is called after every epoch (1-based; also after an
    epoch cut short by ``max_minutes``). The time it takes, typically an
    evaluation, does not count towards ``max_minutes`` or ``train_minutes``.

    ``examples_for_epoch(epoch)`` (1-based), if given, replaces ``examples`` at
    the start of every epoch (entity-swap augmentation, see
    :func:`entity_swap_epochs`). It must return as many examples as ``examples``
    so the step count and the learning-rate schedule stay the same. The time it
    takes (re-tokenization) is not counted as training time either.
    """
    seq2seq = is_seq2seq(model)
    params = [p for p in model.parameters() if p.requires_grad]      # LoRA: only the adapters
    optimizer = make_optimizer(params, cfg, device)

    # Length of an example as the model sees it (T5: encoder input + decoder target).
    lengths = [len(ex["input_ids"]) + (len(ex["labels"]) if seq2seq else 0) for ex in examples]
    batches_per_epoch = math.ceil(len(examples) / cfg.batch_size)
    total_steps = math.ceil(batches_per_epoch / cfg.grad_accum) * cfg.epochs   # optimizer steps
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))
    # fp16 needs loss scaling so that small gradients do not underflow; bf16 and fp32 do not.
    scaler = make_grad_scaler(device, precision)

    rng = random.Random(cfg.seed)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    step, tokens_seen, recent_losses, last_loss, stopped_early = 0, 0, [], float("nan"), False
    peak_vram = 0.0
    log_file = open(log_path, "w", encoding="utf-8") if log_path else None

    for epoch in range(cfg.epochs):
        if examples_for_epoch is not None:
            paused = time.time()
            fresh = list(examples_for_epoch(epoch + 1))
            if len(fresh) != len(examples):
                raise ValueError(f"examples_for_epoch returned {len(fresh)} examples, expected {len(examples)}")
            examples = fresh
            lengths = [len(ex["input_ids"]) + (len(ex["labels"]) if seq2seq else 0) for ex in examples]
            start += time.time() - paused  # re-tokenizing is not training time
        batches = make_batches(lengths, cfg.batch_size, rng, longest_first=(epoch == 0))
        optimizer.zero_grad(set_to_none=True)
        for b, indices in enumerate(batches):
            rows = [examples[i] for i in indices]
            batch = {k: v.to(device) for k, v in collate(rows, tokenizer.pad_token_id, seq2seq).items()}

            # Forward: the model shifts the labels itself and returns the mean
            # cross-entropy over the positions whose label is not -100.
            # use_cache=False: the key/value cache only helps generation.
            with autocast(device, precision):
                loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"loss is {loss.item()} at step {step} (precision={precision}); "
                    "try precision=fp32 or a lower lr"
                )
            # Backward: with gradient accumulation the gradients of several
            # batches are summed, so each one is divided by the number of batches.
            scaler.scale(loss / cfg.grad_accum).backward()
            tokens_seen += int(batch["attention_mask"].sum())
            recent_losses.append(loss.item())

            last_batch = b == batches_per_epoch - 1
            if (b + 1) % cfg.grad_accum == 0 or last_batch:
                scaler.unscale_(optimizer)                                    # clip real gradient values
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % cfg.log_every == 0 or step == total_steps:
                    minutes = (time.time() - start) / 60
                    last_loss = sum(recent_losses) / len(recent_losses)
                    recent_losses = []
                    eta = minutes / step * (total_steps - step)
                    print(f"[train] step {step}/{total_steps} epoch {epoch + 1} loss {last_loss:.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} {minutes:.1f} min, about {eta:.1f} min left")
                    if log_file:
                        record = {"step": step, "loss": last_loss, "lr": scheduler.get_last_lr()[0], "minutes": minutes}
                        log_file.write(json.dumps(record) + "\n")
                        log_file.flush()

            if (time.time() - start) / 60 > cfg.max_minutes:
                stopped_early = True
                break
        if stopped_early:
            print(f"[train] stopped by max_minutes={cfg.max_minutes} at step {step}/{total_steps}")
        if device.type == "cuda":          # read the peak before an evaluation resets the counter
            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 2**30)
        if on_epoch_end is not None:
            paused = time.time()
            on_epoch_end(epoch + 1)        # usually an evaluation, which puts the model in eval mode
            model.train()
            start += time.time() - paused  # the clock only runs while training
        if stopped_early:
            break

    if log_file:
        log_file.close()
    if recent_losses:                      # steps after the last log line
        last_loss = sum(recent_losses) / len(recent_losses)
    seconds = time.time() - start
    return {
        "train_minutes": seconds / 60,
        "train_steps": step,
        "train_total_steps": total_steps,
        "train_stopped_early": stopped_early,
        "train_loss_last": last_loss,
        "train_tokens_per_sec": tokens_seen / seconds if seconds > 0 else 0.0,
        "train_peak_vram_gb": peak_vram,
    }


# --------------------------------------------------------------------------- #
# One experiment
# --------------------------------------------------------------------------- #
def pick_train_samples(cfg: LLMConfig, train_all: Sequence[Sample]) -> list[Sample]:
    """``fit`` (train minus the val-hard categories) or the full train split, optionally subsampled."""
    samples = val_hard_split(train_all)[0] if cfg.train_split == "fit" else list(train_all)
    if cfg.max_train_samples and cfg.max_train_samples < len(samples):
        samples = random.Random(cfg.seed).sample(samples, cfg.max_train_samples)
    return samples


def save_model(model, tokenizer, cfg: LLMConfig, out_dir: Path) -> Path:
    """LoRA: only the adapter (tens of MB). Full fine-tuning: the whole model (several GB)."""
    target = out_dir / ("adapter" if cfg.method == "lora" else "model")
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    print(f"[save] {target}")
    return target


def run(cfg: LLMConfig) -> dict:
    if cfg.method == "none":
        raise ValueError("method='none' means no training: use python -m kgt.llm.generate")
    if cfg.few_shot:
        # Training prompts carry no solved examples; evaluating with some would
        # ask the model in a way it was never trained on.
        raise ValueError("few_shot is only for evaluation without training (python -m kgt.llm.generate)")
    started = time.time()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = get_device()
    limit_gpu_memory(cfg, device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: never train on the categories held out for val-hard ---------
    train_all = load_samples("train")
    train_samples = pick_train_samples(cfg, train_all)

    # ---- model --------------------------------------------------------------
    model, tokenizer, precision = load_model_and_tokenizer(
        cfg, device, tiny_corpus=[s.text for s in train_all[:2000]]
    )
    seq2seq = is_seq2seq(model)
    spec = cfg.prompt_spec()
    result = describe_run(cfg, model, device, precision)
    print(f"[model] {cfg.model} method={cfg.method} params={result['n_params']:,} "
          f"trainable={result['n_trainable']:,} precision={precision} device={result['gpu']}")

    # ---- tokenize -----------------------------------------------------------
    survive = check_answers_survive_tokenizer(tokenizer, train_samples, spec)
    # A wrong format gives ~0% (e.g. newlines with T5). Flan-T5 with sep=' || ' loses ~5% of the
    # answers to characters missing from its vocabulary (a known ceiling, measured on the full train
    # split; ~89% on a 64-sample smoke subset), so the guard sits far below that.
    if survive < 0.5:
        raise ValueError(
            f"only {survive:.0%} of the answers survive this tokenizer in format={cfg.format!r} "
            f"sep={cfg.sep!r}; for T5 use format=gem with sep=' || '"
        )
    kept, examples, dropped = build_examples(tokenizer, train_samples, spec, seq2seq, cfg.max_length)
    print(f"[data] train_split={cfg.train_split} examples={len(examples)} dropped_too_long={dropped} "
          f"answers_surviving_tokenizer={survive:.1%}")
    result.update(train_split=cfg.train_split, n_train=len(examples), n_dropped_too_long=dropped,
                  answers_surviving_tokenizer=survive, entity_swap_rate=cfg.entity_swap_rate)

    # ---- optional entity-swap augmentation (fresh renaming every epoch) -------
    examples_for_epoch, swap_stats = None, None
    if cfg.entity_swap_rate > 0:
        examples_for_epoch, swap_stats = entity_swap_epochs(
            tokenizer, kept, examples, spec, seq2seq, cfg.max_length, cfg.entity_swap_rate, cfg.seed
        )

    # ---- train (+ evaluate) ---------------------------------------------------
    log_path = out_dir / "train_log.jsonl"
    if not cfg.eval_every_epoch:
        # Short runs: train, then score the final weights once.
        result.update(train(model, tokenizer, examples, cfg, device, precision, log_path,
                            examples_for_epoch=examples_for_epoch))
        if cfg.save_model:
            save_model(model, tokenizer, cfg, out_dir)
        result.update(evaluate_all(model, tokenizer, cfg, device, precision, train_all))
    else:
        # Main runs: score after every epoch and keep the epoch that is best on
        # the first eval set (val). Later epochs can overfit, so the last epoch
        # is not automatically the best one. The test split plays no role here.
        select_key = f"{cfg.eval_sets[0]}_micro_f1"
        history: list[dict] = []
        best: dict = {}

        def on_epoch_end(epoch: int) -> None:
            metrics = evaluate_all(model, tokenizer, cfg, device, precision, train_all, out_dir / f"epoch_{epoch}")
            history.append({"epoch": epoch, **{k: v for k, v in metrics.items()
                                               if k.endswith(("micro_f1", "unparse_rate", "exact_set_acc"))}})
            if not best or metrics[select_key] > best["metrics"][select_key]:
                best.update(epoch=epoch, metrics=metrics)
                if cfg.save_model:
                    save_model(model, tokenizer, cfg, out_dir)      # overwrites the previous best
            print(f"[select] epoch {epoch}: {select_key}={metrics[select_key]:.4f} "
                  f"(best so far: epoch {best['epoch']}, {best['metrics'][select_key]:.4f})")

        result.update(train(model, tokenizer, examples, cfg, device, precision, log_path, on_epoch_end,
                            examples_for_epoch=examples_for_epoch))
        result.update(best["metrics"])
        result.update(best_epoch=best["epoch"], selected_on=select_key, epoch_history=history)
        for path in (out_dir / f"epoch_{best['epoch']}").iterdir():   # predictions of the reported epoch
            shutil.copy(path, out_dir / path.name)
    if swap_stats is not None:
        result["swap_stats"] = swap_stats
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
