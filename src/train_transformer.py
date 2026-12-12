"""Train the scratch Transformer (method 1): python -m src.train_transformer --config <yaml> [--overfit-batch].
After each epoch: val loss, then greedy decoding of val_1k scored by src.eval.metrics; keeps the best val_1k
micro F1 and stops after `patience` epochs without one. Writes logs, meta.json, best.pt to results/runs/<run>/."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import torch
import yaml

from src.data.download import sha256_of
from src.data.entity_swap import EntitySwapper
from src.data.jsonl import read_jsonl, write_jsonl
from src.eval.metrics import EVALUATOR_VERSION, corpus_scores, scorer_fingerprint
from src.tokenizer.bpe import TripleTokenizer
from src.transformer.data import Example, collate, encode_rows, make_batches
from src.transformer.loss import label_smoothed_nll
from src.transformer.model import Seq2SeqTransformer, TransformerConfig
from src.transformer.runtime import ROOT, autocast, environment, generate, git_state, now, rel, resolve, write_json
from src.transformer.schedule import noam_lr

EPOCH_FIELDS = [
    "epoch", "step", "lr", "train_loss", "train_nll", "val_loss", "val_nll", "val_ppl",
    "val1k_micro_precision", "val1k_micro_recall", "val1k_micro_f1", "val1k_macro_f1",
    "val1k_exact_set_accuracy", "val1k_unparseable_rate", "val1k_no_eos",
    "train_time_s", "eval_time_s", "elapsed_s", "peak_vram_mb", "best",
]
STEP_FIELDS = ["step", "epoch", "lr", "loss", "nll", "grad_norm", "grad_norm_max", "tokens_per_s", "elapsed_s"]


# --------------------------------------------------------------------------- config
def load_config(path: Path, overrides: list[str]) -> dict:
    """YAML config with `section.key=value` overrides (values parsed as YAML).
    Only existing keys can be overridden, so a typo fails instead of being ignored."""
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, sep, value = item.partition("=")
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.get(p) if isinstance(node, dict) else None
        if not sep or not isinstance(node, dict) or leaf not in node:
            raise SystemExit(f"--set {item!r}: expected an existing key, e.g. training.lr_scale=2.0")
        node[leaf] = yaml.safe_load(value)
    return cfg


# --------------------------------------------------------------------------- helpers
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)  # CPU and every CUDA device


def round_floats(row: dict, digits: int = 6) -> dict:
    return {k: (float(f"{v:.{digits}g}") if isinstance(v, float) else v) for k, v in row.items()}


class CsvLog:
    """CSV file flushed after every row, so a run can be inspected (and plotted) while it trains."""

    def __init__(self, path: Path, fields: list[str]):
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields, lineterminator="\n")
        self.writer.writeheader()

    def write(self, row: dict) -> None:
        self.writer.writerow(round_floats(row))
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def peak_vram_mb(device: torch.device) -> float | None:
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None


# --------------------------------------------------------------------------- model / data
def build_model(cfg: dict, tk: TripleTokenizer) -> Seq2SeqTransformer:
    return Seq2SeqTransformer(TransformerConfig(vocab_size=tk.vocab_size, pad_id=tk.pad_id, **cfg["model"]))


def build_optimizer(model: Seq2SeqTransformer, betas, eps, weight_decay, device: torch.device) -> torch.optim.Adam:
    """Adam; the learning rate is set before every step by the schedule."""
    return torch.optim.Adam(model.parameters(), lr=0.0, betas=tuple(float(b) for b in betas), eps=float(eps),
                            weight_decay=float(weight_decay), fused=device.type == "cuda")


def load_split(path: Path, tk: TripleTokenizer, dcfg: dict) -> tuple[list[dict], list[Example], dict]:
    rows = read_jsonl(path)
    examples, cut = encode_rows(rows, tk, dcfg["max_src_len"], dcfg["max_tgt_len"])
    info = {"file": rel(path), "sha256": sha256_of(path), "texts": len(rows), **cut}
    return rows, examples, info


def batch_to(batch: tuple[torch.Tensor, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(t.to(device, non_blocking=True) for t in batch)


@torch.no_grad()
def validation_loss(model: Seq2SeqTransformer, examples: list[Example], batches: list[list[int]],
                    tk: TripleTokenizer, device: torch.device, bf16: bool, smoothing: float) -> tuple[float, float]:
    """Token-weighted label-smoothed loss and plain NLL over `examples`."""
    model.eval()
    total_loss = total_nll = 0.0
    total_tokens = 0
    for idx in batches:
        src, tgt_in, tgt_out = batch_to(collate([examples[i] for i in idx], tk.pad_id, tk.bos_id, tk.eos_id), device)
        with autocast(device, bf16):
            logits = model(src, tgt_in)
        loss, nll, n = label_smoothed_nll(logits, tgt_out, tk.pad_id, smoothing)
        n = int(n)
        total_loss += loss.item() * n
        total_nll += nll.item() * n
        total_tokens += n
    return total_loss / total_tokens, total_nll / total_tokens


def save_checkpoint(path: Path, model: Seq2SeqTransformer, cfg: dict, epoch: int, step: int, metrics: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.pt")
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict(), "config": cfg,
                "epoch": epoch, "step": step, "metrics": metrics}, tmp)
    tmp.replace(path)  # never leave a half-written best.pt behind


# --------------------------------------------------------------------------- training
def train(cfg: dict, run_dir: Path, device: torch.device, command: list[str]) -> dict:
    dcfg, tcfg, dec = cfg["data"], cfg["training"], cfg["decoding"]
    bf16, eval_bf16, smoothing = bool(tcfg["bf16"]), bool(dec["bf16"]), float(tcfg["label_smoothing"])
    set_seed(cfg["seed"])

    tk_path = resolve(dcfg["tokenizer"])
    tk = TripleTokenizer.load(tk_path)
    pad, bos, eos = tk.pad_id, tk.bos_id, tk.eos_id
    train_rows, train_ex, train_info = load_split(resolve(dcfg["train"]), tk, dcfg)
    swap_rate = float(dcfg.get("entity_swap", 0.0))
    swapper = EntitySwapper(train_rows) if swap_rate > 0 else None
    swap_rng = random.Random(cfg["seed"] + 1)  # own stream, so batching draws the same numbers as without swap
    _, val_ex, val_info = load_split(resolve(dcfg["val"]), tk, dcfg)
    sub_rows, sub_ex, sub_info = load_split(resolve(dcfg["val_subset"]), tk, dcfg)
    golds = [r["triples"] for r in sub_rows]

    model = build_model(cfg, tk).to(device)
    opt = build_optimizer(model, tcfg["betas"], tcfg["eps"], tcfg["weight_decay"], device)
    d_model, warmup, scale = model.cfg.d_model, int(tcfg["warmup_steps"]), float(tcfg["lr_scale"])
    max_steps = tcfg.get("max_steps")
    val_batches = make_batches(val_ex, tcfg["max_tokens"])
    rng = random.Random(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    meta = {
        "run": run_dir.name, "status": "running", "stop_reason": None, "command": " ".join(command),
        "started": now(), "finished": None, "seed": cfg["seed"], "parameters": model.num_parameters(),
        "environment": environment(device), "git": git_state(),
        "data": {"train": train_info, "val": val_info, "val_subset": sub_info},
        "tokenizer": {"file": rel(tk_path), "sha256": sha256_of(tk_path), "vocab_size": tk.vocab_size},
        "evaluator": {"version": EVALUATOR_VERSION, "fingerprint": scorer_fingerprint()},
    }
    if swapper is not None:
        meta["entity_swap"] = {"rate": swap_rate, "renamed_per_epoch": []}
    write_json(run_dir / "meta.json", meta)
    print(f"{run_dir.name}: {meta['parameters']:,} parameters on {meta['environment'].get('gpu', device)}; "
          f"{len(train_ex)} train / {len(val_ex)} val / {len(sub_ex)} val_subset texts")
    if train_info["truncated_sources"] or train_info["truncated_targets"]:
        print(f"warning: truncated train sources/targets: {train_info['truncated_sources']}"
              f"/{train_info['truncated_targets']}")

    epochs_log = CsvLog(run_dir / "train_log.csv", EPOCH_FIELDS)
    steps_log = CsvLog(run_dir / "steps.csv", STEP_FIELDS)
    step, nonfinite, best_key, best, bad_epochs = 0, 0, None, None, 0
    train_times, eval_times = [], []
    start = time.perf_counter()
    try:
        for epoch in range(1, int(tcfg["max_epochs"]) + 1):
            model.train()
            t_epoch = time.perf_counter()
            if swapper is not None:  # fresh names every epoch: re-encode the renamed rows
                swapped = [swapper.swap(r, swap_rate, swap_rng) for r in train_rows]
                train_ex, _ = encode_rows([r for r, _ in swapped], tk, dcfg["max_src_len"], dcfg["max_tgt_len"])
                meta["entity_swap"]["renamed_per_epoch"].append(sum(n for _, n in swapped))
            batches = [collate([train_ex[i] for i in idx], pad, bos, eos)
                       for idx in make_batches(train_ex, tcfg["max_tokens"], rng)]
            meta.setdefault("batches_per_epoch", len(batches))
            ep_loss = ep_nll = 0.0
            ep_tokens = 0
            win = {"loss": 0.0, "nll": 0.0, "tokens": 0, "gnorm": 0.0, "gmax": 0.0, "steps": 0,
                   "t": time.perf_counter()}
            lr = 0.0
            for batch in batches:
                if max_steps is not None and step >= max_steps:
                    break
                step += 1
                lr = noam_lr(step, d_model, warmup, scale)
                for group in opt.param_groups:
                    group["lr"] = lr
                src, tgt_in, tgt_out = batch_to(batch, device)
                with autocast(device, bf16):
                    logits = model(src, tgt_in)
                loss, nll, n = label_smoothed_nll(logits, tgt_out, pad, smoothing)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["clip_norm"]))
                loss_v, nll_v, n_v, gnorm_v = torch.stack([loss.detach(), nll.detach(), n.float(),
                                                           grad_norm.float()]).tolist()
                if not (math.isfinite(loss_v) and math.isfinite(gnorm_v)):
                    nonfinite += 1  # skip the update; Adam's state stays clean
                    print(f"step {step}: non-finite loss/gradient ({loss_v}, {gnorm_v}), update skipped")
                    if nonfinite > int(tcfg["max_nonfinite_steps"]):
                        raise FloatingPointError(f"{nonfinite} non-finite steps")
                    continue
                opt.step()
                n_v = int(n_v)
                ep_loss += loss_v * n_v
                ep_nll += nll_v * n_v
                ep_tokens += n_v
                win["loss"] += loss_v * n_v
                win["nll"] += nll_v * n_v
                win["tokens"] += n_v
                win["gnorm"] += gnorm_v
                win["gmax"] = max(win["gmax"], gnorm_v)
                win["steps"] += 1
                if step % int(tcfg["log_every"]) == 0:
                    t = time.perf_counter()
                    steps_log.write({
                        "step": step, "epoch": epoch, "lr": lr, "loss": win["loss"] / win["tokens"],
                        "nll": win["nll"] / win["tokens"], "grad_norm": win["gnorm"] / win["steps"],
                        "grad_norm_max": win["gmax"], "tokens_per_s": round(win["tokens"] / (t - win["t"])),
                        "elapsed_s": round(t - start, 1)})
                    win = {"loss": 0.0, "nll": 0.0, "tokens": 0, "gnorm": 0.0, "gmax": 0.0, "steps": 0, "t": t}
            if not ep_tokens:  # no update this epoch (max_steps = 0, or every step was skipped)
                meta["stop_reason"] = "no_update"
                break
            train_time = time.perf_counter() - t_epoch

            t_eval = time.perf_counter()
            val_loss, val_nll = validation_loss(model, val_ex, val_batches, tk, device, eval_bf16, smoothing)
            outputs, no_eos = generate(model, sub_ex, tk, device, eval_bf16, dec["max_len"], dec["batch_size"])
            scores = corpus_scores(outputs, golds)
            eval_time = time.perf_counter() - t_eval
            train_times.append(train_time)
            eval_times.append(eval_time)

            key = (scores["micro_f1"], -val_nll)
            improved = best_key is None or key > best_key
            row = {
                "epoch": epoch, "step": step, "lr": lr, "train_loss": ep_loss / ep_tokens,
                "train_nll": ep_nll / ep_tokens, "val_loss": val_loss, "val_nll": val_nll,
                "val_ppl": math.exp(val_nll),
                **{f"val1k_{k}": scores[k] for k in ("micro_precision", "micro_recall", "micro_f1", "macro_f1",
                                                     "exact_set_accuracy", "unparseable_rate")},
                "val1k_no_eos": no_eos, "train_time_s": round(train_time, 1), "eval_time_s": round(eval_time, 1),
                "elapsed_s": round(time.perf_counter() - start, 1), "peak_vram_mb": peak_vram_mb(device),
                "best": int(improved),
            }
            if improved:
                best_key, bad_epochs = key, 0
                best = {"epoch": epoch, "step": step, "val_nll": round(val_nll, 4),
                        **{f"val1k_{k}": v for k, v in scores.items()}, "val1k_no_eos": no_eos}
                save_checkpoint(run_dir / "best.pt", model, cfg, epoch, step, best)
                write_jsonl(run_dir / "val_1k.best.jsonl",
                            [{"id": r["id"], "raw_output": o} for r, o in zip(sub_rows, outputs)])
            else:
                bad_epochs += 1
            epochs_log.write(row)
            print(f"epoch {epoch:3d} | step {step:6d} | lr {lr:.2e} | train {row['train_loss']:.3f} "
                  f"| val nll {val_nll:.3f} | val_1k F1 {scores['micro_f1']:.4f} (P {scores['micro_precision']:.3f} "
                  f"R {scores['micro_recall']:.3f}) exact {scores['exact_set_accuracy']:.3f} "
                  f"unparseable {scores['unparseable_rate']:.3f} no-eos {no_eos} "
                  f"| {train_time:.0f}s + {eval_time:.0f}s{' *' if improved else ''}", flush=True)

            if max_steps is not None and step >= max_steps:
                meta["stop_reason"] = "max_steps"
                break
            if bad_epochs >= int(tcfg["patience"]):
                meta["stop_reason"] = "early_stopping"
                break
        else:
            meta["stop_reason"] = "max_epochs"
        meta["status"] = "finished"
    except FloatingPointError as e:
        meta.update(status="diverged", stop_reason=str(e))
        raise
    except BaseException as e:  # KeyboardInterrupt included: keep what is known about the run
        meta.update(status="failed", stop_reason=f"{type(e).__name__}: {e}")
        raise
    finally:
        epochs_log.close()
        steps_log.close()
        meta.update({
            "finished": now(), "epochs": len(train_times), "steps": step, "nonfinite_steps": nonfinite,
            "best": best,
            "time": {"total_s": round(time.perf_counter() - start, 1),
                     "mean_train_epoch_s": round(sum(train_times) / len(train_times), 1) if train_times else None,
                     "mean_eval_s": round(sum(eval_times) / len(eval_times), 1) if eval_times else None},
            "peak_vram_mb": peak_vram_mb(device),
            "peak_vram_reserved_mb": (round(torch.cuda.max_memory_reserved(device) / 2**20, 1)
                                      if device.type == "cuda" else None),
        })
        write_json(run_dir / "meta.json", meta)
    return meta


# --------------------------------------------------------------------------- overfit check
def overfit_batch(cfg: dict, run_dir: Path, device: torch.device) -> dict:
    """Sanity check: train on one fixed batch until it is memorised. Passes when greedy
    decoding (eval mode) reproduces every target exactly. Label smoothing is off here,
    so the loss can approach 0; dropout stays as configured."""
    dcfg, tcfg, ocfg, dec = cfg["data"], cfg["training"], cfg["overfit"], cfg["decoding"]
    bf16 = bool(tcfg["bf16"])
    set_seed(cfg["seed"])
    tk = TripleTokenizer.load(resolve(dcfg["tokenizer"]))
    rows = read_jsonl(resolve(dcfg["train"]))[: int(ocfg["n_examples"])]
    examples, _ = encode_rows(rows, tk, dcfg["max_src_len"], dcfg["max_tgt_len"])
    src, tgt_in, tgt_out = batch_to(collate(examples, tk.pad_id, tk.bos_id, tk.eos_id), device)
    model = build_model(cfg, tk).to(device)
    opt = build_optimizer(model, tcfg["betas"], tcfg["eps"], tcfg["weight_decay"], device)
    steps, lr_max, warmup = int(ocfg["steps"]), float(ocfg["lr"]), int(ocfg["warmup_steps"])
    curve = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        for group in opt.param_groups:
            group["lr"] = lr_max * min(1.0, step / warmup)
        with autocast(device, bf16):
            logits = model(src, tgt_in)
        loss, _, _ = label_smoothed_nll(logits, tgt_out, tk.pad_id)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["clip_norm"]))
        opt.step()
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append({"step": step, "train_nll": round(loss.item(), 4)})
            print(f"step {step:4d} | train nll {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad(), autocast(device, bool(dec["bf16"])):
        eval_nll = label_smoothed_nll(model(src, tgt_in), tgt_out, tk.pad_id)[1].item()
    outputs, no_eos = generate(model, examples, tk, device, bool(dec["bf16"]), dec["max_len"], dec["batch_size"])
    scores = corpus_scores(outputs, [r["triples"] for r in rows])
    exact_strings = sum(o == r["target"] for o, r in zip(outputs, rows))
    result = {
        "passed": exact_strings == len(rows), "n_examples": len(rows), "steps": steps, "lr": lr_max,
        "eval_nll": round(eval_nll, 5), "exact_string_matches": exact_strings, "no_eos": no_eos,
        "micro_f1": scores["micro_f1"], "exact_set_accuracy": scores["exact_set_accuracy"],
        "time_s": round(time.perf_counter() - start, 1), "parameters": model.num_parameters(),
        "environment": environment(device), "date": now(), "curve": curve,
        "failures": [{"id": r["id"], "target": r["target"], "output": o}
                     for o, r in zip(outputs, rows) if o != r["target"]][:5],
    }
    write_json(run_dir / "overfit.json", result)
    print(f"overfit check {'PASSED' if result['passed'] else 'FAILED'}: {exact_strings}/{len(rows)} targets "
          f"reproduced exactly, eval NLL {eval_nll:.4f}, {result['time_s']}s")
    return result


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the scratch Transformer (method 1).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-name", help="results/runs/<run-name> (default: config file name)")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--max-steps", type=int, help="stop after this many optimiser steps")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. --set model.dropout=0.3 training.lr_scale=2")
    ap.add_argument("--overfit-batch", action="store_true", help="only run the one-batch memorisation check")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run with the same name")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.seed is not None:
        cfg["seed"] = args.seed
    device = torch.device(args.device)
    name = args.run_name or args.config.stem + ("-overfit" if args.overfit_batch else "")
    run_dir = ROOT / "results" / "runs" / name
    marker = run_dir / ("overfit.json" if args.overfit_batch else "train_log.csv")
    if marker.exists() and not args.overwrite:
        ap.error(f"{rel(run_dir)} already holds a run; choose another --run-name or pass --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.overfit_batch:
        return 0 if overfit_batch(cfg, run_dir, device)["passed"] else 1
    with (run_dir / "config.yaml").open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    meta = train(cfg, run_dir, device, ["python", "-m", "src.train_transformer", *(argv or sys.argv[1:])])
    best = meta["best"] or {}
    print(f"done ({meta['stop_reason']}): best epoch {best.get('epoch')} with val_1k micro F1 "
          f"{best.get('val1k_micro_f1')}; {meta['time']['total_s']}s, peak VRAM {meta['peak_vram_mb']} MB; "
          f"outputs in {rel(run_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
