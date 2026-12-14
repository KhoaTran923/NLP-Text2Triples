"""CLI and offline evaluator for single-model Test-Time Triple Consensus (Vote + Set-MBR).

Two modes are supported:

1. **Inference mode (GPU or CPU ``tiny:causal``):** loads the base model + optional LoRA
   adapter once, evaluates greedy decoding via ``kgt.llm.generate.evaluate``, draws
   ``K = max(k, *ks)`` sampled candidates once via ``kgt.llm.generate.generate_k_samples``,
   saves raw candidates to ``samples_k{K}_{split}.jsonl``, and scores consensus vote
   (sweeping ``tau``) and Set-MBR against greedy with paired bootstrap 95% CIs::

       python -m kgt.llm.eval_consensus \\
           --config configs/llm/a2_qwen3_4b_lora.yaml \\
           --set adapter=outputs/a2_qwen3_4b_lora/adapter eval_samples=1000 \\
           --splits val val_hard --k 16 --ks 8 16 \\
           --temperature 0.65 --top-p 0.9 \\
           --taus 0.25 0.375 0.5 0.625 0.75 --bootstrap 2000 \\
           --out outputs/consensus_fit

2. **Offline re-score mode (0 GPU, pure Python):** re-scores a saved
   ``samples_k{K}_{split}.jsonl`` file across any ``ks``, ``taus``, Set-MBR, and paired
   bootstrap without importing ``torch``::

       python -m kgt.llm.eval_consensus \\
           --from-samples outputs/consensus_fit/samples_k16_val.jsonl \\
           --ks 8 16 --taus 0.25 0.375 0.5 0.625 0.75 --bootstrap 2000 \\
           --out outputs/consensus_fit_rescore

All metrics and paired bootstrap intervals are delegated directly to ``kgt.eval`` (ADR-004),
and all consensus voting / Set-MBR decoding goes through ``kgt.consensus``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from kgt.consensus import consensus_vote, mbr_set_f1, tune_tau_on_val
from kgt.eval import breakdown, paired_bootstrap, score, size_bucket

from .config import LLMConfig, load_config

DEFAULT_KS: tuple[int, ...] = (8, 16)
DEFAULT_TAUS: tuple[float, ...] = (0.25, 0.375, 0.5, 0.625, 0.75)
DEFAULT_TEMPERATURE: float = 0.65
DEFAULT_TOP_P: float = 0.9
DEFAULT_BOOTSTRAP: int = 2000
ALLOWED_SPLITS: tuple[str, ...] = ("val", "val_hard", "test")

_SAMPLES_RE = re.compile(r"^samples_k\d+_(.+)$")


# --------------------------------------------------------------------------- #
# Validation & record helpers (pure Python, no torch)
# --------------------------------------------------------------------------- #
def validate_splits(
    splits: Sequence[str],
    allow_test: bool,
    train_split: str | None = None,
) -> list[str]:
    """Validate evaluation split names and enforce protocol guardrails.

    * ``"test"`` is refused unless ``allow_test`` is explicitly ``True``.
    * ``"val_hard"`` is refused when ``train_split == "full"`` (leakage guard).
    """
    clean: list[str] = []
    for name in splits:
        if name not in ALLOWED_SPLITS:
            raise ValueError(f"unknown eval split {name!r}; expected one of {ALLOWED_SPLITS}")
        if name == "test" and not allow_test:
            raise ValueError("test split refused: allow_test is false")
        if name == "val_hard" and train_split == "full":
            raise ValueError("val_hard needs train_split='fit' (training on full train leaks it)")
        if name not in clean:
            clean.append(name)
    if not clean:
        raise ValueError("splits must be non-empty")
    return clean


def check_test_taus(splits: Sequence[str], taus: Sequence[float]) -> None:
    """Refuse a tau sweep on ``test``: the threshold must be fixed beforehand on validation.

    With several taus the summary reports the best one (``best_tau``), which would select
    tau on the test split itself.
    """
    if "test" in splits and len({float(t) for t in taus}) != 1:
        raise ValueError(f"test split needs exactly one pre-registered tau, got {list(taus)}")


def infer_split_name(samples_path: str | Path) -> str:
    """Infer split label from ``samples_k16_val_hard.jsonl`` -> ``'val_hard'``."""
    stem = Path(samples_path).stem
    match = _SAMPLES_RE.match(stem)
    return match.group(1) if match else stem


def _normalize_ks(ks: Sequence[int]) -> list[int]:
    if not ks:
        raise ValueError("ks must be non-empty")
    clean: list[int] = []
    for k in ks:
        ki = int(k)
        if ki < 1:
            raise ValueError(f"each k in ks must be at least 1, got {k}")
        if ki not in clean:
            clean.append(ki)
    return sorted(clean)


def _extract_pred(raw: Any) -> list[list[str]] | None:
    """A triple list, ``None`` (unparsable) or a ``generate_k_samples`` dict -> triple list or ``None``."""
    if isinstance(raw, dict):
        raw = raw.get("pred")
    return None if raw is None else [list(t) for t in raw]


def _record_id(rec: dict[str, Any], index: int) -> str:
    for key in ("id", "sample_id"):
        if rec.get(key) is not None:
            return str(rec[key])
    return f"sample-{index}"


def load_sample_records(path: str | Path) -> list[dict[str, Any]]:
    """Load saved ``samples_k{K}_{split}.jsonl`` records."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write a sequence of dicts as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Scoring & paired bootstrap (strictly via kgt.eval + kgt.consensus)
# --------------------------------------------------------------------------- #
def _score_with_breakdown(
    golds: Sequence[Iterable[Sequence[str]]],
    preds: Sequence[Iterable[Sequence[str]] | None],
    categories: Sequence[str],
    train_categories: Sequence[str] | set[str] | None = None,
    quotes: str = "strip",
) -> dict[str, Any]:
    """Compute corpus metrics and breakdowns (by size, category, seen/unseen) via ``kgt.eval``."""
    metrics: dict[str, Any] = dict(score(golds, preds, quotes=quotes))
    metrics["micro_f1_strict_raw"] = score(golds, preds, quotes="keep")["micro_f1"]
    bd: dict[str, Any] = {
        "by_size": breakdown(golds, preds, [size_bucket(len(list(g))) for g in golds], quotes=quotes),
        "by_category": breakdown(golds, preds, categories, quotes=quotes),
    }
    if train_categories is not None:
        seen_cats = set(train_categories)
        bd["by_seen_unseen"] = breakdown(
            golds, preds, ["seen" if c in seen_cats else "unseen" for c in categories], quotes=quotes
        )
    metrics["breakdown"] = bd
    return metrics


def paired_bootstrap_vs_greedy(
    golds: Sequence[Iterable[Sequence[str]]],
    preds_sys: Sequence[Iterable[Sequence[str]] | None],
    preds_greedy: Sequence[Iterable[Sequence[str]] | None],
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    quotes: str = "strip",
) -> dict[str, Any]:
    """Paired bootstrap CI for ``preds_sys - preds_greedy`` using ``kgt.eval.paired_bootstrap``."""
    if n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be non-negative, got {n_bootstrap}")
    if n_bootstrap == 0:
        f1_sys = score(golds, preds_sys, quotes=quotes)["micro_f1"]
        f1_base = score(golds, preds_greedy, quotes=quotes)["micro_f1"]
        delta = float(f1_sys - f1_base)
        return {
            "delta_f1": delta,
            "ci95_low": delta,
            "ci95_high": delta,
            "p_better": 1.0 if delta > 0.0 else 0.0,
            "tie_rate": 1.0 if delta == 0.0 else 0.0,
            "n": len(golds),
            "n_boot": 0,
        }

    boot = paired_bootstrap(
        golds, preds_sys, preds_greedy, n_boot=n_bootstrap, seed=seed, quotes=quotes
    )
    return {
        "delta_f1": float(boot["delta_micro_f1"]),
        "ci95_low": float(boot["ci95_low"]),
        "ci95_high": float(boot["ci95_high"]),
        "p_better": float(boot["win_rate_a"]),
        "tie_rate": float(boot["tie_rate"]),
        "n": int(boot["n"]),
        "n_boot": int(boot["n_boot"]),
    }


def evaluate_consensus_records(
    records: Sequence[dict[str, Any]],
    ks: Sequence[int] = DEFAULT_KS,
    taus: Sequence[float] = DEFAULT_TAUS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    train_categories: Sequence[str] | set[str] | None = None,
    quotes: str = "strip",
    return_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Evaluate greedy baseline, consensus vote (sweeping ``taus``), and Set-MBR on ``records``.

    Parameters
    ----------
    records:
        Sequence of dicts, each containing ``gold``, ``greedy_pred``, ``candidates``
        (a list of candidate triple lists or ``None``), and optionally ``id`` / ``category`` / ``text``.
    ks:
        Candidate prefix sizes to evaluate (e.g. ``(8, 16)``). Each record's ``candidates``
        is sliced as ``candidates[:k]``.
    taus:
        Vote thresholds passed to ``kgt.consensus.tune_tau_on_val``.
    n_bootstrap:
        Number of paired bootstrap resamples (with ``random.Random(seed)`` via ``kgt.eval``).
    seed:
        Random seed for paired bootstrap.
    train_categories:
        Optional set/sequence of training categories to enable ``by_seen_unseen`` breakdown.
    quotes:
        Quote normalization policy forwarded to ``kgt.eval`` and ``kgt.consensus``.
    return_predictions:
        If ``True``, return ``(summary, preds_by_k)`` where ``preds_by_k[k]`` holds
        ``{"best_tau": ..., "vote": [...], "mbr": [...]}``.
    """
    if not records:
        raise ValueError("records must be non-empty")
    ks_clean = _normalize_ks(ks)
    taus_clean = [float(t) for t in taus]
    if not taus_clean:
        raise ValueError("taus must be non-empty")

    golds = [rec["gold"] for rec in records]
    categories = [str(rec.get("category", "unknown")) for rec in records]
    greedy_preds = [_extract_pred(rec.get("greedy_pred")) for rec in records]
    all_candidates = [[_extract_pred(c) for c in rec["candidates"]] for rec in records]

    greedy_metrics = _score_with_breakdown(
        golds, greedy_preds, categories, train_categories=train_categories, quotes=quotes
    )

    by_k: dict[str, dict[str, Any]] = {}
    preds_by_k: dict[int, dict[str, Any]] = {}

    for k in ks_clean:
        cands_k = [cands[:k] for cands in all_candidates]

        # Sweep tau via kgt.consensus.tune_tau_on_val and decode best_vote at tau*.
        tuned = tune_tau_on_val(cands_k, golds, taus=taus_clean, quotes=quotes)
        best_tau = float(tuned["best_tau"])
        vote_preds = [consensus_vote(cands, tau=best_tau, quotes=quotes) for cands in cands_k]
        mbr_preds = [mbr_set_f1(cands, quotes=quotes) for cands in cands_k]

        vote_metrics = _score_with_breakdown(
            golds, vote_preds, categories, train_categories=train_categories, quotes=quotes
        )
        mbr_metrics = _score_with_breakdown(
            golds, mbr_preds, categories, train_categories=train_categories, quotes=quotes
        )

        boot_vote = paired_bootstrap_vs_greedy(
            golds, vote_preds, greedy_preds, n_bootstrap=n_bootstrap, seed=seed, quotes=quotes
        )
        boot_mbr = paired_bootstrap_vs_greedy(
            golds, mbr_preds, greedy_preds, n_bootstrap=n_bootstrap, seed=seed, quotes=quotes
        )

        by_k[str(k)] = {
            "k": k,
            "best_tau": best_tau,
            "tau_table": tuned["table"],
            "best_vote": {
                **vote_metrics,
                "bootstrap_vs_greedy": boot_vote,
            },
            "mbr": {
                **mbr_metrics,
                "bootstrap_vs_greedy": boot_mbr,
            },
        }
        preds_by_k[k] = {
            "best_tau": best_tau,
            "vote": vote_preds,
            "mbr": mbr_preds,
        }

    summary: dict[str, Any] = {
        "n": len(records),
        "ks": ks_clean,
        "taus": taus_clean,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "greedy": greedy_metrics,
        "by_k": by_k,
    }
    if return_predictions:
        return summary, preds_by_k
    return summary


# --------------------------------------------------------------------------- #
# Output serialization & console formatting
# --------------------------------------------------------------------------- #
def write_consensus_outputs(
    out_dir: Path,
    split: str,
    records: Sequence[dict[str, Any]],
    preds_by_k: dict[int, dict[str, Any]],
) -> None:
    """Write ``predictions_{split}_vote_k{k}.jsonl`` and ``predictions_{split}_mbr_k{k}.jsonl``."""
    for k, bundle in preds_by_k.items():
        best_tau = bundle["best_tau"]
        for method, preds, tau_val in (
            ("vote", bundle["vote"], best_tau),
            ("mbr", bundle["mbr"], None),
        ):
            rows = []
            for idx, (rec, pred) in enumerate(zip(records, preds)):
                rec_id = _record_id(rec, idx)
                rows.append({
                    "sample_id": rec_id,
                    "id": rec_id,
                    "category": rec.get("category", "unknown"),
                    "text": rec.get("text", ""),
                    "gold": [list(t) for t in rec["gold"]],
                    "pred": None if pred is None else [list(t) for t in pred],
                    "method": method,
                    "k": k,
                    "tau": tau_val,
                })
            write_jsonl(out_dir / f"predictions_{split}_{method}_k{k}.jsonl", rows)


def format_split_summary_lines(split: str, split_summary: dict[str, Any]) -> list[str]:
    """Format concise human-readable summary lines for one evaluated split."""
    g = split_summary["greedy"]
    lines = [
        f"[consensus {split}] n={split_summary['n']} greedy micro_f1={g['micro_f1']:.4f} "
        f"exact={g['exact_set_acc']:.4f} unparse={g['unparse_rate']:.4f}"
    ]
    for k_str, row in split_summary["by_k"].items():
        bv = row["best_vote"]
        bv_b = bv["bootstrap_vs_greedy"]
        mb = row["mbr"]
        mb_b = mb["bootstrap_vs_greedy"]
        lines.append(
            f"  K={k_str:>2s} | vote(tau*={row['best_tau']:.3f}) F1={bv['micro_f1']:.4f} "
            f"(d={bv_b['delta_f1']:+.4f}, 95%CI=[{bv_b['ci95_low']:+.4f}, {bv_b['ci95_high']:+.4f}], "
            f"p={bv_b['p_better']:.3f}) | "
            f"mbr F1={mb['micro_f1']:.4f} "
            f"(d={mb_b['delta_f1']:+.4f}, 95%CI=[{mb_b['ci95_low']:+.4f}, {mb_b['ci95_high']:+.4f}], "
            f"p={mb_b['p_better']:.3f})"
        )
    return lines


# --------------------------------------------------------------------------- #
# Mode 2: Offline re-score (0 GPU, no torch)
# --------------------------------------------------------------------------- #
def run_offline(
    samples_path: str | Path,
    ks: Sequence[int] | None = None,
    taus: Sequence[float] = DEFAULT_TAUS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = 0,
    out_dir: str | Path | None = None,
    split_name: str | None = None,
    train_categories: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Re-score a saved ``samples_k{K}_{split}.jsonl`` file offline with zero GPU usage."""
    src = Path(samples_path)
    records = load_sample_records(src)
    if not records:
        raise ValueError(f"no records found in {src}")

    max_avail = min(len(r["candidates"]) for r in records)
    if ks is None:
        ks_use = [k for k in DEFAULT_KS if k <= max_avail]
        if max_avail > 0 and max_avail not in ks_use:
            ks_use.append(max_avail)
        ks_use = sorted(ks_use)
    else:
        ks_use = _normalize_ks(ks)

    split = split_name or infer_split_name(src)
    check_test_taus([split], taus)
    target_dir = Path(out_dir) if out_dir is not None else src.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    split_summary, preds_by_k = evaluate_consensus_records(
        records,
        ks=ks_use,
        taus=taus,
        n_bootstrap=n_bootstrap,
        seed=seed,
        train_categories=train_categories,
        return_predictions=True,
    )
    write_consensus_outputs(target_dir, split, records, preds_by_k)

    full_summary: dict[str, Any] = {
        "mode": "offline",
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_samples": str(src),
        "ks": ks_use,
        "taus": [float(t) for t in taus],
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "splits": {split: split_summary},
    }
    (target_dir / "consensus_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for line in format_split_summary_lines(split, split_summary):
        print(line)
    return full_summary


# --------------------------------------------------------------------------- #
# Mode 1: Inference (GPU or CPU tiny:causal) — lazy torch imports
# --------------------------------------------------------------------------- #
def run_inference(
    cfg: LLMConfig,
    splits: Sequence[str] | None = None,
    k: int | None = None,
    ks: Sequence[int] | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    taus: Sequence[float] = DEFAULT_TAUS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    boot_seed: int = 0,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load model + adapter once, run greedy + K-sample decoding, and evaluate consensus."""
    chosen_splits = validate_splits(
        splits if splits is not None else cfg.eval_sets,
        allow_test=cfg.allow_test,
        train_split=cfg.train_split,
    )
    check_test_taus(chosen_splits, taus)
    if ks is None:
        ks_use = _normalize_ks(DEFAULT_KS if k is None else [k])
    else:
        ks_use = _normalize_ks(ks)
    total_k = max([*ks_use, *( [int(k)] if k is not None else [] )])
    if total_k < 1:
        raise ValueError(f"k must be at least 1, got {total_k}")

    # Lazy imports so offline re-scoring works without torch/transformers/pyarrow.
    import torch

    from kgt.data import load_samples, val_hard_split
    from kgt.llm import generate
    from kgt.llm.modeling import (
        count_parameters,
        get_device,
        limit_gpu_memory,
        load_model_and_tokenizer,
    )

    started = time.time()
    device = get_device()
    limit_gpu_memory(cfg, device)

    train = load_samples("train")
    few_shot = generate.pick_few_shot(cfg, train)
    train_subset = val_hard_split(train)[0] if cfg.train_split == "fit" else train
    train_cats = {s.category for s in train_subset}

    # Always load frozen for evaluation (method='none'), preserving cfg.adapter if set.
    eval_cfg = dataclasses.replace(cfg, method="none", do_sample=False)
    model, tokenizer, precision = load_model_and_tokenizer(
        eval_cfg, device, tiny_corpus=[s.text for s in train[:2000]]
    )
    total_params, _ = count_parameters(model)

    target_dir = Path(out_dir) if out_dir is not None else Path(cfg.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    split_summaries: dict[str, Any] = {}
    for split in chosen_splits:
        samples = generate.pick_eval_samples(split, eval_cfg, train)
        print(
            f"[consensus {split}] evaluating n={len(samples)} greedy + K={total_k} "
            f"(T={temperature}, top_p={top_p}, gen_bs={eval_cfg.gen_batch_size})"
        )

        # 1. Greedy baseline (exact same function and ids as SFT/GRPO evaluation).
        greedy_metrics, greedy_rows = generate.evaluate(
            model,
            tokenizer,
            samples,
            eval_cfg,
            device,
            precision,
            few_shot=few_shot,
            train_categories=train_cats,
        )

        # 2. Single batched K-sample pass (ks prefixes are sliced from this one rollout).
        tic_k = time.perf_counter()
        k_samples = generate.generate_k_samples(
            model,
            tokenizer,
            samples,
            eval_cfg,
            device,
            precision,
            k=total_k,
            temperature=temperature,
            top_p=top_p,
            few_shot=few_shot,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        k_seconds = time.perf_counter() - tic_k

        records: list[dict[str, Any]] = []
        for sample, grow, cands in zip(samples, greedy_rows, k_samples):
            records.append({
                "id": sample.sample_id,
                "category": sample.category,
                "text": sample.text,
                "gold": [list(t) for t in sample.triples],
                "greedy_pred": grow["pred"],
                "candidates": [c["pred"] for c in cands],
            })

        samples_file = target_dir / f"samples_k{total_k}_{split}.jsonl"
        write_jsonl(samples_file, records)

        split_summary, preds_by_k = evaluate_consensus_records(
            records,
            ks=ks_use,
            taus=taus,
            n_bootstrap=n_bootstrap,
            seed=boot_seed,
            train_categories=train_cats,
            return_predictions=True,
        )
        split_summary["greedy_avg_gen_tokens"] = greedy_metrics["avg_gen_tokens"]
        split_summary["greedy_hit_max_rate"] = greedy_metrics["hit_max_rate"]
        split_summary["greedy_gen_seconds"] = greedy_metrics["gen_seconds"]
        split_summary["k_sample_seconds"] = k_seconds
        split_summary["samples_file"] = samples_file.name

        write_consensus_outputs(target_dir, split, records, preds_by_k)
        split_summaries[split] = split_summary

        for line in format_split_summary_lines(split, split_summary):
            print(line)

    wall_minutes = (time.time() - started) / 60.0
    full_summary: dict[str, Any] = {
        "mode": "inference",
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "exp": cfg.exp,
        "model": cfg.model,
        "adapter": cfg.adapter,
        "train_split": cfg.train_split,
        "n_params": total_params,
        "precision": precision,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "k": total_k,
        "ks": ks_use,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(eval_cfg.top_k),
        "taus": [float(t) for t in taus],
        "n_bootstrap": int(n_bootstrap),
        "seed": int(cfg.seed),
        "bootstrap_seed": int(boot_seed),
        "eval_samples": cfg.eval_samples,
        "eval_seed": cfg.eval_seed,
        "wall_minutes": wall_minutes,
        "splits": split_summaries,
    }
    summary_path = target_dir / "consensus_summary.json"
    summary_path.write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[consensus] wrote {summary_path} ({wall_minutes:.2f} min)")
    return full_summary


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", help="YAML or JSON LLMConfig file (inference mode)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    parser.add_argument(
        "--from-samples",
        help="path to saved samples_k{K}_{split}.jsonl for 0-GPU offline re-scoring",
    )
    parser.add_argument("--splits", nargs="+", default=None, help="eval splits (default: cfg.eval_sets)")
    parser.add_argument("--k", type=int, default=None, help="total samples K to draw (default: max(ks))")
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=None,
        help=f"candidate prefix sizes to score (default: {list(DEFAULT_KS)})",
    )
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="sampling temperature")
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P, dest="top_p", help="nucleus sampling top_p")
    parser.add_argument(
        "--taus",
        nargs="+",
        type=float,
        default=list(DEFAULT_TAUS),
        help=f"vote thresholds to sweep (default: {list(DEFAULT_TAUS)})",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help=f"number of paired bootstrap resamples (default: {DEFAULT_BOOTSTRAP})",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed for paired bootstrap (default: 0)")
    parser.add_argument("--out", default=None, help="output directory (default: cfg.output_dir or samples parent)")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.from_samples:
        split_name = args.splits[0] if args.splits else None
        return run_offline(
            samples_path=args.from_samples,
            ks=args.ks,
            taus=args.taus,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            out_dir=args.out,
            split_name=split_name,
        )

    # Always force method='none' for evaluation so train_split='full' + custom --splits
    # validates cleanly without attaching a fresh LoRA adapter; validate_splits still
    # enforces the allow_test and val_hard/full-train guardrails strictly.
    overrides = list(args.set) + ["method=none"]
    if args.splits is not None:
        overrides.append(f"eval_sets={json.dumps(args.splits)}")
    cfg = load_config(args.config, overrides)
    return run_inference(
        cfg=cfg,
        splits=args.splits,
        k=args.k,
        ks=args.ks,
        temperature=args.temperature,
        top_p=args.top_p,
        taus=args.taus,
        n_bootstrap=args.bootstrap,
        boot_seed=args.seed,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
