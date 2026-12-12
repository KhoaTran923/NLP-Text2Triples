"""Ablation tables from results/: each variant is a list of runs (one per seed); for each decoding method its metrics
are averaged over the runs (mean +- sample std) and compared run by run with the first variant (paired t-test).
Reads only what src/eval/metrics.py and the training script wrote; prints Markdown."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b), by its continued fraction (modified Lentz)."""
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    if x > (a + 1.0) / (a + b + 2.0):  # the fraction converges fast only below this point
        return 1.0 - betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    f, c, d = 1.0, 1.0, 0.0
    for i in range(400):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        else:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + num / c
        c = c if abs(c) > tiny else tiny
        f *= c * d
        if abs(1.0 - c * d) < 1e-14:
            break
    return front * (f - 1.0)


def paired_t(diffs: list[float]) -> tuple[float, float]:
    """t statistic and two-sided p-value of the paired t-test (df = n - 1); nan when undefined."""
    n = len(diffs)
    if n < 2:
        return math.nan, math.nan
    sd = statistics.stdev(diffs)
    if sd == 0.0:
        return (math.inf if statistics.mean(diffs) else math.nan), (0.0 if statistics.mean(diffs) else math.nan)
    t = statistics.mean(diffs) / (sd / math.sqrt(n))
    df = n - 1
    return t, betainc(df / 2.0, 0.5, df / (df + t * t))


def mean_sd(values: list[float], digits: int = 4) -> str:
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def load_metrics(run: str, method: str, split: str) -> dict | None:
    """RUN@METHOD takes that run's scores for METHOD instead, e.g. to compare two decodings of the same runs."""
    run, _, own = run.partition("@")
    path = ROOT / "results" / "metrics" / f"{run}.{own or method}.{split}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_meta(run: str) -> dict | None:
    path = ROOT / "results" / "runs" / run.partition("@")[0] / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def score_columns(m: dict) -> dict[str, float]:
    s = m["strict"]
    cols = {"P": s["micro_precision"], "R": s["micro_recall"], "F1": s["micro_f1"], "Macro F1": s["macro_f1"],
            "Exact-set": s["exact_set_accuracy"], "Unparseable": s["unparseable_rate"]}
    groups = m["by_seen_category"]
    if "seen" in groups and "unseen" in groups:  # test: some categories are absent from train
        cols["F1 seen cat."] = groups["seen"]["micro_f1"]
        cols["F1 unseen cat."] = groups["unseen"]["micro_f1"]
    unseen = m["by_triple_in_train"].get("unseen")
    if unseen:
        cols["R triples not in train"] = unseen["recall"]
    return cols


def method_table(variants: list[tuple[str, list[str]]], method: str, split: str) -> list[str]:
    rows, reference = [], None  # F1 of every run of the first variant, if none is missing
    columns: list[str] = []
    for k, (name, runs) in enumerate(variants):
        found = [(run, load_metrics(run, method, split)) for run in runs]
        missing = [run for run, m in found if m is None]
        scores = [score_columns(m) for _, m in found if m is not None]
        f1 = [s["F1"] for s in scores]
        if k == 0 and scores and not missing:
            reference = f1
        diffs = None
        if k > 0 and reference is not None and not missing and len(f1) == len(reference):
            diffs = [a - b for a, b in zip(f1, reference)]
        if scores:
            columns = columns or list(scores[0])
        rows.append((name, scores or None, missing, diffs))
    head = ["Variant", "Runs", *columns, "ΔF1 per run", "Mean ΔF1", "p (paired t)"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, scores, missing, diffs in rows:
        if scores is None:
            out.append(f"| {name} | 0 | " + " | ".join("-" for _ in head[2:]) + f" |  (missing: {', '.join(missing)})")
            continue
        cells = [name, str(len(scores))] + [mean_sd([s[c] for s in scores]) for c in columns]
        if diffs is not None:
            t, p = paired_t(diffs)
            cells += [" / ".join(f"{d:+.4f}" for d in diffs), f"{statistics.mean(diffs):+.4f}",
                      "-" if math.isnan(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"]
        else:
            cells += ["-", "-", "-"]
        line = "| " + " | ".join(cells) + " |"
        out.append(line + (f" (missing: {', '.join(missing)})" if missing else ""))
    return out


def training_table(variants: list[tuple[str, list[str]]]) -> list[str]:
    """Times are listed run by run, not averaged: runs that shared the GPU took longer."""
    head = ["Variant", "Parameters", "Best epoch", "Epochs run", "Train time per run (min)", "Train s/epoch per run",
            "Peak VRAM (MB)", "Best F1 on the selection set (greedy)"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, runs in variants:
        metas = [m for m in map(load_meta, runs) if m is not None and m.get("best")]
        if not metas:
            continue
        cells = [name, f"{metas[0]['parameters']:,}", mean_sd([m["best"]["epoch"] for m in metas], 1),
                 mean_sd([m["epochs"] for m in metas], 1),
                 " / ".join(f"{m['time']['total_s'] / 60:.1f}" for m in metas),
                 " / ".join(f"{m['time']['mean_train_epoch_s']:.1f}" for m in metas),
                 mean_sd([m["peak_vram_mb"] for m in metas], 0), mean_sd([m["best"]["val1k_micro_f1"] for m in metas])]
        out.append("| " + " | ".join(cells) + " |")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ablation tables (mean ± sample std over seeds, paired t-test).")
    ap.add_argument("--split", default="val", help="metrics files results/metrics/<run>.<method>.<split>.json")
    ap.add_argument("--method", action="append", required=True, help="decoding method, e.g. greedy or beam4-lp1")
    ap.add_argument("--variant", action="append", nargs="+", required=True, metavar=("NAME", "RUN"),
                    help="a name and its runs, one per seed in the same seed order for every variant; "
                         "the first variant is the reference; RUN@METHOD uses that run's METHOD scores")
    ap.add_argument("--out", type=Path, help="also write the tables to this Markdown file")
    args = ap.parse_args(argv)
    if any(len(v) < 2 for v in args.variant):
        ap.error("--variant needs a name and at least one run")
    variants = [(v[0], v[1:]) for v in args.variant]

    lines = []
    for method in args.method:
        lines += [f"**{args.split}, {method}** (mean ± sample std over runs; Δ against {variants[0][0]})", ""]
        lines += method_table(variants, method, args.split) + [""]
    training = training_table(variants)
    if len(training) > 2:
        lines += ["**Training** (mean ± sample std over runs)", ""] + training + [""]
    text = "\n".join(lines)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        out = args.out if args.out.is_absolute() else ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
