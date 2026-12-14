"""Figures for the report, drawn from the training logs in results/runs/ (seed 13 by default):
loss_curves: train NLL, val NLL and greedy val_1k micro F1 per epoch, the kept checkpoint marked;
warmup: NLL and the largest gradient norm of every 100 steps when the warm-up is cut to 500 steps.
Writes <name>.pdf (fonts embedded, for LaTeX) and <name>.png to results/figures/. Needs matplotlib."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]

# categorical slots 1-3 of the reference palette, validated for all pairs on white (colour-vision deficiency
# included); a line style per series keeps them apart in greyscale print
COLORS = ("#257de0", "#f47230", "#00b894")
STYLES = ("-", (0, (5, 2)), (0, (5, 1.5, 1, 1.5)))
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CURVES = (("Baseline (Post-LN)", "transformer_base"), ("Pre-LN", "transformer_preln"),
          ("Pre-LN + copy + EntitySwap", "transformer_preln_copy_swap"))
WARMUP = (("Post-LN", "transformer_base-wu500"), ("Pre-LN", "transformer_preln-wu500"))
TEXT_WIDTH = 7.16  # inches: the text width of the IEEE two-column template


def read_csv(path: Path) -> dict[str, list[float]]:
    """Numeric columns of a CSV log; empty cells become NaN."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return {k: [float(r[k]) if r[k] not in ("", None) else float("nan") for r in rows] for k in rows[0]}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200, "figure.dpi": 100,
    })
    return plt


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def log_axis(ax, ticks: Sequence[float] | None = None) -> None:
    """Log scale with plain tick labels (0.2, 1, 100) instead of powers of ten."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks) if ticks else LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight", facecolor="white")
    return paths


def loss_curves(plt, runs: Sequence[tuple[str, str]], out_dir: Path) -> list[Path]:
    logs = [(label, read_csv(ROOT / "results" / "runs" / run / "train_log.csv")) for label, run in runs]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.3), constrained_layout=True)
    panels = (("(a) Train NLL", "train_nll", "NLL (log scale)", True),
              ("(b) Validation NLL", "val_nll", "NLL (log scale)", True),
              ("(c) val_1k micro F1, greedy", "val1k_micro_f1", "micro F1", False))
    for ax, (title, key, ylabel, log) in zip(axes, panels):
        style(ax, title, "epoch", ylabel)
        for k, (label, log_) in enumerate(logs):
            ax.plot(log_["epoch"], log_[key], color=COLORS[k], linestyle=STYLES[k], linewidth=1.5, label=label)
        if log:
            log_axis(ax, (0.1, 0.2, 0.5, 1, 2, 5))
    ax = axes[2]  # the kept checkpoint, as meta.json records it (ties broken by val NLL); else the best F1
    for k, ((label, log_), (_, run)) in enumerate(zip(logs, runs)):
        f1 = log_["val1k_micro_f1"]
        meta = ROOT / "results" / "runs" / run / "meta.json"
        epoch = (json.loads(meta.read_text(encoding="utf-8")).get("best") or {}).get("epoch") if meta.exists() else None
        best = (log_["epoch"].index(float(epoch)) if epoch in log_["epoch"]
                else max(range(len(f1)), key=lambda i: (f1[i], -i)))
        ax.plot(log_["epoch"][best], f1[best], marker="o", markersize=5, color=COLORS[k],
                markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    ax.set_ylim(0, 1)
    ax.plot([0.55], [0.1], marker="o", markersize=5, color=INK_2, markeredgecolor="white", transform=ax.transAxes)
    ax.text(0.59, 0.1, "kept checkpoint", transform=ax.transAxes, va="center", color=INK_2, fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, handlelength=3)
    paths = save(fig, out_dir, "loss_curves")
    plt.close(fig)
    return paths


def warmup(plt, runs: Sequence[tuple[str, str]], out_dir: Path) -> list[Path]:
    logs = [(label, read_csv(ROOT / "results" / "runs" / run / "steps.csv")) for label, run in runs]
    last = min(max(log_["step"]) for _, log_ in logs)  # the steps every run reached
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), constrained_layout=True)
    panels = (("(a) Train NLL, mean of 100 steps", "nll", "NLL", False),
              ("(b) Largest gradient norm in 100 steps", "grad_norm_max", "gradient norm (log scale)", True))
    for ax, (title, key, ylabel, log) in zip(axes, panels):
        style(ax, title, "step", ylabel)
        for k, (label, log_) in enumerate(logs):
            keep = [i for i, s in enumerate(log_["step"]) if s <= last]
            ax.plot([log_["step"][i] for i in keep], [log_[key][i] for i in keep], color=COLORS[k],
                    linestyle=STYLES[k], linewidth=1.5, label=label)
        if log:
            log_axis(ax)
        else:
            ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, handlelength=3,
               title="500 warm-up steps (peak learning rate 2.0e-3)", title_fontsize=7.5)
    paths = save(fig, out_dir, "warmup")
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the report figures from the training logs.")
    ap.add_argument("--curve", nargs=2, action="append", metavar=("LABEL", "RUN"),
                    help="a run for loss_curves (default: baseline, Pre-LN, Pre-LN + copy + EntitySwap; at most 3)")
    ap.add_argument("--warmup", nargs=2, action="append", metavar=("LABEL", "RUN"),
                    help="a run for warmup (default: the two 500-step warm-up runs; at most 3)")
    ap.add_argument("--out", type=Path, default=Path("results/figures"), help="output directory")
    args = ap.parse_args(argv)
    curves, warm = args.curve or list(CURVES), args.warmup or list(WARMUP)
    if len(curves) > len(COLORS) or len(warm) > len(COLORS):
        ap.error(f"at most {len(COLORS)} runs per figure")
    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    plt = setup()
    for path in loss_curves(plt, curves, out_dir) + warmup(plt, warm, out_dir):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
