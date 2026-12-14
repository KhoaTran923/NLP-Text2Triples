"""Shared by training (src/train_transformer.py) and prediction (src/predict_transformer.py):
mixed precision, checkpoints, batched generation of linearised strings, and the
facts recorded with every run (paths, environment, git commit, time)."""

from __future__ import annotations

import json
import platform
import subprocess
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

from src.transformer.data import Example, pad_sources
from src.transformer.decode import beam_search, greedy_decode
from src.transformer.model import Seq2SeqTransformer, TransformerConfig

if TYPE_CHECKING:
    from src.tokenizer.bpe import TripleTokenizer
    from src.transformer.constrain import EntityConstraint

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- precision, checkpoints
def autocast(device: torch.device, bf16: bool):
    """bf16 mixed precision on CUDA: matrix products in bf16; softmax, LayerNorm and the
    loss stay in float32. Training uses it (training.bf16); evaluation runs in float32
    by default (decoding.bf16), so outputs (almost) never depend on how texts are batched."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if bf16 and device.type == "cuda" else nullcontext()


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[Seq2SeqTransformer, dict]:
    """Model in eval mode and the checkpoint dict (config, epoch, step, validation metrics)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = Seq2SeqTransformer(TransformerConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model: Seq2SeqTransformer, examples: Sequence[Example], tk: TripleTokenizer, device: torch.device,
             bf16: bool, max_len: int, batch_size: int, beam_size: int = 1, length_penalty: float = 0.6,
             stopping: str = "bound", constraint: EntityConstraint | None = None) -> tuple[list[str], int]:
    """Outputs as linearised strings, in the order of `examples`, and the number cut at max_len without <eos>.
    beam_size 1 is greedy, otherwise beam search with the given length penalty and stopping rule. batch_size
    counts decoder rows, so a batch holds batch_size // beam_size texts, sorted by source length. A constraint
    built over the same examples' texts limits what subjects and objects may be."""
    model.eval()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].src))
    outputs = [""] * len(examples)
    no_eos = 0
    banned = (tk.pad_id, tk.bos_id, tk.unk_id)
    texts_per_batch = max(1, batch_size // beam_size)
    for start in range(0, len(order), texts_per_batch):
        idx = order[start:start + texts_per_batch]
        src = pad_sources([examples[i] for i in idx], tk.pad_id).to(device)
        ban = constraint.batch(idx, beam_size) if constraint is not None else None
        with autocast(device, bf16):
            if beam_size == 1:
                ids = greedy_decode(model, src, tk.bos_id, tk.eos_id, max_len, banned, ban)
            else:
                ids = beam_search(model, src, tk.bos_id, tk.eos_id, max_len, beam_size, length_penalty, banned,
                                  stopping, ban)
        for i, row in zip(idx, ids.tolist()):
            outputs[i] = tk.decode_target(row)
            no_eos += tk.eos_id not in row
    return outputs, no_eos


# --------------------------------------------------------------------------- run records
def resolve(path: str | Path) -> Path:
    """Paths in configs are relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def environment(device: torch.device) -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 2**30, 1),
                    compute_capability=f"{props.major}.{props.minor}")
    return info


def git_state() -> dict:
    """Commit of the code that produced a result (None outside a git checkout)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if head.returncode:
            return {"commit": None, "dirty": None}
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                                timeout=10)
        return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: dict) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
