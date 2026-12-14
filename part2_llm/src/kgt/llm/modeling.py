"""Loading the pretrained model and tokenizer, numeric precision, LoRA.

Shared by ``kgt.llm.sft`` (training) and ``kgt.llm.generate`` (evaluation).
"""
from __future__ import annotations

import contextlib
from typing import Iterable

import torch

from .config import LLMConfig
from .tiny import build_tiny, is_tiny

# Names of the linear layers LoRA is attached to when the config does not list
# them: the attention projections and the MLP of Qwen/Llama-style decoders, and
# the attention projections of T5 (which are simply called q, k, v, o).
_LORA_CANDIDATES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "q", "k", "v", "o")


# --------------------------------------------------------------------------- #
# Precision
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def limit_gpu_memory(cfg: LLMConfig, device: torch.device) -> None:
    """Apply ``cfg.gpu_mem_gb`` as a hard cap on what this process may allocate on the GPU.

    Used when several runs share one GPU: a run that needs more than its share
    fails with its own out-of-memory error instead of taking down its neighbour.
    """
    if cfg.gpu_mem_gb is None or device.type != "cuda":
        return
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    fraction = min(1.0, float(cfg.gpu_mem_gb) / total_gb)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(f"[gpu] this process is limited to {cfg.gpu_mem_gb:g} GB of {total_gb:.0f} GB")


def make_grad_scaler(device: torch.device, precision: str):
    """Loss scaling for fp16 (small gradients would underflow); disabled for bf16 and fp32."""
    enabled = precision == "fp16" and device.type == "cuda"
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)      # torch >= 2.3
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)              # older torch


def make_optimizer(params, cfg: LLMConfig, device: torch.device):
    """AdamW; on a GPU the "fused" implementation updates all weights in one kernel (faster for full fine-tuning)."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0, fused=True)
        except (TypeError, RuntimeError):
            pass                                                        # torch without fused AdamW
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)


def _gpu_has_native_bf16() -> bool:
    # Recent torch answers True for *emulated* bf16 too (slow on a T4), so ask
    # for native support explicitly; older torch has no such argument.
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.is_bf16_supported()


def resolve_precision(requested: str, device: torch.device, is_seq2seq: bool) -> str:
    """Decide the mixed-precision mode actually used: ``bf16``, ``fp16`` or ``fp32``.

    * CPU: always fp32.
    * ``auto``: bf16 when the GPU supports it natively (H100, A100, L4), else fp16 (T4).
    * T5 models are known to overflow to NaN in fp16, so fp16 falls back to fp32 for them.
    """
    if device.type != "cuda":
        return "fp32"
    if requested == "auto":
        requested = "bf16" if _gpu_has_native_bf16() else "fp16"
    if requested == "fp16" and is_seq2seq:
        print("[precision] fp16 is unstable for T5-style models; using fp32 instead")
        return "fp32"
    return requested


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def autocast(device: torch.device, precision: str):
    """Context manager: run the forward pass in bf16/fp16 (no-op for fp32 or CPU)."""
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=_DTYPES[precision])


# --------------------------------------------------------------------------- #
# Model + tokenizer
# --------------------------------------------------------------------------- #
def is_seq2seq(model) -> bool:
    """True for encoder-decoder models (T5), False for decoder-only (Qwen)."""
    return bool(model.config.is_encoder_decoder)


def _load_pretrained(name: str, dtype: torch.dtype):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM

    config = AutoConfig.from_pretrained(name)
    cls = AutoModelForSeq2SeqLM if config.is_encoder_decoder else AutoModelForCausalLM
    try:
        model = cls.from_pretrained(name, dtype=dtype)          # transformers >= 4.56
    except TypeError:
        model = cls.from_pretrained(name, torch_dtype=dtype)    # older releases
    if next(model.parameters()).dtype != dtype:                 # whatever the default was, enforce it
        model = model.to(dtype)
    return model


def default_lora_targets(model) -> list[str]:
    """Names (last path component) of the nn.Linear layers that get a LoRA adapter."""
    found = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    targets = [name for name in _LORA_CANDIDATES if name in found]
    if not targets:
        raise ValueError("no known projection layers found; set lora_targets in the config")
    return targets


def add_lora(model, cfg: LLMConfig):
    """Freeze the pretrained weights and add trainable low-rank adapters (peft)."""
    from peft import LoraConfig, TaskType, get_peft_model

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_targets or default_lora_targets(model),
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM if is_seq2seq(model) else TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora_config)


def load_model_and_tokenizer(
    cfg: LLMConfig, device: torch.device, tiny_corpus: Iterable[str] | None = None
):
    """Return ``(model, tokenizer, precision)`` ready for training or generation.

    Weight dtype: a fully fine-tuned model keeps fp32 "master" weights (small
    AdamW updates would be rounded away in half precision) and only the forward
    pass runs in bf16/fp16 through autocast. With LoRA or without training the
    pretrained weights are frozen, so they are loaded directly in half precision
    to save memory; the adapter weights stay fp32 (peft does this by default).
    """
    if is_tiny(cfg.model):
        model, tokenizer = build_tiny(cfg.model, tiny_corpus)
        precision = resolve_precision(cfg.precision, device, is_seq2seq(model))
    else:
        from transformers import AutoConfig, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        seq2seq = bool(AutoConfig.from_pretrained(cfg.model).is_encoder_decoder)
        precision = resolve_precision(cfg.precision, device, seq2seq)
        weights = torch.float32 if cfg.method == "full" else _DTYPES[precision]
        model = _load_pretrained(cfg.model, weights)

    if tokenizer.pad_token_id is None:           # padding is masked out everywhere, any id works
        tokenizer.pad_token = tokenizer.eos_token

    if cfg.gradient_checkpointing and cfg.method != "none":
        # Trade compute for memory: activations are recomputed in the backward pass.
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if cfg.method == "lora":
            # With every base weight frozen, the checkpointed blocks need an input
            # that requires grad, otherwise no gradient reaches the adapters.
            model.enable_input_require_grads()

    if cfg.adapter:                              # load a previously trained adapter (trainable when continuing SFT)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.adapter, is_trainable=(cfg.method == "lora"))
    elif cfg.method == "lora":
        model = add_lora(model, cfg)

    return model.to(device), tokenizer, precision


def count_parameters(model) -> tuple[int, int]:
    """``(all parameters, trainable parameters)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
