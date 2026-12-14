"""One flat configuration object for ``kgt.llm.sft`` and ``kgt.llm.generate`` (+ ``GRPOConfig`` for ``kgt.llm.grpo``).

A config file (YAML or JSON) lists only the fields it changes; everything else
keeps the default below. An unknown key is an error, so a typo is caught before
any GPU time is spent. ``--set key=value`` on the command line overrides a field.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .format import FORMATS, PromptSpec


@dataclass
class LLMConfig:
    # ---- identity ---------------------------------------------------------
    exp: str = "debug"                    # experiment name: one result line per exp
    model: str = "Qwen/Qwen3-0.6B"        # HF id, local folder, or "tiny:causal" / "tiny:seq2seq"
    method: str = "lora"                  # full | lora | none (none = no training, zero/few-shot)
    adapter: str | None = None            # folder of a trained LoRA adapter to load (generate only)

    # ---- prompt and answer format ----------------------------------------
    format: str = "gem"                   # gem | rebel | json
    spaces: bool = False                  # answer uses "Alan Bean" instead of "Alan_Bean"
    sep: str = "\n"                       # triple separator for gem; " || " for T5 (no newline in vocab)
    enable_thinking: bool | None = None   # Qwen3: false = empty <think></think>, true = reason first
    few_shot: int = 0                     # solved examples in the prompt, drawn from train (fit part)

    # ---- data --------------------------------------------------------------
    train_split: str = "fit"              # fit = train minus the val-hard categories | full
    max_train_samples: int | None = None  # train on a random subset of this size
    eval_sets: list[str] = field(default_factory=lambda: ["val", "val_hard"])
    eval_samples: int = 500               # per eval set; the ids are saved next to the predictions
    eval_seed: int = 0                    # fixed across experiments so every model sees the same ids
    allow_test: bool = False              # the test split is refused unless this is true (protocol)
    max_length: int = 512                 # examples longer than this (in tokens) are dropped, not cut
    entity_swap_rate: float = 0.0         # SFT: fresh entity renaming of the training set every epoch;
                                          # GRPO: swap entities in pool prompts + golds (kgt.augment; 0 = off)

    # ---- optimisation ------------------------------------------------------
    epochs: int = 1
    batch_size: int = 16
    grad_accum: int = 1                   # optimizer step every grad_accum batches
    lr: float = 2e-4
    warmup_ratio: float = 0.05            # share of the steps with linear warm-up
    max_grad_norm: float = 1.0
    precision: str = "auto"               # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = False
    max_minutes: float = 60.0             # training stops after this wall time (results still written)
    eval_every_epoch: bool = False        # score the eval sets after every epoch, report (and save) the best one
    gpu_mem_gb: float | None = None       # hard cap on this process's GPU memory (several runs sharing one GPU)
    log_every: int = 20
    seed: int = 13

    # ---- LoRA ---------------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list[str] | None = None  # None = every attention/MLP projection found in the model

    # ---- generation ---------------------------------------------------------
    gen_batch_size: int = 32
    max_new_tokens: int = 256
    do_sample: bool = False               # false = greedy
    temperature: float = 0.6              # only used when do_sample is true
    top_p: float = 0.95
    top_k: int = 20

    # ---- output -------------------------------------------------------------
    output_dir: str = "outputs/debug"
    results_file: str = "outputs/notebook_A_results.json"   # one JSON line per experiment
    save_model: bool = False              # save adapter (lora) or full weights (full) after training

    def validate(self) -> None:
        def check(name: str, value: str, allowed: tuple[str, ...]) -> None:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")

        check("method", self.method, ("full", "lora", "none"))
        check("format", self.format, FORMATS)
        check("train_split", self.train_split, ("fit", "full"))
        check("precision", self.precision, ("auto", "bf16", "fp16", "fp32"))
        for name in self.eval_sets:
            check("eval_sets entry", name, ("val", "val_hard", "test"))
        if "test" in self.eval_sets and not self.allow_test:
            raise ValueError("eval_sets contains 'test': set allow_test=true only for the final run")
        # Leakage guard (notebook_A_spec): val-hard is carved out of train, so a model
        # trained on the full train split has already seen it.
        if self.method != "none" and self.train_split == "full" and "val_hard" in self.eval_sets:
            raise ValueError("val_hard needs train_split='fit' (training on full train leaks it)")
        if self.adapter and self.method == "full":
            raise ValueError("adapter is a LoRA folder; it cannot be combined with method='full'")
        for name in ("epochs", "batch_size", "grad_accum", "gen_batch_size", "max_new_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.eval_every_epoch and not self.eval_sets:
            raise ValueError("eval_every_epoch needs at least one eval set (the first one selects the epoch)")
        if not 0.0 <= self.entity_swap_rate <= 1.0:
            raise ValueError("entity_swap_rate must be between 0 and 1")

    def prompt_spec(self) -> PromptSpec:
        return PromptSpec(self.format, self.spaces, self.sep, enable_thinking=self.enable_thinking)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GRPOConfig(LLMConfig):
    """``LLMConfig`` plus the fields of the reinforcement-learning stage (``kgt.llm.grpo``).

    Inherited fields keep their meaning: ``lr``, ``max_grad_norm``, ``max_minutes``
    (time spent in rollouts + updates; evaluations are not counted), ``log_every``,
    ``gen_batch_size`` (also the chunk size of the rollouts), ``max_new_tokens``,
    ``train_split``/``max_train_samples`` (the prompt pool), ``eval_*``, ``save_model``.
    Not used by GRPO: ``epochs``, ``batch_size``, ``grad_accum``, ``warmup_ratio``, and
    ``temperature``/``top_p``/``top_k`` (evaluation is greedy; rollouts always sample at
    T=1, top_p=1, top_k=0).
    """

    # ---- start point ---------------------------------------------------------
    init_adapter: str | None = None       # LoRA adapter of the SFT model; loaded *trainable*. None = start from `model`

    # ---- rollouts --------------------------------------------------------------
    steps: int = 300                      # optimizer steps; each one uses a fresh batch of rollouts (on-policy)
    prompts_per_step: int = 16            # P: prompts per step
    group_size: int = 8                   # G: sampled answers per prompt (the "group")

    # ---- prompt pool -----------------------------------------------------------
    screen_samples: int = 0               # greedy-decode this many pool prompts first to find the imperfect ones
    hard_fraction: float = 0.5            # share of each step's prompts drawn from those imperfect ("hard") prompts
    # entity_swap_rate (inherited from LLMConfig): probability of swapping verbatim entities in pool prompts + golds

    # ---- reward ----------------------------------------------------------------
    reward_w_triple: float = 0.6          # weight of the full-triple F1 (the metric itself)
    reward_w_pair: float = 0.2            # weight of the F1 over (subject, object) pairs
    reward_w_pred: float = 0.2            # weight of the F1 over predicates
    reward_w_dup: float = 0.0             # penalty weight for duplicate triples in raw parsed output (0 = off)
    reward_w_overgen: float = 0.0         # penalty weight for predicting more unique triples than gold (0 = off)
    unparse_reward: float = 0.0           # reward of an answer with no parsable triple (e.g. -0.1 as a penalty)

    # ---- update ----------------------------------------------------------------
    adv_norm: str = "std"                 # "std": (r - mean)/(std + eps) | "none": Dr. GRPO (r - mean)
    dynamic_sampling: bool = False        # DAPO dynamic sampling: resample prompts to replace zero-signal groups
    max_resample_rounds: int = 2          # maximum resampling rounds per step when dynamic_sampling is true
    kl_beta: float = 0.0                  # weight of KL(policy || start policy) on the generated positions; 0 = off
    update_tokens: int = 4096             # padded tokens per backward micro-batch (memory knob; halved on OOM)
    warmup_steps: int = 10                # linear lr warm-up, then constant
    eval_every: int = 50                  # greedy evaluation every this many steps (plus step 0 and the last step)

    def validate(self) -> None:
        super().validate()
        if self.adv_norm not in ("std", "none"):
            raise ValueError(f"adv_norm must be 'std' or 'none', got {self.adv_norm!r}")
        if self.method == "none":
            raise ValueError("GRPO trains the model: method must be 'lora' or 'full'")
        if self.adapter:
            raise ValueError("use init_adapter (trainable start point), not adapter (frozen, generate only)")
        if self.init_adapter and self.method != "lora":
            raise ValueError("init_adapter is a LoRA folder: it needs method='lora'")
        if self.few_shot:
            raise ValueError("few_shot is not supported: the RL prompt must be the SFT prompt")
        if self.do_sample:
            raise ValueError("do_sample belongs to the greedy evaluation; rollouts always sample at temperature 1")
        if not self.eval_sets:
            raise ValueError("GRPO needs at least one eval set: the first one selects the checkpoint")
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2 (the baseline is the mean of the group)")
        for name in ("steps", "prompts_per_step", "eval_every", "update_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.max_resample_rounds < 0:
            raise ValueError(f"max_resample_rounds must be non-negative, got {self.max_resample_rounds}")
        if not 0.0 <= self.hard_fraction <= 1.0:
            raise ValueError("hard_fraction must be between 0 and 1")
        if self.reward_w_dup < 0.0:
            raise ValueError(f"reward_w_dup must be non-negative, got {self.reward_w_dup}")
        if self.reward_w_overgen < 0.0:
            raise ValueError(f"reward_w_overgen must be non-negative, got {self.reward_w_overgen}")


def _coerce(name: str, value: Any, default: Any) -> Any:
    """Cast a value to the type of the field's default.

    Needed because YAML reads ``2e-5`` as a string and ``--set`` passes strings.
    """
    if value is None or default is None or isinstance(default, list):
        return value
    if isinstance(default, bool):
        if isinstance(value, str):
            if value.lower() not in ("true", "false"):
                raise ValueError(f"{name}: expected true/false, got {value!r}")
            return value.lower() == "true"
        return bool(value)
    if isinstance(default, int) and isinstance(value, (str, int, float)):
        return int(float(value))
    if isinstance(default, float) and isinstance(value, (str, int, float)):
        return float(value)
    if isinstance(default, str):
        return str(value)
    return value


def _read_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    import yaml  # PyYAML (already a dependency of transformers)

    return yaml.safe_load(text) or {}


def _parse_override(item: str) -> tuple[str, Any]:
    """``"lr=1e-5"`` -> ``("lr", "1e-5")``; JSON values (lists, null, true) are decoded."""
    if "=" not in item:
        raise ValueError(f"--set expects key=value, got {item!r}")
    key, raw = item.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, cls: type[LLMConfig] = LLMConfig
) -> LLMConfig:
    """Defaults <- config file <- ``--set key=value`` overrides, then validated.

    ``cls`` is the config class to build: ``LLMConfig`` for SFT/generation,
    ``GRPOConfig`` for ``kgt.llm.grpo`` (so an RL-only key in an SFT config is
    still reported as unknown).
    """
    values: dict[str, Any] = {}
    if path is not None:
        values.update(_read_file(Path(path)))
    for item in overrides or []:
        key, value = _parse_override(item)
        values[key] = value

    defaults = {f.name: getattr(cls(), f.name) for f in fields(cls)}
    unknown = sorted(set(values) - set(defaults))
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    cfg = cls(**{k: _coerce(k, v, defaults[k]) for k, v in values.items()})
    cfg.validate()
    return cfg
