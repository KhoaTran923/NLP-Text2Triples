"""GRPO: reinforcement learning that optimises the per-sample triple F1 directly.

    python -m kgt.llm.grpo --config configs/llm/e_grpo_v2_qwen3_4b.yaml     # GRPO v2 on fit (the final model: notebook F2)
    python -m kgt.llm.grpo --config configs/llm/smoke_tiny_grpo.yaml       # CPU, seconds

SFT teaches the model to copy one gold string token by token. The metric,
however, is a *set* F1: the order of the triples is free and an answer is
either in the gold set or not. GRPO (Group Relative Policy Optimization, Shao
et al. 2024, "DeepSeekMath", section 4.1) trains on the metric itself, starting
from the SFT LoRA adapter (``init_adapter``). One step:

1. **Prompts.** ``P`` prompts (the SFT prompt, without thinking) from the train
   pool; a share ``hard_fraction`` comes from prompts the start model does not
   solve perfectly with greedy decoding (``screen_samples``). Each
   entity written verbatim in a prompt is renamed with probability
   ``entity_swap_rate``, consistently in the text and the gold triples
   (``kgt.augment``, train-only vocabulary).
2. **Rollouts.** The current model *samples* ``G`` answers per prompt at
   temperature 1 with no top-k/top-p filter (its own distribution). A batch stops
   at ``1.25 x`` its longest gold answer + 16 tokens.
3. **Reward.** Every answer is parsed and scored with the project's metric code
   (``kgt.eval``): ``r = w_triple F1_triple + w_pair F1_(s,o) + w_pred F1_pred
   - w_dup dup_rate - w_overgen overgen_ratio``; an unparsable answer gets
   ``unparse_reward``. GRPO v2 uses 0.85 / 0.15 / 0 / 0.15 / 0.10 and -0.2.
4. **Advantage.** Inside a group: ``A_i = r_i - mean(r)`` (``adv_norm="none"``,
   Dr. GRPO, Liu et al. 2025) or ``(r_i - mean(r)) / (std(r) + 1e-4)``
   (``"std"``, the paper). A group whose rewards are all equal carries no
   signal; with ``dynamic_sampling`` (DAPO, Yu et al. 2025) such prompts are
   replaced by fresh ones for up to ``max_resample_rounds`` rounds.
5. **Update.** One optimizer step on ``loss = -sum_i A_i * log pi(o_i) / N``
   (``N`` = generated tokens of the step; ``log pi(o_i)`` sums the log-probabilities
   of the generated tokens, EOS included, prompt and padding excluded), plus
   ``kl_beta`` times the exact per-position KL to the start (SFT) policy.

One update per batch of rollouts means the policy that is updated is the policy
that sampled, so the probability ratio of PPO/GRPO is exactly 1 and its clipping
never acts: the gradient of the paper's objective (eq. 3) reduces to the plain
policy gradient above. Differences from the paper: one token mean over the step
instead of ``1/|o_i|`` per answer, and an exact KL instead of the sampled-token
estimator.

Greedy evaluation runs through the same code as SFT (``evaluate_all``) at step
0 (= the SFT start point, the same-run baseline), every ``eval_every`` steps and
at the end. The reported and saved checkpoint is the best one on the first eval
set (val); val_hard is only read, never used for selection.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import random
import shutil
import time
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch

from kgt.augment import EntitySwapper
from kgt.data import Sample, load_samples
from kgt.eval import normalize_set, sample_f1

from .config import GRPOConfig, load_config
from .format import decode_ids, encode_prompt
from .generate import add_wall_time, append_result, describe_run, evaluate, evaluate_all, generate_batch
from .modeling import (
    autocast,
    get_device,
    is_seq2seq,
    limit_gpu_memory,
    load_model_and_tokenizer,
    make_grad_scaler,
    make_optimizer,
)
from .sft import IGNORE, collate, pick_train_samples, save_model

# reward_fn(sample, parsed triples or None, raw output text) -> (reward, triple F1)
RewardFn = Callable[[Sample, "list[tuple[str, str, str]] | None", str], "tuple[float, float]"]


# --------------------------------------------------------------------------- #
# Reward and advantage
# --------------------------------------------------------------------------- #
def sample_reward(gold, pred, cfg: GRPOConfig) -> tuple[float, float]:
    """``(reward, triple F1)`` of one answer against the gold triples of its text.

    All three F1 parts go through ``kgt.eval`` (same normalisation and the same
    per-sample F1 as the reported metric), so the reward cannot drift away from
    what is evaluated:

    * full triples ``(s, p, o)``: the metric itself;
    * ``(s, o)`` pairs: credit for finding the right entities with a wrong predicate;
    * predicates: credit for the right relation attached to a wrong entity.

    Optional penalties (off by default, ``0.0``):

    * ``reward_w_dup`` penalizes duplicate triples in the raw parsed output via
      ``dup_rate = 1 - len(pred_set) / max(len(pred), 1)``;
    * ``reward_w_overgen`` penalizes over-generation via
      ``over_gen_ratio = max(0, len(pred_set) - len(gold_set)) / max(len(gold_set), 1)``.

    ``pred is None`` (nothing parsable) gets ``cfg.unparse_reward``.
    """
    if pred is None:
        return cfg.unparse_reward, 0.0
    pred_list = list(pred)
    gold_set, pred_set = normalize_set(gold), normalize_set(pred_list)
    f1 = sample_f1(gold_set, pred_set)
    pair_f1 = sample_f1(frozenset((s, o) for s, _, o in gold_set), frozenset((s, o) for s, _, o in pred_set))
    pred_f1 = sample_f1(frozenset(p for _, p, _ in gold_set), frozenset(p for _, p, _ in pred_set))
    reward = cfg.reward_w_triple * f1 + cfg.reward_w_pair * pair_f1 + cfg.reward_w_pred * pred_f1
    if cfg.reward_w_dup > 0.0:
        dup_rate = (1.0 - len(pred_set) / max(len(pred_list), 1)) if pred_list else 0.0
        reward -= cfg.reward_w_dup * dup_rate
    if cfg.reward_w_overgen > 0.0:
        over_gen_ratio = max(0, len(pred_set) - len(gold_set)) / max(len(gold_set), 1)
        reward -= cfg.reward_w_overgen * over_gen_ratio
    return reward, f1


def group_advantages(
    rewards: torch.Tensor, eps: float = 1e-4, adv_norm: str = "std"
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rewards [P, G]`` -> ``(advantages [P, G], has_signal [P])``.

    * ``adv_norm="std"`` (Shao et al., 2024): ``A = (r - group mean) / (group std + eps)``.
    * ``adv_norm="none"`` (Dr. GRPO, Liu et al., 2025): ``A = r - group mean`` (avoids
      amplifying tiny reward differences on easy prompts).

    A group whose rewards are all equal has std 0 and tells nothing about which
    answer to prefer; its advantages are set to exactly 0 (no gradient).
    """
    if adv_norm not in ("std", "none"):
        raise ValueError(f"adv_norm must be 'std' or 'none', got {adv_norm!r}")
    rewards = rewards.to(torch.float64)
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    has_signal = std[:, 0] > 1e-8
    advantages = (rewards - mean) if adv_norm == "none" else (rewards - mean) / (std + eps)
    advantages[~has_signal] = 0.0
    return advantages, has_signal


# --------------------------------------------------------------------------- #
# Rollouts
# --------------------------------------------------------------------------- #
def sample_rollouts(
    model, tokenizer, prompts: Sequence[Sequence[int]], cfg: GRPOConfig, device, precision: str,
    max_new_tokens: int, chunk: int,
) -> tuple[list[dict], int]:
    """Sample ``cfg.group_size`` answers per prompt; returns ``(outputs, chunk)``.

    ``outputs`` holds the ``generate_batch`` dicts, group after group: entries
    ``g*G .. g*G+G-1`` answer prompt ``g``. Generation is the ordinary batched
    one (left padding, KV cache), only with sampling switched on. ``chunk`` is
    the number of sequences generated at once; it is halved on out-of-memory and
    the (possibly smaller) value is returned for the next step.
    """
    sampling = dataclasses.replace(
        cfg, do_sample=True, max_new_tokens=max_new_tokens,
        temperature=1.0, top_p=1.0, top_k=0,      # the model's own distribution (top_k=0: no filter)
    )
    repeated = [prompt for prompt in prompts for _ in range(cfg.group_size)]
    outputs: list[dict] = []
    while len(outputs) < len(repeated):
        batch = repeated[len(outputs) : len(outputs) + chunk]
        try:
            outputs.extend(generate_batch(model, tokenizer, batch, sampling, device, precision))
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            torch.cuda.empty_cache()
            print(f"[grpo] rollouts ran out of GPU memory, retrying with {chunk} sequences at a time")
    return outputs, chunk


def rollout_example(prompt_ids: Sequence[int], out: dict, seq2seq: bool) -> dict[str, list[int]]:
    """A sampled answer as a training example in the format of ``sft.collate``.

    The "labels" are the generated tokens: the answer plus the EOS the model
    produced (no EOS if the answer was cut off by the token limit). Same layout
    as an SFT example, with the sampled answer in place of the gold answer::

        decoder-only : input_ids = prompt + answer + EOS, labels = -100 ... -100 + answer + EOS
        seq2seq      : input_ids = prompt (encoder),      labels = answer + EOS (decoder)
    """
    generated = list(out["ids"]) + ([] if out["hit_max"] else [out["stop_token"]])
    if seq2seq:
        return {"input_ids": list(prompt_ids), "labels": generated}
    return {"input_ids": list(prompt_ids) + generated, "labels": [IGNORE] * len(prompt_ids) + generated}


# --------------------------------------------------------------------------- #
# Log-probability of the sampled answers under the current weights
# --------------------------------------------------------------------------- #
def answer_logits(model, batch: dict[str, torch.Tensor], device, precision: str):
    """Teacher-forced logits at the positions that predict a generated token.

    Returns ``(logits [N, V] float32, targets [N], owner [N])`` where ``N`` is
    the number of generated tokens in the batch and ``owner[n]`` is the row
    (sequence) token ``n`` belongs to. Only these ``N`` rows of the logits are
    kept: the positions of the prompt and of the padding are dropped *before*
    the softmax, which keeps the float32 copy small (the vocabulary has 150k
    entries) and makes it impossible for padding to enter the loss.
    """
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    with autocast(device, precision):
        if is_seq2seq(model):
            # T5 builds the decoder input by shifting the labels right: logits[t] predicts labels[t].
            logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).logits
            targets = labels
        else:
            # Decoder-only: the logits at position t predict the token at position t + 1.
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
            targets = labels[:, 1:]
    keep = targets != IGNORE
    owner = keep.nonzero()[:, 0]
    return logits[keep].float(), targets[keep], owner


def pack_by_tokens(lengths: Sequence[int], budget: int) -> list[list[int]]:
    """Group sequence indices into micro-batches of at most ``budget`` *padded* tokens.

    Memory of a forward + backward pass grows with ``rows x longest row``, so the
    micro-batches are limited by that product instead of by a fixed number of
    rows. Longest sequences first: similar lengths share a batch (little
    padding) and the most expensive batch runs first, so an out-of-memory error
    appears immediately. A single sequence longer than the budget gets its own batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        # current[0] is the longest row of the batch being filled
        if current and (len(current) + 1) * lengths[current[0]] > budget:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


@contextlib.contextmanager
def reference_weights(params: Sequence[torch.nn.Parameter], reference: Sequence[torch.Tensor]):
    """Temporarily put the start-of-training weights back (for the KL term).

    The reference policy of the KL penalty is the model RL started from, i.e.
    the SFT model. (Switching the LoRA adapter off would give the *pretrained*
    model, which cannot do the task at all, so that is not the reference.)
    Only the trainable tensors differ, so swapping them in and out is cheap.
    """
    current = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, ref in zip(params, reference):
            p.copy_(ref)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, cur in zip(params, current):
                p.copy_(cur)


# --------------------------------------------------------------------------- #
# One policy-gradient step
# --------------------------------------------------------------------------- #
def _accumulate_gradients(
    model, examples, weights: Sequence[float], chosen: Sequence[int], cost: Sequence[int],
    cfg: GRPOConfig, device, precision: str, pad_id: int, budget: int, scaler,
    params, reference, kl_tokens: int,
) -> dict:
    """Forward + backward over the chosen sequences in micro-batches; gradients add up in ``.grad``.

    The loss of the step is a sum over tokens, ``-sum_n w[owner(n)] * log pi(token_n)``,
    so back-propagating micro-batch by micro-batch gives exactly the gradient of
    the whole batch while only one micro-batch is in memory at a time.
    """
    seq2seq = is_seq2seq(model)
    loss_sum = kl_sum = logp_sum = 0.0
    n_tokens = n_padded = 0
    for local in pack_by_tokens([cost[i] for i in chosen], budget):
        rows = [chosen[j] for j in local]
        batch = collate([examples[i] for i in rows], pad_id, seq2seq)

        ref_logp = None
        if reference is not None:                      # same input through the start policy, no gradient
            with torch.no_grad(), reference_weights(params, reference):
                ref_logits, _, _ = answer_logits(model, batch, device, precision)
                ref_logp = torch.log_softmax(ref_logits, dim=-1)
                del ref_logits

        logits, targets, owner = answer_logits(model, batch, device, precision)
        # log-softmax in float32 (bf16 has 8 bits of mantissa: too coarse for log-probabilities).
        logp = torch.log_softmax(logits, dim=-1)
        token_logp = logp.gather(1, targets[:, None])[:, 0]                      # [N] log pi(generated token)
        token_weight = torch.tensor([weights[i] for i in rows], dtype=torch.float32, device=device)[owner]
        loss = -(token_weight * token_logp).sum()

        if ref_logp is not None:
            # Exact KL(pi || pi_start) at every generated position, averaged over those positions.
            kl = (logp.exp() * (logp - ref_logp)).sum(dim=-1).sum() / kl_tokens
            loss = loss + cfg.kl_beta * kl
            kl_sum += float(kl.detach())

        if not torch.isfinite(loss):
            raise RuntimeError(f"GRPO loss is {loss.item()} (precision={precision}); try precision=fp32 or a lower lr")
        scaler.scale(loss).backward()
        loss_sum += float(loss.detach())
        logp_sum += float(token_logp.detach().sum())
        n_tokens += int(targets.numel())
        n_padded += int(batch["input_ids"].numel())
    return {"loss": loss_sum, "kl": kl_sum, "logp_sum": logp_sum, "n_tokens": n_tokens, "n_padded": n_padded}


def policy_update(
    model, optimizer, scaler, examples: Sequence[dict[str, list[int]]], advantages: Sequence[float],
    cfg: GRPOConfig, device, precision: str, pad_id: int, budget: int,
    reference: Sequence[torch.Tensor] | None = None,
) -> dict:
    """One optimizer step from one batch of rollouts. Returns statistics (``budget`` may have been halved).

    ``examples[i]`` is a sampled answer (``rollout_example``) and
    ``advantages[i]`` its advantage. Sequences with advantage 0 (groups without
    signal) have zero gradient and are not even run through the model, unless
    the KL term is on (it applies to every sequence).
    """
    assert not model.training, "GRPO updates run in eval mode: dropout would change the policy that sampled"
    seq2seq = is_seq2seq(model)
    params = [p for p in model.parameters() if p.requires_grad]
    n_generated = [sum(1 for label in ex["labels"] if label != IGNORE) for ex in examples]

    # Weight of every token of answer i in the loss: one mean over all generated tokens of the step.
    total = max(sum(n_generated), 1)
    weights = [a / total for a in advantages]

    use_kl = cfg.kl_beta > 0 and reference is not None
    chosen = [i for i, a in enumerate(advantages) if use_kl or a != 0.0]
    stats = {"updated": False, "loss": 0.0, "kl": 0.0, "nll": float("nan"), "grad_norm": 0.0,
             "n_updated_sequences": len(chosen), "update_tokens": budget}
    if not chosen:                    # every group had identical rewards: nothing to learn from this batch
        return stats

    cost = [len(ex["input_ids"]) + (len(ex["labels"]) if seq2seq else 0) for ex in examples]
    kl_tokens = max(sum(n_generated[i] for i in chosen), 1)
    while True:
        optimizer.zero_grad(set_to_none=True)
        out_of_memory = False
        try:
            done = _accumulate_gradients(
                model, examples, weights, chosen, cost, cfg, device, precision, pad_id, budget, scaler,
                params, reference if use_kl else None, kl_tokens,
            )
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True      # handled below, after the failed call's tensors are released
        if not out_of_memory:
            break
        if budget <= 256:
            raise RuntimeError("GRPO update does not fit in GPU memory even with update_tokens=256")
        budget //= 2
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(f"[grpo] update ran out of GPU memory, retrying with update_tokens={budget}")

    scaler.unscale_(optimizer)                                       # clip real gradient values
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    stats.update(
        updated=True, loss=done["loss"], kl=done["kl"], grad_norm=float(grad_norm), update_tokens=budget,
        # Mean -log pi of the sampled tokens = an estimate of the policy's entropy per token
        # (on the sequences that were forwarded). Falling towards 0 = the policy is becoming deterministic.
        nll=-done["logp_sum"] / max(done["n_tokens"], 1),
        n_forward_tokens=done["n_padded"],
    )
    return stats


# --------------------------------------------------------------------------- #
# Which prompts to train on
# --------------------------------------------------------------------------- #
class PromptSampler:
    """Hands out the prompt indices of each step.

    * Every draw comes from the "hard" list (prompts the start model does not
      solve perfectly with greedy decoding) with probability ``hard_fraction``,
      otherwise from the whole pool. Both are cycled in shuffled order, so no
      prompt repeats before the others had their turn.
    * Prompts of similar gold-answer length share a step:
      a batch of rollouts runs until its longest answer is finished, so mixing
      short and long answers wastes decoding steps. Four steps' worth of
      prompts are drawn, sorted by length, cut into four batches and those are
      handed out in random order. Every drawn prompt is used exactly once, so
      the bucketing does not change which prompts are trained on.
    """

    WINDOW = 4   # steps drawn and sorted together

    def __init__(self, gold_lengths: Sequence[int], hard: Sequence[int], cfg: GRPOConfig, rng: random.Random):
        self.gold_lengths = gold_lengths
        self.per_step = min(cfg.prompts_per_step, len(gold_lengths))
        self.hard_fraction = cfg.hard_fraction if hard else 0.0
        self.rng = rng
        self._general = self._cycle(list(range(len(gold_lengths))))
        self._hard = self._cycle(list(hard))
        self._queue: list[list[int]] = []

    def _cycle(self, indices: list[int]) -> Iterator[int]:
        while indices:
            self.rng.shuffle(indices)
            yield from indices

    def next_batch(self) -> list[int]:
        if not self._queue:
            want = min(self.per_step * self.WINDOW, len(self.gold_lengths))
            picked: dict[int, None] = {}             # insertion-ordered set: no prompt twice in one window
            while len(picked) < want:
                source = self._hard if self.rng.random() < self.hard_fraction else self._general
                picked[next(source)] = None
            indices = sorted(picked, key=lambda i: self.gold_lengths[i])
            self._queue = [indices[k : k + self.per_step] for k in range(0, len(indices), self.per_step)]
            self.rng.shuffle(self._queue)
        return self._queue.pop()


def screen_hard_prompts(
    model, tokenizer, pool: Sequence[Sample], cfg: GRPOConfig, device, precision: str, rng: random.Random
) -> tuple[list[int], dict]:
    """Greedy-decode ``cfg.screen_samples`` pool prompts with the start model; return the imperfect ones.

    On a prompt the model already answers perfectly, sampling mostly reproduces
    the right answer and RL can only make the model more certain of it. The
    prompts where greedy decoding is wrong are where RL can change the output.
    As a by-product this measures the F1 of the start model on its own training
    data (the train/val gap).
    """
    if cfg.screen_samples <= 0 or cfg.hard_fraction <= 0:
        return [], {}
    indices = rng.sample(range(len(pool)), min(cfg.screen_samples, len(pool)))
    metrics, rows = evaluate(model, tokenizer, [pool[i] for i in indices], cfg, device, precision)
    hard = [i for i, row in zip(indices, rows) if sample_reward(pool[i].triples, row["pred"], cfg)[1] < 1.0]
    print(f"[screen] n={len(indices)} greedy micro_f1={metrics['micro_f1']:.4f} "
          f"exact={metrics['exact_set_acc']:.3f} -> {len(hard)} hard prompts")
    info = {"screen_n": len(indices), "screen_micro_f1": metrics["micro_f1"],
            "screen_exact_set_acc": metrics["exact_set_acc"], "n_hard": len(hard)}
    return hard, info


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def _mean(records: Sequence[dict], key: str) -> float:
    values = [r[key] for r in records if r[key] == r[key]]     # x == x is False only for NaN
    return sum(values) / len(values) if values else float("nan")


def train_grpo(
    model, tokenizer, pool: Sequence[Sample], cfg: GRPOConfig, device, precision: str,
    hard: Sequence[int] = (), reward_fn: RewardFn | None = None, log_path: Path | None = None,
    on_eval: Callable[[int], None] | None = None,
) -> dict:
    """Run GRPO on ``model`` in place and return training statistics.

    ``on_eval(step)`` is called every ``cfg.eval_every`` steps and after the last
    step (also when ``max_minutes`` stops the run). Like in ``sft.train`` the
    time it takes does not count towards ``max_minutes`` / ``train_minutes``.
    """
    spec = cfg.prompt_spec()
    seq2seq = is_seq2seq(model)
    if reward_fn is None:
        def reward_fn(sample, pred, text):
            return sample_reward(sample.triples, pred, cfg)

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("nothing to train: no parameter requires grad")
    optimizer = make_optimizer(params, cfg, device)
    scaler = make_grad_scaler(device, precision)
    # The start policy, kept only when the KL term is on (LoRA: a few tens of MB).
    reference = [p.detach().clone() for p in params] if cfg.kl_beta > 0 else None

    # Gold answer length in tokens (+1 for EOS): used to bucket prompts and to cap the rollouts.
    answers = [spec.answer(s.triples) for s in pool]
    gold_lengths = [len(ids) + 1 for ids in tokenizer(answers, add_special_tokens=False).input_ids]
    sampler = PromptSampler(gold_lengths, hard, cfg, random.Random(cfg.seed))
    hard_set = set(hard)
    # Build EntitySwapper strictly on the training pool (never on val/val_hard/test).
    swapper = EntitySwapper(pool, seed=cfg.seed) if cfg.entity_swap_rate > 0.0 else None

    # Eval mode for the whole run: the update must score the answers with the very
    # policy that sampled them, and LoRA dropout (train mode) would change it.
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log_file = open(log_path, "w", encoding="utf-8") if log_path else None
    records: list[dict] = []
    chunk, budget = cfg.gen_batch_size, cfg.update_tokens
    peak_vram, stopped_early, last_eval_step = 0.0, False, 0
    start = time.time()

    def pause_for_eval(step: int) -> None:
        nonlocal start, peak_vram, last_eval_step
        if device.type == "cuda":          # read the peak before the evaluation resets the counter
            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 2**30)
        if on_eval is not None:
            paused = time.time()
            on_eval(step)
            model.eval()
            start += time.time() - paused  # the clock only runs while training
        last_eval_step = step

    def rollout_and_score(batch_indices: Sequence[int]) -> tuple[list[dict], int]:
        """Generate G rollouts per prompt, score them, and compute per-group advantages."""
        nonlocal chunk
        batch_samples = [
            swapper.swap(pool[i], cfg.entity_swap_rate) if swapper is not None else pool[i]
            for i in batch_indices
        ]
        batch_prompts = [encode_prompt(tokenizer, s.text, spec) for s in batch_samples]
        # An answer far longer than the longest gold answer of the batch is wrong anyway;
        # cutting it there keeps one rambling sample from holding up the whole batch.
        if swapper is not None:
            max_gold = max(
                len(tokenizer(spec.answer(s.triples), add_special_tokens=False).input_ids) + 1
                for s in batch_samples
            )
        else:
            max_gold = max(gold_lengths[i] for i in batch_indices)
        batch_limit = min(cfg.max_new_tokens, int(1.25 * max_gold) + 16)
        batch_outputs, chunk = sample_rollouts(
            model, tokenizer, batch_prompts, cfg, device, precision, batch_limit, chunk
        )
        groups: list[dict] = []
        for g, (idx, sample, prompt) in enumerate(zip(batch_indices, batch_samples, batch_prompts)):
            g_outs = batch_outputs[g * cfg.group_size : (g + 1) * cfg.group_size]
            g_rewards, g_f1s, g_examples = [], [], []
            for out in g_outs:
                text = decode_ids(tokenizer, out["ids"])
                pred = spec.parse(text)
                reward, f1 = reward_fn(sample, pred, text)
                out["parsed"] = pred is not None
                g_rewards.append(float(reward))
                g_f1s.append(float(f1))
                g_examples.append(rollout_example(prompt, out, seq2seq))
            groups.append({
                "index": idx, "sample": sample, "outputs": g_outs,
                "rewards": g_rewards, "f1s": g_f1s, "examples": g_examples,
            })
        adv_mat, sig_vec = group_advantages(
            torch.tensor([gr["rewards"] for gr in groups], dtype=torch.float64),
            adv_norm=cfg.adv_norm,
        )
        for g, gr in enumerate(groups):
            gr["advantages"] = adv_mat[g].tolist()
            gr["has_signal"] = bool(sig_vec[g].item())
        return groups, batch_limit

    step = 0
    for step in range(1, cfg.steps + 1):
        # ---- 1-3. rollouts, rewards, advantages (+ optional DAPO dynamic sampling) ----
        tic = time.perf_counter()
        indices = sampler.next_batch()
        groups, limit = rollout_and_score(indices)
        resample_rounds = 0
        if cfg.dynamic_sampling and cfg.max_resample_rounds > 0:
            dead = [pos for pos, gr in enumerate(groups) if not gr["has_signal"]]
            while dead and resample_rounds < cfg.max_resample_rounds:
                resample_rounds += 1
                extra_indices: list[int] = []
                while len(extra_indices) < len(dead):
                    extra_batch = sampler.next_batch()
                    if not extra_batch:
                        break
                    extra_indices.extend(extra_batch)
                extra_indices = extra_indices[: len(dead)]
                if not extra_indices:
                    break
                extra_groups, extra_limit = rollout_and_score(extra_indices)
                limit = max(limit, extra_limit)
                for gr in extra_groups:
                    if gr["has_signal"] and dead:
                        groups[dead.pop(0)] = gr
        rollout_seconds = time.perf_counter() - tic

        indices = [gr["index"] for gr in groups]
        samples = [gr["sample"] for gr in groups]
        outputs = [out for gr in groups for out in gr["outputs"]]
        rewards = [r for gr in groups for r in gr["rewards"]]
        f1s = [f for gr in groups for f in gr["f1s"]]
        examples = [ex for gr in groups for ex in gr["examples"]]
        flat_advantages = [a for gr in groups for a in gr["advantages"]]
        has_signal = torch.tensor([gr["has_signal"] for gr in groups], dtype=torch.bool)

        # ---- 4. one policy-gradient step ----------------------------------------
        lr = cfg.lr * min(1.0, step / max(cfg.warmup_steps, 1))          # linear warm-up, then constant
        for group in optimizer.param_groups:
            group["lr"] = lr
        tic = time.perf_counter()
        update = policy_update(
            model, optimizer, scaler, examples, flat_advantages, cfg, device, precision,
            tokenizer.pad_token_id, budget, reference,
        )
        budget = update["update_tokens"]
        update_seconds = time.perf_counter() - tic

        # ---- log -------------------------------------------------------------------
        minutes = (time.time() - start) / 60
        n = len(outputs)
        record = {
            "step": step,
            "reward": sum(rewards) / n,
            "f1": sum(f1s) / n,                                           # plain per-sample triple F1 of the rollouts
            "signal": float(has_signal.double().mean()),                  # share of groups with unequal rewards
            "len": sum(o["n_tokens"] for o in outputs) / n,
            "unparse": sum(not o["parsed"] for o in outputs) / n,
            "hit_max": sum(o["hit_max"] for o in outputs) / n,
            "loss": update["loss"], "kl": update["kl"], "nll": update["nll"], "grad_norm": update["grad_norm"],
            "lr": lr, "n_prompts": len(samples), "max_new_tokens": limit,
            "n_hard": sum(i in hard_set for i in indices), "resample_rounds": resample_rounds,
            "rollout_seconds": rollout_seconds, "update_seconds": update_seconds, "minutes": minutes,
        }
        records.append(record)
        if log_file:
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
        if step % cfg.log_every == 0 or step == cfg.steps:
            window = records[-cfg.log_every:]
            eta = min(minutes / step * (cfg.steps - step), max(cfg.max_minutes - minutes, 0.0))
            print(f"[grpo] step {step}/{cfg.steps} reward={_mean(window, 'reward'):.4f} f1={_mean(window, 'f1'):.4f} "
                  f"signal={_mean(window, 'signal'):.2f} len={_mean(window, 'len'):.1f} "
                  f"unparse={_mean(window, 'unparse'):.3f} hit_max={_mean(window, 'hit_max'):.3f} "
                  f"loss={_mean(window, 'loss'):+.4f} nll={_mean(window, 'nll'):.3f} kl={_mean(window, 'kl'):.4f} "
                  f"lr={lr:.1e} roll={_mean(window, 'rollout_seconds'):.1f}s upd={_mean(window, 'update_seconds'):.1f}s "
                  f"{minutes:.1f} min, about {eta:.1f} min left")

        # ---- evaluation / time budget -----------------------------------------------
        stopped_early = minutes > cfg.max_minutes and step < cfg.steps
        if stopped_early:
            print(f"[grpo] stopped by max_minutes={cfg.max_minutes} at step {step}/{cfg.steps}")
        if step % cfg.eval_every == 0 or step == cfg.steps or stopped_early:
            pause_for_eval(step)
        if stopped_early:
            break

    if log_file:
        log_file.close()
    if device.type == "cuda":
        peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 2**30)
    seconds = time.time() - start
    edge = max(1, min(20, len(records) // 2))        # "first"/"last" = mean over this many steps
    return {
        "train_minutes": seconds / 60,
        "train_steps": step,
        "steps_done": step,
        "train_total_steps": cfg.steps,
        "train_stopped_early": stopped_early,
        "train_loss_last": _mean(records[-edge:], "loss"),
        "train_peak_vram_gb": peak_vram,
        "grpo_reward_first": _mean(records[:edge], "reward"),
        "grpo_reward_last": _mean(records[-edge:], "reward"),
        "grpo_f1_first": _mean(records[:edge], "f1"),
        "grpo_f1_last": _mean(records[-edge:], "f1"),
        "grpo_signal_mean": _mean(records, "signal"),
        "grpo_unparse_last": _mean(records[-edge:], "unparse"),
        "grpo_len_first": _mean(records[:edge], "len"),
        "grpo_len_last": _mean(records[-edge:], "len"),
        "grpo_nll_first": _mean(records[:edge], "nll"),
        "grpo_nll_last": _mean(records[-edge:], "nll"),
        "grpo_rollout_seconds": _mean(records, "rollout_seconds"),
        "grpo_update_seconds": _mean(records, "update_seconds"),
        "grpo_update_tokens": budget,
        # The reward curve, one point per eval_every steps (the full curve is in train_log.jsonl).
        "grpo_curve": [
            {"step": records[min(k + cfg.eval_every, len(records)) - 1]["step"],
             **{key: _mean(records[k : k + cfg.eval_every], key) for key in ("reward", "f1", "signal", "len", "unparse")}}
            for k in range(0, len(records), cfg.eval_every)
        ],
        "last_eval_step": last_eval_step,
    }


# --------------------------------------------------------------------------- #
# One experiment
# --------------------------------------------------------------------------- #
def load_policy(cfg: GRPOConfig, device, tiny_corpus):
    """Model + tokenizer with the weights RL starts from; returns ``(model, tokenizer, precision)``.

    With ``init_adapter`` the pretrained model is loaded frozen (half precision
    on a GPU) and the SFT LoRA adapter is attached *trainable*: RL continues to
    train the same low-rank matrices SFT produced. Without it, the model is
    prepared exactly as for SFT (fresh LoRA adapter, or all weights for
    ``method: full``, e.g. ``model`` = a folder with fully fine-tuned weights).
    """
    if not cfg.init_adapter:
        return load_model_and_tokenizer(cfg, device, tiny_corpus)
    from peft import PeftModel

    base_only = dataclasses.replace(cfg, method="none")      # no fresh adapter: the saved one is loaded instead
    model, tokenizer, precision = load_model_and_tokenizer(base_only, device, tiny_corpus)
    model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
    return model.to(device), tokenizer, precision


def _json_safe(value):
    """NaN -> None, recursively: ``NaN`` is not valid JSON and breaks strict readers of the results file."""
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


_HISTORY_KEYS = ("micro_f1", "micro_p", "micro_r", "exact_set_acc", "unparse_rate", "avg_gen_tokens")


def run(cfg: GRPOConfig) -> dict:
    started = time.time()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)          # also fixes the random weights of a tiny:* model, as in sft.run
    device = get_device()
    limit_gpu_memory(cfg, device)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: the prompt pool is the fit part of train (val-hard categories stay unseen) ----
    train_all = load_samples("train")
    pool = pick_train_samples(cfg, train_all)

    # ---- model ----------------------------------------------------------------------------
    model, tokenizer, precision = load_policy(cfg, device, [s.text for s in train_all[:2000]])
    result = describe_run(cfg, model, device, precision)
    result.update(algo="grpo", init_adapter=cfg.init_adapter, train_split=cfg.train_split, n_train=len(pool))
    print(f"[model] {cfg.model} init_adapter={cfg.init_adapter} method={cfg.method} params={result['n_params']:,} "
          f"trainable={result['n_trainable']:,} precision={precision} device={result['gpu']}")
    print(f"[grpo] pool={len(pool)} ({cfg.train_split}) steps={cfg.steps} prompts/step={cfg.prompts_per_step} "
          f"group={cfg.group_size} lr={cfg.lr} kl_beta={cfg.kl_beta} "
          f"adv_norm={cfg.adv_norm} dynamic_sampling={cfg.dynamic_sampling} "
          f"entity_swap_rate={cfg.entity_swap_rate}")

    # ---- evaluation: greedy, same code and same sample ids as SFT; best step on val is kept ----
    select_key = f"{cfg.eval_sets[0]}_micro_f1"
    history: list[dict] = []
    best: dict = {}

    def on_eval(step: int) -> None:
        metrics = evaluate_all(model, tokenizer, cfg, device, precision, train_all, out_dir / f"step_{step}")
        history.append({"step": step, **{k: v for k, v in metrics.items() if k.endswith(_HISTORY_KEYS)}})
        # Strictly better only: at a tie the earlier step (in the end: the SFT start) is kept.
        if not best or metrics[select_key] > best["metrics"][select_key]:
            best.update(step=step, metrics=metrics)
            if cfg.save_model:
                save_model(model, tokenizer, cfg, out_dir)       # overwrites the previous best
        print(f"[select] step {step}: {select_key}={metrics[select_key]:.4f} "
              f"(best so far: step {best['step']}, {best['metrics'][select_key]:.4f}; "
              f"start: {history[0][select_key]:.4f})")

    def finish(error: str | None = None) -> None:
        """Write the result line from whatever has been measured so far."""
        result.update(best["metrics"])                               # headline numbers = best step on val
        result.update(best_step=best["step"], selected_on=select_key, eval_history=history)
        for key, value in history[0].items():                        # step 0 = the start (SFT) model
            if key != "step":
                result[f"start_{key}"] = value
        for key, value in history[-1].items():                       # last evaluated step
            result[f"final_{key}"] = value
        if error:
            result["error"] = error
        for path in (out_dir / f"step_{best['step']}").iterdir():    # predictions of the reported step
            shutil.copy(path, out_dir / path.name)
        add_wall_time(result, started)
        append_result(cfg, _json_safe(result))

    on_eval(0)
    try:
        hard, screen_info = screen_hard_prompts(model, tokenizer, pool, cfg, device, precision, random.Random(cfg.seed))
        result.update(screen_info)
        result.update(train_grpo(
            model, tokenizer, pool, cfg, device, precision, hard=hard,
            log_path=out_dir / "train_log.jsonl", on_eval=on_eval,
        ))
    except (Exception, KeyboardInterrupt) as exc:
        # Do not lose the evaluations (and the saved best adapter) of a run that dies half-way.
        finish(error=repr(exc))
        raise
    finish()
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML or JSON config file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    args = parser.parse_args(argv)
    run(load_config(args.config, args.set, cls=GRPOConfig))


if __name__ == "__main__":
    main()
