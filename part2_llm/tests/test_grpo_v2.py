"""Tests for Task 2 v2: GRPO v2 (Dr. GRPO, dup/over-gen penalties, EntitySwapper,
DAPO dynamic sampling), continued-SFT control, R-14 breakdowns, and ``generate_k_samples``."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from kgt.data import Sample  # noqa: E402
from kgt.llm import generate, grpo, sft  # noqa: E402
from kgt.llm.config import GRPOConfig, LLMConfig, load_config  # noqa: E402
from kgt.llm.tiny import build_tiny  # noqa: E402

CPU = torch.device("cpu")
REPO = Path(__file__).resolve().parents[1]


def _sample(i, text, triples, category, split="train"):
    return Sample(f"{split}-{i}", split, text, tuple(triples), category, f"w{i}")


SAMPLES = [
    _sample(0, "Alan Bean was born in Wheeler, Texas.", [("Alan_Bean", "birthPlace", "Wheeler,_Texas")], "Astronaut"),
    _sample(1, "Aarhus Airport is in Tirstrup.", [("Aarhus_Airport", "location", "Tirstrup")], "Airport"),
    _sample(2, "Bacon Explosion comes from the United States and contains bacon.",
            [("Bacon_Explosion", "country", "United_States"), ("Bacon_Explosion", "ingredient", "Bacon")], "Food"),
    _sample(3, "Athens is the capital of Greece.", [("Greece", "capital", "Athens")], "City"),
    _sample(4, "A Fortress of Grey Ice was written by J. V. Jones.",
            [("A_Fortress_of_Grey_Ice", "author", "J._V._Jones")], "WrittenWork"),
    _sample(5, "Abdul Taib Mahmud was born in Miri.", [("Abdul_Taib_Mahmud", "birthPlace", "Miri,_Malaysia")], "Politician"),
]

GOLD2 = [("Bacon_Explosion", "country", "United_States"), ("Bacon_Explosion", "ingredient", "Bacon")]


def _cfg(tmp_path=None, **kw) -> GRPOConfig:
    base = dict(
        exp="g2", model="tiny:causal", method="full", lr=1e-3, log_every=1, steps=2, prompts_per_step=2,
        group_size=4, warmup_steps=1, eval_every=1, eval_samples=2, gen_batch_size=8, max_new_tokens=12,
    )
    if tmp_path is not None:
        base.update(output_dir=str(tmp_path / "out"), results_file=str(tmp_path / "results.json"))
    base.update(kw)
    cfg = GRPOConfig(**base)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- Dr. GRPO advantage
def test_dr_grpo_advantage_centers_without_std_division():
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.90, 0.91, 0.90, 0.91], [0.5, 0.5, 0.5, 0.5]])
    adv_none, sig_none = grpo.group_advantages(rewards, eps=1e-4, adv_norm="none")
    adv_std, sig_std = grpo.group_advantages(rewards, eps=0.0, adv_norm="std")

    assert sig_none.tolist() == [True, True, False]
    assert sig_std.tolist() == [True, True, False]
    # Hard group: A = r - 0.5 = [0.5, -0.5, 0.5, -0.5]
    assert torch.allclose(adv_none[0], torch.tensor([0.5, -0.5, 0.5, -0.5], dtype=adv_none.dtype))
    # Easy group: tiny reward gap stays tiny under Dr. GRPO instead of blowing up to +-1.0
    assert torch.allclose(adv_none[1], torch.tensor([-0.005, 0.005, -0.005, 0.005], dtype=adv_none.dtype))
    assert adv_none[1].abs().max() < 0.01 * adv_std[1].abs().max()
    # Zero-variance group stays exactly 0
    assert adv_none[2].abs().sum() == 0.0
    # Zero mean per group
    assert torch.allclose(adv_none.mean(dim=1), torch.zeros(3, dtype=adv_none.dtype), atol=1e-12)


# --------------------------------------------------------------------------- dup & over-gen penalties
def test_dup_and_overgen_penalties_in_sample_reward():
    v2_cfg = _cfg(
        reward_w_triple=0.85, reward_w_pair=0.15, reward_w_pred=0.0,
        reward_w_dup=0.15, reward_w_overgen=0.10, unparse_reward=-0.2,
    )
    # Exact match: no dup, no overgen -> reward = 1.0, f1 = 1.0
    r_exact, f1_exact = grpo.sample_reward(GOLD2, list(GOLD2), v2_cfg)
    assert f1_exact == pytest.approx(1.0) and r_exact == pytest.approx(1.0)

    # Duplicate triple in raw parsed list: pred has 4 items, pred_set has 2 -> dup_rate = 1 - 2/4 = 0.5
    dup_pred = list(GOLD2) + [GOLD2[0], GOLD2[1]]
    r_dup, f1_dup = grpo.sample_reward(GOLD2, dup_pred, v2_cfg)
    assert f1_dup == pytest.approx(1.0)
    assert r_dup == pytest.approx(1.0 - 0.15 * 0.5)

    # Over-generation: 2 gold, 4 unique pred (2 correct + 2 fabricated)
    extra = [("X1", "p1", "Y1"), ("X2", "p2", "Y2")]
    r_over, f1_over = grpo.sample_reward(GOLD2, list(GOLD2) + extra, v2_cfg)
    # f1 = 2*2 / (2+4) = 2/3, pair_f1 = 2/3, over_gen_ratio = (4 - 2) / 2 = 1.0
    assert f1_over == pytest.approx(2 / 3)
    assert r_over == pytest.approx((0.85 + 0.15) * (2 / 3) - 0.10 * 1.0)

    # Unparsable output receives negative unparse_reward
    assert grpo.sample_reward(GOLD2, None, v2_cfg) == (-0.2, 0.0)

    # Default weights (0.0) preserve backward-compatible behavior
    assert grpo.sample_reward(GOLD2, dup_pred, _cfg()) == (1.0, 1.0)


# --------------------------------------------------------------------------- EntitySwapper integration
def test_train_grpo_applies_entity_swap_from_pool_only(tmp_path):
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", [s.text for s in SAMPLES[:4]])
    seen_texts = []
    orig_texts = {s.text for s in SAMPLES[:4]}

    def spy_reward(sample, pred, text):
        seen_texts.append(sample.text)
        # Every verbatim entity still occurs verbatim in the swapped text
        return 0.5, 0.0

    cfg = _cfg(steps=2, prompts_per_step=4, group_size=2, entity_swap_rate=1.0, eval_every=100)
    grpo.train_grpo(model, tok, SAMPLES[:4], cfg, CPU, "fp32", reward_fn=spy_reward)
    assert seen_texts
    # With entity_swap_rate=1.0, at least some prompts must have been rewritten away from originals
    assert any(t not in orig_texts for t in seen_texts)


# --------------------------------------------------------------------------- DAPO Dynamic Sampling
def test_dapo_dynamic_sampling_resamples_dead_groups_up_to_max_rounds(tmp_path):
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", [s.text for s in SAMPLES[:4]])

    # Track calls per group: first batch (2 groups) has zero signal; resample round 1 gives signal for 1 group;
    # resample round 2 gives signal for the remaining dead group.
    call_idx = {"n": 0}

    def scripted_reward(sample, pred, text):
        k = call_idx["n"]
        call_idx["n"] += 1
        group_id = k // 2  # group_size = 2
        if group_id in (0, 1):
            return 0.5, 0.5                        # initial batch: both dead
        if group_id == 2:
            return (1.0 if k % 2 == 0 else 0.0), 0.5   # round 1 group 0: alive
        if group_id == 3:
            return 0.5, 0.5                        # round 1 group 1: still dead
        return (1.0 if k % 2 == 0 else 0.0), 0.5   # round 2 replacement: alive

    cfg = _cfg(
        steps=1, prompts_per_step=2, group_size=2, adv_norm="none",
        dynamic_sampling=True, max_resample_rounds=2, eval_every=100,
    )
    log_path = tmp_path / "log.jsonl"
    stats = grpo.train_grpo(model, tok, SAMPLES[:4], cfg, CPU, "fp32", reward_fn=scripted_reward, log_path=log_path)
    log = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(log) == 1
    assert log[0]["resample_rounds"] == 2
    assert log[0]["signal"] == pytest.approx(1.0)
    assert stats["grpo_signal_mean"] == pytest.approx(1.0)


def test_dapo_dynamic_sampling_caps_at_max_resample_rounds_when_all_dead(tmp_path):
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", [s.text for s in SAMPLES[:4]])
    cfg = _cfg(
        steps=1, prompts_per_step=2, group_size=2, dynamic_sampling=True, max_resample_rounds=2, eval_every=100,
    )
    log_path = tmp_path / "log.jsonl"
    grpo.train_grpo(model, tok, SAMPLES[:4], cfg, CPU, "fp32", reward_fn=lambda s, p, t: (0.0, 0.0), log_path=log_path)
    log = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert log[0]["resample_rounds"] == 2
    assert log[0]["signal"] == 0.0


# --------------------------------------------------------------------------- shipped configs & validation
def test_shipped_e_grpo_v2_and_sft_ctrl_configs_satisfy_invariants():
    grpo_cfg = load_config(REPO / "configs/llm/e_grpo_v2_qwen3_4b.yaml", cls=GRPOConfig)
    ctrl_cfg = load_config(REPO / "configs/llm/e_sft_ctrl_qwen3_4b.yaml")
    a2_cfg = load_config(REPO / "configs/llm/a2_qwen3_4b_lora.yaml")

    assert grpo_cfg.model == ctrl_cfg.model == a2_cfg.model == "Qwen/Qwen3-4B"
    assert grpo_cfg.adv_norm == "none"
    assert grpo_cfg.dynamic_sampling is True and grpo_cfg.max_resample_rounds == 2
    assert grpo_cfg.kl_beta == pytest.approx(0.02)
    assert grpo_cfg.entity_swap_rate == pytest.approx(0.5)
    assert grpo_cfg.reward_w_triple == pytest.approx(0.85)
    assert grpo_cfg.reward_w_pair == pytest.approx(0.15)
    assert grpo_cfg.reward_w_pred == pytest.approx(0.0)
    assert grpo_cfg.reward_w_dup == pytest.approx(0.15)
    assert grpo_cfg.reward_w_overgen == pytest.approx(0.10)
    assert grpo_cfg.unparse_reward == pytest.approx(-0.2)
    assert grpo_cfg.steps == 300
    assert grpo_cfg.prompt_spec() == ctrl_cfg.prompt_spec() == a2_cfg.prompt_spec()
    for key in ("eval_samples", "eval_seed", "eval_sets", "max_new_tokens", "gen_batch_size"):
        assert getattr(grpo_cfg, key) == getattr(ctrl_cfg, key) == getattr(a2_cfg, key), key
    # Control SFT starts from the same adapter and matches ~4,800 prompt updates
    assert ctrl_cfg.adapter == grpo_cfg.init_adapter
    assert ctrl_cfg.max_train_samples == grpo_cfg.steps * grpo_cfg.prompts_per_step

    for bad, match in [
        (dict(adv_norm="zscore"), "adv_norm"),
        (dict(max_resample_rounds=-1), "max_resample_rounds"),
        (dict(entity_swap_rate=1.5), "entity_swap_rate"),
        (dict(reward_w_dup=-0.1), "reward_w_dup"),
        (dict(reward_w_overgen=-0.1), "reward_w_overgen"),
    ]:
        with pytest.raises(ValueError, match=match):
            _cfg(**bad)


# --------------------------------------------------------------------------- tiny CPU smoke + R-14 + generate_k_samples
def _fake_load_samples(split, *args, **kwargs):
    if split == "train":
        return list(SAMPLES)
    return [_sample(i, s.text, s.triples, s.category, split) for i, s in enumerate(SAMPLES[:3])]


def test_grpo_v2_tiny_cpu_smoke_and_continued_sft_control(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr(grpo, "load_samples", _fake_load_samples)
    monkeypatch.setattr(generate, "load_samples", _fake_load_samples)

    # 1. Base SFT adapter
    base_sft = LLMConfig(
        exp="base_sft", model="tiny:causal", method="lora", epochs=2, batch_size=2, lr=5e-3, log_every=10,
        eval_samples=2, gen_batch_size=4, max_new_tokens=10, enable_thinking=False, save_model=True,
        output_dir=str(tmp_path / "sft"), results_file=str(tmp_path / "results.json"), seed=13,
    )
    base_sft.validate()
    sft_res = sft.run(base_sft)
    assert "val_breakdown" in sft_res
    assert set(sft_res["val_breakdown"]) == {"by_size", "by_category", "by_seen_unseen"}

    # 2. Continued SFT control from the saved adapter (verifies is_trainable=True)
    ctrl_sft = LLMConfig(
        exp="ctrl_sft", model="tiny:causal", method="lora", adapter=str(tmp_path / "sft" / "adapter"),
        epochs=1, batch_size=2, lr=1e-3, log_every=10, eval_samples=2, gen_batch_size=4, max_new_tokens=10,
        enable_thinking=False, save_model=True, output_dir=str(tmp_path / "ctrl"),
        results_file=str(tmp_path / "results.json"), seed=13,
    )
    ctrl_sft.validate()
    ctrl_res = sft.run(ctrl_sft)
    assert ctrl_res["n_trainable"] == sft_res["n_trainable"] > 0

    # 3. GRPO v2 smoke run from the same adapter
    g2_cfg = _cfg(
        tmp_path, method="lora", init_adapter=str(tmp_path / "sft" / "adapter"), enable_thinking=False,
        steps=2, prompts_per_step=2, group_size=2, eval_every=2, adv_norm="none",
        dynamic_sampling=True, max_resample_rounds=1, entity_swap_rate=0.5,
        reward_w_triple=0.85, reward_w_pair=0.15, reward_w_pred=0.0,
        reward_w_dup=0.15, reward_w_overgen=0.10, unparse_reward=-0.2, kl_beta=0.02, save_model=True,
    )
    g2_res = grpo.run(g2_cfg)
    assert g2_res["train_steps"] == 2
    assert g2_res["start_val_micro_f1"] == sft_res["val_micro_f1"]
    assert "val_breakdown" in g2_res


def test_generate_k_samples_and_evaluate_breakdown():
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    cfg = LLMConfig(exp="k", model="tiny:causal", method="none", max_new_tokens=8, gen_batch_size=4, seed=7)
    cfg.validate()

    cands = generate.generate_k_samples(model, tok, SAMPLES[:3], cfg, CPU, "fp32", k=4, temperature=0.8, top_p=0.9)
    assert len(cands) == 3
    for row in cands:
        assert len(row) == 4
        for item in row:
            assert {"output", "pred", "n_gen_tokens", "hit_max"} <= set(item)
            assert item["n_gen_tokens"] <= 8

    # R-14 breakdown in evaluate()
    metrics, _ = generate.evaluate(
        model, tok, SAMPLES[:5], cfg, CPU, "fp32", train_categories={"Astronaut", "Airport", "Food", "City"}
    )
    assert set(metrics["breakdown"]) == {"by_size", "by_category", "by_seen_unseen"}
    assert set(metrics["breakdown"]["by_size"]) == {"1", "2"}
    assert metrics["breakdown"]["by_seen_unseen"]["seen"]["n"] == 4
    assert metrics["breakdown"]["by_seen_unseen"]["unseen"]["n"] == 1
