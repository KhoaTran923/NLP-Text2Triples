"""kgt.llm.sft: label mask, collation, training loop, LoRA, end-to-end smoke run.

Everything runs on CPU with a tiny random model built offline (kgt.llm.tiny).
``torch.nn.functional`` is used here only to check the loss numerically.
"""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch.nn.functional as F  # noqa: E402

from kgt.data import Sample  # noqa: E402
from kgt.llm import sft  # noqa: E402
from kgt.llm.config import LLMConfig  # noqa: E402
from kgt.llm.format import PromptSpec, encode_prompt, render_prompt  # noqa: E402
from kgt.llm.generate import evaluate  # noqa: E402
from kgt.llm.modeling import add_lora, default_lora_targets, resolve_precision  # noqa: E402
from kgt.llm.tiny import build_tiny  # noqa: E402

CPU = torch.device("cpu")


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


@pytest.fixture(scope="module")
def causal():
    torch.manual_seed(0)
    return build_tiny("tiny:causal", [s.text for s in SAMPLES])


@pytest.fixture(scope="module")
def seq2seq():
    torch.manual_seed(0)
    return build_tiny("tiny:seq2seq", [s.text for s in SAMPLES])


# ----------------------------------------------------------------- label mask
@pytest.mark.parametrize("spec", [
    PromptSpec(),                                   # chat template
    PromptSpec(enable_thinking=False),              # chat template + empty <think> block (Qwen3)
    PromptSpec(style="plain"),                      # base-model prompt
    PromptSpec(fmt="json"),
    PromptSpec(fmt="rebel", spaces=True),
])
def test_only_answer_tokens_have_labels(causal, spec):
    _, tok = causal
    s = SAMPLES[2]
    ex = sft.build_example(tok, s.text, s.triples, spec, seq2seq=False)
    prompt_ids = encode_prompt(tok, s.text, spec)
    n = len(prompt_ids)

    assert len(ex["input_ids"]) == len(ex["labels"])
    # 1. the prompt part is exactly what generation will feed the model ...
    assert ex["input_ids"][:n] == prompt_ids
    # 2. ... and none of it is a training target
    assert set(ex["labels"][:n]) == {sft.IGNORE}
    # 3. every answer position is a target and equals its input token
    assert ex["labels"][n:] == ex["input_ids"][n:]
    assert sft.IGNORE not in ex["labels"][n:]
    # 4. the targets spell the answer followed by EOS, nothing more
    assert ex["labels"][-1] == tok.eos_token_id
    assert tok.decode(ex["labels"][n:-1]) == spec.answer(s.triples)
    # 5. the whole sequence is prompt text + answer text
    assert tok.decode(ex["input_ids"][:-1]) == render_prompt(tok, s.text, spec) + spec.answer(s.triples)


def test_thinking_off_puts_the_empty_think_block_in_the_masked_prompt(causal):
    _, tok = causal
    s = SAMPLES[0]
    spec = PromptSpec(enable_thinking=False)
    ex = sft.build_example(tok, s.text, s.triples, spec, seq2seq=False)
    n_prompt = ex["labels"].count(sft.IGNORE)
    assert tok.decode(ex["input_ids"][:n_prompt]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "think" not in tok.decode(ex["labels"][n_prompt:])


def test_seq2seq_example_separates_prompt_and_answer(seq2seq):
    _, tok = seq2seq
    s = SAMPLES[2]
    spec = PromptSpec(sep=" || ")
    ex = sft.build_example(tok, s.text, s.triples, spec, seq2seq=True)
    assert ex["input_ids"] == encode_prompt(tok, s.text, spec)          # encoder sees only the prompt
    assert sft.IGNORE not in ex["labels"]
    assert ex["labels"][-1] == tok.eos_token_id and ex["labels"].count(tok.eos_token_id) == 1
    assert tok.decode(ex["labels"][:-1]) == spec.answer(s.triples)


def test_collate_pads_right_and_ignores_padding(causal):
    _, tok = causal
    spec = PromptSpec()
    exs = [sft.build_example(tok, s.text, s.triples, spec, False) for s in SAMPLES[:3]]
    batch = sft.collate(exs, tok.pad_token_id, seq2seq=False)
    width = max(len(e["input_ids"]) for e in exs)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape == (3, width)
    for row, ex in enumerate(exs):
        n = len(ex["input_ids"])
        assert batch["input_ids"][row, :n].tolist() == ex["input_ids"]
        assert batch["attention_mask"][row].tolist() == [1] * n + [0] * (width - n)
        assert batch["labels"][row, :n].tolist() == ex["labels"]
        assert set(batch["labels"][row, n:].tolist()) <= {sft.IGNORE}
        assert set(batch["input_ids"][row, n:].tolist()) <= {tok.pad_token_id}


def test_loss_is_the_cross_entropy_over_answer_positions_only(causal):
    model, tok = causal
    spec = PromptSpec()
    exs = [sft.build_example(tok, s.text, s.triples, spec, False) for s in SAMPLES[:3]]
    batch = sft.collate(exs, tok.pad_token_id, seq2seq=False)
    model.eval()
    with torch.no_grad():
        out = model(**batch)
    # position t predicts token t+1: drop the last logit and the first label
    logits, targets = out.logits[:, :-1], batch["labels"][:, 1:]
    keep = targets != sft.IGNORE
    manual = F.cross_entropy(logits[keep], targets[keep])
    assert out.loss.item() == pytest.approx(manual.item(), rel=1e-5)
    assert int(keep.sum()) == sum(len(e["labels"]) - e["labels"].count(sft.IGNORE) for e in exs)

    # the prompt is context, not target: unmasking it changes the loss
    unmasked = dict(batch, labels=torch.where(batch["attention_mask"] == 1, batch["input_ids"], sft.IGNORE))
    with torch.no_grad():
        assert abs(model(**unmasked).loss.item() - out.loss.item()) > 1e-3


def test_build_examples_drops_long_examples_instead_of_truncating(causal):
    _, tok = causal
    spec = PromptSpec()
    lengths = sorted(len(sft.build_example(tok, s.text, s.triples, spec, False)["input_ids"]) for s in SAMPLES)
    _, examples, dropped = sft.build_examples(tok, SAMPLES, spec, False, max_length=lengths[2])
    assert dropped == sum(n > lengths[2] for n in lengths) and len(examples) == len(SAMPLES) - dropped
    assert all(e["labels"][-1] == tok.eos_token_id for e in examples)      # nothing was cut


def test_answers_survive_a_byte_level_tokenizer(causal):
    _, tok = causal
    for fmt in ("gem", "rebel", "json"):
        assert sft.check_answers_survive_tokenizer(tok, SAMPLES, PromptSpec(fmt=fmt)) == 1.0


# -------------------------------------------------------------- training loop
def test_lr_schedule_warms_up_then_decays():
    factors = [sft.lr_factor(s, warmup_steps=4, total_steps=20) for s in range(21)]
    assert factors[0] == pytest.approx(0.25) and factors[3] == pytest.approx(1.0)
    assert factors[4] == pytest.approx(1.0) and factors[20] == 0.0
    assert all(a >= b for a, b in zip(factors[4:], factors[5:]))
    assert sft.lr_factor(0, 0, 10) == 1.0


def _cfg(tmp_path, **kw):
    base = dict(exp="t", model="tiny:causal", method="full", epochs=1, batch_size=2, lr=1e-3, log_every=1,
                eval_samples=2, gen_batch_size=4, max_new_tokens=48, max_length=1024,
                output_dir=str(tmp_path / "out"), results_file=str(tmp_path / "results.json"))
    base.update(kw)
    cfg = LLMConfig(**base)
    cfg.validate()
    return cfg


@pytest.mark.parametrize("kind", ["tiny:causal", "tiny:seq2seq"])
def test_training_steps_run_and_reduce_the_loss(tmp_path, kind):
    torch.manual_seed(0)
    model, tok = build_tiny(kind, [s.text for s in SAMPLES])
    seq = kind.endswith("seq2seq")
    spec = PromptSpec(sep=" || ") if seq else PromptSpec()
    _, examples, _ = sft.build_examples(tok, SAMPLES[:4], spec, seq, 1024)
    cfg = _cfg(tmp_path, epochs=15, grad_accum=2, lr=3e-3)
    stats = sft.train(model, tok, examples, cfg, CPU, "fp32", tmp_path / "log.jsonl")
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert stats["train_steps"] == stats["train_total_steps"] == 15      # 2 batches / accum 2 = 1 step per epoch
    assert not stats["train_stopped_early"] and stats["train_tokens_per_sec"] > 0
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in log)
    assert log[-1]["loss"] < 0.7 * log[0]["loss"]
    assert log[-1]["lr"] == pytest.approx(0.0, abs=1e-9)


def test_max_minutes_stops_training_early_and_still_runs_the_epoch_callback(tmp_path, causal):
    _, tok = causal
    torch.manual_seed(0)
    model, _ = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    _, examples, _ = sft.build_examples(tok, SAMPLES, PromptSpec(), False, 1024)
    calls = []
    stats = sft.train(model, tok, examples, _cfg(tmp_path, epochs=50, max_minutes=0.0), CPU, "fp32",
                      on_epoch_end=calls.append)
    assert stats["train_stopped_early"] and stats["train_steps"] <= 1
    assert calls == [1]                                      # the partly trained model is still scored


def test_lora_trains_only_the_adapters(tmp_path):
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    assert default_lora_targets(model) == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = add_lora(model, _cfg(tmp_path, method="lora", lora_r=4))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    _, examples, _ = sft.build_examples(tok, SAMPLES[:4], PromptSpec(), False, 1024)
    sft.train(model, tok, examples, _cfg(tmp_path, method="lora", epochs=3, lr=1e-2), CPU, "fp32")
    for name, p in model.named_parameters():
        changed = not torch.equal(before[name], p.detach())
        if "lora_" not in name:
            assert not changed, f"frozen weight moved: {name}"
    assert any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters() if "lora_B" in n)


def test_lora_targets_for_t5(seq2seq):
    model, _ = seq2seq
    assert default_lora_targets(model) == ["q", "k", "v", "o"]


def test_precision_choice_on_cpu_is_fp32():
    assert resolve_precision("auto", CPU, is_seq2seq=False) == "fp32"
    assert resolve_precision("bf16", CPU, is_seq2seq=True) == "fp32"


# ------------------------------------------------- train -> generate -> score
@pytest.mark.parametrize("kind,spec_kw", [
    ("tiny:causal", dict(enable_thinking=False)),
    ("tiny:causal", dict(fmt="json")),
    ("tiny:seq2seq", dict(sep=" || ")),
])
def test_overfit_then_generate_recovers_the_training_triples(tmp_path, kind, spec_kw):
    """The whole chain on 4 memorised samples: if the label mask, the EOS, the
    padding side or the parser were wrong, micro-F1 could not reach 1.0."""
    torch.manual_seed(0)
    model, tok = build_tiny(kind, [s.text for s in SAMPLES])
    seq = kind.endswith("seq2seq")
    cfg = _cfg(tmp_path, epochs=300 if seq else 150, lr=5e-3, batch_size=4, warmup_ratio=0.1, log_every=50,
               format=spec_kw.get("fmt", "gem"), sep=spec_kw.get("sep", "\n"),
               enable_thinking=spec_kw.get("enable_thinking"), max_new_tokens=96)
    train_samples = SAMPLES[:4]
    _, examples, _ = sft.build_examples(tok, train_samples, cfg.prompt_spec(), seq, 1024)
    stats = sft.train(model, tok, examples, cfg, CPU, "fp32")
    assert stats["train_loss_last"] < 0.1          # mean over the last 50 steps

    metrics, rows = evaluate(model, tok, train_samples, cfg, CPU, "fp32")
    assert metrics["micro_f1"] == 1.0 and metrics["unparse_rate"] == 0.0 and metrics["exact_set_acc"] == 1.0
    assert metrics["hit_max_rate"] == 0.0                     # every answer ended with EOS
    assert [r["sample_id"] for r in rows] == [s.sample_id for s in train_samples]   # order restored
    for row, s in zip(rows, train_samples):
        answer_ids = tok(cfg.prompt_spec().answer(s.triples), add_special_tokens=False).input_ids
        assert row["n_gen_tokens"] == len(answer_ids) + 1     # answer + EOS


# ------------------------------------------------------------- CLI end to end
def _fake_load_samples(split, *args, **kwargs):
    if split == "train":
        return list(SAMPLES)
    return [_sample(i, s.text, s.triples, s.category, split) for i, s in enumerate(SAMPLES[:3])]


@pytest.mark.parametrize("kind,method", [("tiny:causal", "lora"), ("tiny:causal", "full"), ("tiny:seq2seq", "full")])
def test_run_writes_one_result_line(tmp_path, monkeypatch, kind, method):
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr("kgt.llm.generate.load_samples", _fake_load_samples)
    cfg = _cfg(tmp_path, model=kind, method=method, epochs=2, save_model=(method == "lora"),
               sep=" || " if kind.endswith("seq2seq") else "\n", max_new_tokens=8)
    result = sft.run(cfg)

    lines = (tmp_path / "results.json").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["exp"] == "t"
    for key in ("val_micro_f1", "val_hard_micro_f1", "val_unparse_rate", "val_avg_gen_tokens",
                "val_gen_tokens_per_sec", "val_gen_peak_vram_gb", "train_minutes", "train_peak_vram_gb",
                "n_params", "n_trainable", "wall_minutes", "gpu", "precision"):
        assert key in result, key
    # val-hard categories never reach training: fit = 4 of the 6 fixture samples
    assert result["n_train"] == 4 and result["train_split"] == "fit"
    assert result["val_hard_n"] == 2 and result["val_n"] == 2
    held_ids = json.loads((tmp_path / "out" / "eval_ids_val_hard.json").read_text())
    assert set(held_ids) == {"train-4", "train-5"}
    rows = [json.loads(x) for x in (tmp_path / "out" / "predictions_val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and {"sample_id", "gold", "output", "pred", "n_gen_tokens", "hit_max"} <= set(rows[0])
    if method == "lora":
        assert (tmp_path / "out" / "adapter" / "adapter_config.json").exists()
        assert 0 < result["n_trainable"] < result["n_params"]


@pytest.mark.parametrize("kw,match", [(dict(method="none"), "generate"), (dict(few_shot=2), "few_shot")])
def test_run_refuses_settings_it_cannot_train_with(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        sft.run(_cfg(tmp_path, **kw))


# ------------------------------------------------------------------ batching
def test_make_batches_uses_every_example_once_and_cuts_padding():
    import random

    rng = random.Random(0)
    lengths = [rng.randint(20, 300) for _ in range(1003)]

    def padded(batches):                    # tokens the model processes, padding included
        return sum(len(b) * max(lengths[i] for i in b) for b in batches)

    plain = sft.make_batches(lengths, 16, random.Random(1), bucket=False)
    bucketed = sft.make_batches(lengths, 16, random.Random(1), bucket=True)
    for batches in (plain, bucketed):
        assert sorted(i for b in batches for i in b) == list(range(1003))       # nothing lost, nothing twice
        assert len(batches) == 63 and all(1 <= len(b) <= 16 for b in batches)
    assert padded(bucketed) < 1.05 * sum(lengths) < 1.2 * sum(lengths) < padded(plain)
    # still shuffled: another seed gives another order, and short/long batches are mixed
    assert bucketed != sft.make_batches(lengths, 16, random.Random(2), bucket=True)
    firsts = [max(lengths[i] for i in b) for b in bucketed]
    assert firsts != sorted(firsts) and firsts != sorted(firsts, reverse=True)


def test_longest_batch_comes_first_so_out_of_memory_shows_at_step_one():
    import random

    lengths = [10] * 40 + [500] + [10] * 40
    for bucket in (False, True):
        batches = sft.make_batches(lengths, 8, random.Random(0), bucket=bucket, longest_first=True)
        assert 40 in batches[0]
        assert sorted(i for b in batches for i in b) == list(range(81))


def test_training_never_asks_for_the_generation_cache(tmp_path, causal, monkeypatch):
    _, tok = causal
    torch.manual_seed(0)
    model, _ = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    seen = []
    real = model.forward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("use_cache"))
        return real(*args, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    _, examples, _ = sft.build_examples(tok, SAMPLES[:4], PromptSpec(), False, 1024)
    sft.train(model, tok, examples, _cfg(tmp_path), CPU, "fp32")
    assert seen and all(flag is False for flag in seen)


# ----------------------------------------------------- per-epoch evaluation
def test_epoch_callback_runs_every_epoch_and_its_time_is_not_training_time(tmp_path, causal):
    import time

    _, tok = causal
    torch.manual_seed(0)
    model, _ = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    _, examples, _ = sft.build_examples(tok, SAMPLES[:4], PromptSpec(), False, 1024)
    calls = []

    def on_epoch_end(epoch):
        calls.append((epoch, model.training))
        model.eval()                       # what an evaluation does; train() must switch back
        time.sleep(0.4)

    tic = time.time()
    stats = sft.train(model, tok, examples, _cfg(tmp_path, epochs=3), CPU, "fp32", on_epoch_end=on_epoch_end)
    wall = time.time() - tic
    assert calls == [(1, True), (2, True), (3, True)]
    assert stats["train_steps"] == stats["train_total_steps"] == 6
    assert stats["train_minutes"] * 60 < wall - 1.0          # 3 x 0.4 s of "evaluation" not counted


def test_eval_every_epoch_reports_and_saves_the_best_epoch(tmp_path, monkeypatch):
    """Scripted scores 0.2, 0.5, 0.3: epoch 2 must be the one reported, saved and whose predictions are kept."""
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    scores = iter([0.2, 0.5, 0.3])
    saved = []

    def fake_evaluate_all(model, tokenizer, cfg, device, precision, train, out_dir=None):
        value = next(scores)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "predictions_val.jsonl").write_text(f"{value}", encoding="utf-8")
        return {"val_micro_f1": value, "val_unparse_rate": 0.0, "val_n": 2}

    def fake_save(model, tokenizer, cfg, out_dir):
        saved.append(len(saved) + 1)

    monkeypatch.setattr(sft, "evaluate_all", fake_evaluate_all)
    monkeypatch.setattr(sft, "save_model", fake_save)
    cfg = _cfg(tmp_path, epochs=3, eval_every_epoch=True, save_model=True, eval_sets=["val"])
    result = sft.run(cfg)
    assert result["best_epoch"] == 2 and result["val_micro_f1"] == 0.5 and result["selected_on"] == "val_micro_f1"
    assert [h["val_micro_f1"] for h in result["epoch_history"]] == [0.2, 0.5, 0.3]
    assert saved == [1, 2]                                   # saved at epoch 1 and 2, not at the worse epoch 3
    assert (tmp_path / "out" / "predictions_val.jsonl").read_text() == "0.5"
    (line,) = (tmp_path / "results.json").read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["best_epoch"] == 2


@pytest.mark.parametrize("kind,method,saved", [("tiny:causal", "lora", "adapter/adapter_config.json"),
                                               ("tiny:seq2seq", "full", "model/config.json")])
def test_eval_every_epoch_end_to_end(tmp_path, monkeypatch, kind, method, saved):
    """Train -> generate (inference mode) -> train again -> generate: the model must survive the switch."""
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr("kgt.llm.generate.load_samples", _fake_load_samples)
    cfg = _cfg(tmp_path, model=kind, method=method, epochs=2, eval_every_epoch=True, save_model=True,
               max_new_tokens=8, sep=" || " if kind.endswith("seq2seq") else "\n")
    result = sft.run(cfg)
    assert result["best_epoch"] in (1, 2) and len(result["epoch_history"]) == 2
    assert result["train_steps"] == result["train_total_steps"] == 4          # both epochs were trained
    assert result["val_micro_f1"] == max(h["val_micro_f1"] for h in result["epoch_history"])
    out = tmp_path / "out"
    assert (out / saved).exists()
    assert (out / "epoch_1" / "predictions_val.jsonl").exists() and (out / "epoch_2" / "eval_ids_val_hard.json").exists()
    assert (out / "predictions_val.jsonl").read_text(encoding="utf-8") == \
        (out / f"epoch_{result['best_epoch']}" / "predictions_val.jsonl").read_text(encoding="utf-8")


def test_main_run_settings_are_accepted_on_top_of_every_candidate_config():
    """The full-train run (b_main.yaml) applies these overrides to an A2/A3 config; they must validate for each."""
    pytest.importorskip("yaml")
    from pathlib import Path

    from kgt.llm.config import load_config

    folder = Path(__file__).resolve().parents[1] / "configs" / "llm"
    overrides = ["train_split=full", 'eval_sets=["val"]', "eval_samples=0", "epochs=3", "eval_every_epoch=true",
                 "save_model=true", "max_train_samples=null", "max_minutes=45", "seed=2"]
    candidates = sorted(folder.glob("a2_*.yaml")) + sorted(folder.glob("a3_*.yaml"))
    assert len(candidates) == 5
    for path in candidates:
        cfg = load_config(path, overrides)
        assert cfg.train_split == "full" and cfg.eval_sets == ["val"] and cfg.eval_samples == 0
        assert cfg.eval_every_epoch and cfg.save_model and cfg.max_train_samples is None and cfg.seed == 2
    with pytest.raises(ValueError, match="leaks"):           # forgetting eval_sets is caught
        load_config(candidates[0], ["train_split=full"])
    main = load_config(folder / "b_main.yaml")
    assert main.train_split == "full" and main.eval_sets == ["val"] and main.eval_every_epoch and main.save_model


# ------------------------------------------------------- saved model reloads
def test_saved_full_model_gives_the_same_predictions_when_reloaded(tmp_path, monkeypatch):
    from kgt.llm import generate

    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr(generate, "load_samples", _fake_load_samples)
    cfg = _cfg(tmp_path, method="full", epochs=2, save_model=True, max_new_tokens=12)
    trained = sft.run(cfg)
    model_dir = tmp_path / "out" / "model"
    assert (model_dir / "config.json").exists()

    again = _cfg(tmp_path, model=str(model_dir), method="none", max_new_tokens=12,
                 output_dir=str(tmp_path / "again"), results_file=str(tmp_path / "again.json"))
    reloaded = generate.run(again)
    for name in ("val", "val_hard"):
        first = (tmp_path / "out" / f"predictions_{name}.jsonl").read_text(encoding="utf-8")
        second = (tmp_path / "again" / f"predictions_{name}.jsonl").read_text(encoding="utf-8")
        assert [json.loads(x)["output"] for x in first.splitlines()] == [json.loads(x)["output"] for x in second.splitlines()]
        assert reloaded[f"{name}_micro_f1"] == trained[f"{name}_micro_f1"]


def test_saved_adapter_gives_the_same_predictions_when_reloaded(tmp_path, monkeypatch):
    from kgt.llm import generate

    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr(generate, "load_samples", _fake_load_samples)
    cfg = _cfg(tmp_path, method="lora", epochs=3, lr=1e-2, save_model=True, max_new_tokens=12)
    sft.run(cfg)                                              # seeds torch with cfg.seed before building the model

    again = _cfg(tmp_path, method="lora", adapter=str(tmp_path / "out" / "adapter"), max_new_tokens=12,
                 output_dir=str(tmp_path / "again"), results_file=str(tmp_path / "again.json"))
    torch.manual_seed(cfg.seed)                               # same random base weights for the tiny model
    generate.run(again)
    first = (tmp_path / "out" / "predictions_val.jsonl").read_text(encoding="utf-8")
    second = (tmp_path / "again" / "predictions_val.jsonl").read_text(encoding="utf-8")
    assert [json.loads(x)["output"] for x in first.splitlines()] == [json.loads(x)["output"] for x in second.splitlines()]


def test_gpu_helpers_are_harmless_on_cpu(tmp_path):
    from kgt.llm.modeling import limit_gpu_memory, make_grad_scaler, make_optimizer

    cfg = _cfg(tmp_path, gpu_mem_gb=12)
    limit_gpu_memory(cfg, CPU)                               # no GPU: nothing to limit, must not raise
    assert not make_grad_scaler(CPU, "fp32").is_enabled()
    weight = torch.nn.Parameter(torch.zeros(2))
    assert isinstance(make_optimizer([weight], cfg, CPU), torch.optim.AdamW)


def test_tokenizer_check_looks_at_the_whole_training_set_not_its_first_rows(causal):
    _, tok = causal

    class Blind:                                # a tokenizer that cannot write the letter "Z"
        def __call__(self, text, add_special_tokens=False):
            return tok(text.replace("Z", "?"), add_special_tokens=add_special_tokens)

        def decode(self, ids, **kwargs):
            return tok.decode(ids, **kwargs)

    good = [_sample(i, "t", [("A", "p", f"x{i}")], "City") for i in range(300)]
    bad = [_sample(i, "t", [("Z", "p", f"x{i}")], "City") for i in range(300)]
    # the unwritable answers sit at the end: a check of only the first 200 rows would report 100%
    assert sft.check_answers_survive_tokenizer(Blind(), good + bad, PromptSpec()) == pytest.approx(0.5, abs=0.05)


# ------------------------------------------------- entity-swap augmentation (SFT)
def test_entity_swap_rate_is_validated():
    with pytest.raises(ValueError, match="entity_swap_rate"):
        LLMConfig(entity_swap_rate=1.5).validate()
    LLMConfig(entity_swap_rate=0.5).validate()


def test_entity_swap_epochs_renames_freshly_and_keeps_the_example_count(causal):
    _, tok = causal
    spec = PromptSpec()
    kept, base, dropped = sft.build_examples(tok, SAMPLES, spec, False, 1024)
    assert dropped == 0 and len(kept) == len(base) == len(SAMPLES)
    for_epoch, stats = sft.entity_swap_epochs(tok, kept, base, spec, False, 1024, rate=1.0, seed=0)

    first, second = for_epoch(1), for_epoch(2)
    assert len(first) == len(second) == len(base)                  # same steps, same LR schedule
    assert stats["epochs"] == 2 and stats["renamed"] > 0 and stats["fallback_too_long"] == 0
    assert any(a["input_ids"] != b["input_ids"] for a, b in zip(first, base))
    assert any(a["input_ids"] != b["input_ids"] for a, b in zip(first, second))  # a new renaming every epoch
    for ex in first:                                               # still: prompt masked, answer + EOS trained
        n = ex["labels"].count(sft.IGNORE)
        assert set(ex["labels"][:n]) == {sft.IGNORE} and ex["labels"][n:] == ex["input_ids"][n:]
        assert ex["labels"][-1] == tok.eos_token_id
    # the original pairs are never changed in place
    assert base == sft.build_examples(tok, SAMPLES, spec, False, 1024)[1]


def test_entity_swap_keeps_the_original_pair_when_the_renamed_one_is_too_long(causal, monkeypatch):
    _, tok = causal
    spec = PromptSpec()
    kept, base, _ = sft.build_examples(tok, SAMPLES, spec, False, 1024)
    too_long = {"input_ids": [1] * 2000, "labels": [1] * 2000}
    monkeypatch.setattr(sft, "build_example", lambda *a, **k: too_long)
    for_epoch, stats = sft.entity_swap_epochs(tok, kept, base, spec, False, 1024, rate=1.0, seed=0)
    assert for_epoch(1) == base
    assert stats["renamed"] == 0 and stats["fallback_too_long"] > 0


def test_train_takes_fresh_examples_every_epoch_and_checks_their_count(tmp_path, causal):
    _, tok = causal
    torch.manual_seed(0)
    model, _ = build_tiny("tiny:causal", [s.text for s in SAMPLES])
    _, examples, _ = sft.build_examples(tok, SAMPLES[:4], PromptSpec(), False, 1024)
    calls = []

    def fresh(epoch):
        calls.append(epoch)
        return list(reversed(examples))

    stats = sft.train(model, tok, examples, _cfg(tmp_path, epochs=3), CPU, "fp32", examples_for_epoch=fresh)
    assert calls == [1, 2, 3] and stats["train_steps"] == stats["train_total_steps"] == 6

    with pytest.raises(ValueError, match="examples_for_epoch"):
        sft.train(model, tok, examples, _cfg(tmp_path, epochs=1), CPU, "fp32",
                  examples_for_epoch=lambda epoch: examples[:2])


def test_run_with_entity_swap_records_the_swap_counters(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr("kgt.llm.generate.load_samples", _fake_load_samples)
    cfg = _cfg(tmp_path, epochs=2, entity_swap_rate=1.0, max_new_tokens=8)
    result = sft.run(cfg)
    assert result["entity_swap_rate"] == 1.0 and result["n_train"] == 4
    assert result["swap_stats"]["epochs"] == 2 and result["swap_stats"]["pairs"] == 4
    assert result["swap_stats"]["renamed"] > 0
    (line,) = (tmp_path / "results.json").read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["swap_stats"]["epochs"] == 2


def test_run_without_entity_swap_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "load_samples", _fake_load_samples)
    monkeypatch.setattr("kgt.llm.generate.load_samples", _fake_load_samples)
    result = sft.run(_cfg(tmp_path, epochs=1, max_new_tokens=8))
    assert result["entity_swap_rate"] == 0.0 and "swap_stats" not in result
