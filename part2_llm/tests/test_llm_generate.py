"""kgt.llm.generate: padding side, batched generation, evaluation, zero-shot CLI.

CPU only, tiny random models built offline. The tests marked ``network`` talk to
the real tokenizers (a few MB, no weights) and run only with ``KGT_NET_TESTS=1``.
"""
import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from kgt.data import Sample  # noqa: E402
from kgt.data.webnlg import parquet_path  # noqa: E402
from kgt.llm import generate, sft  # noqa: E402
from kgt.llm.config import LLMConfig  # noqa: E402
from kgt.llm.format import ALT_SEP, PromptSpec, encode_prompt, render_prompt  # noqa: E402
from kgt.llm.tiny import build_tiny  # noqa: E402

CPU = torch.device("cpu")
TEXTS = [
    "Alan Bean was born in Wheeler, Texas.",
    "Aarhus Airport is in Tirstrup, Denmark, and is operated by Aarhus Lufthavn A/S.",
    "Athens is the capital of Greece.",
]


def _samples(split="train"):
    rows = [
        ("Alan Bean was born in Wheeler, Texas.", [("Alan_Bean", "birthPlace", "Wheeler,_Texas")], "Astronaut"),
        ("Athens is the capital of Greece.", [("Greece", "capital", "Athens")], "City"),
        ("A Fortress of Grey Ice was written by J. V. Jones.", [("A_Fortress_of_Grey_Ice", "author", "J._V._Jones")],
         "WrittenWork"),
        ("Abdul Taib Mahmud was born in Miri.", [("Abdul_Taib_Mahmud", "birthPlace", "Miri,_Malaysia")], "Politician"),
    ]
    return [Sample(f"{split}-{i}", split, t, tuple(tr), c, f"w{i}") for i, (t, tr, c) in enumerate(rows)]


@pytest.fixture(scope="module")
def causal():
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:causal", TEXTS)
    return model.eval(), tok


@pytest.fixture(scope="module")
def seq2seq():
    torch.manual_seed(0)
    model, tok = build_tiny("tiny:seq2seq", TEXTS)
    return model.eval(), tok


def _cfg(tmp_path=None, **kw):
    base = dict(exp="g", model="tiny:causal", method="none", max_new_tokens=6, gen_batch_size=2, eval_samples=2)
    if tmp_path is not None:
        base.update(output_dir=str(tmp_path / "out"), results_file=str(tmp_path / "results.json"))
    base.update(kw)
    cfg = LLMConfig(**base)
    cfg.validate()
    return cfg


# -------------------------------------------------------------------- padding
def test_left_padding_puts_the_prompt_at_the_end():
    ids, mask = generate.pad_batch([[5, 6, 7], [8], [9, 10]], pad_id=0, side="left")
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8], [0, 9, 10]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1], [0, 1, 1]]
    assert ids.dtype == torch.long and mask.dtype == torch.long


def test_right_padding():
    ids, mask = generate.pad_batch([[5, 6, 7], [8]], pad_id=0, side="right")
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_decoder_only_batches_are_left_padded(causal, monkeypatch):
    model, tok = causal
    prompts = [encode_prompt(tok, t, PromptSpec()) for t in TEXTS]
    seen = {}
    real = model.generate

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(model, "generate", spy)
    generate.generate_batch(model, tok, prompts, _cfg(), CPU, "fp32")
    for row, prompt in enumerate(prompts):
        assert seen["input_ids"][row, -len(prompt):].tolist() == prompt          # prompt ends at the last column
        assert seen["attention_mask"][row].tolist() == [0] * (seen["input_ids"].shape[1] - len(prompt)) + [1] * len(prompt)
    # decoding is pinned explicitly, whatever the model's generation_config says
    assert seen["do_sample"] is False and seen["num_beams"] == 1 and seen["repetition_penalty"] == 1.0


def test_batched_generation_equals_one_by_one(causal):
    """Left padding + attention mask must not change what a sample generates."""
    model, tok = causal
    prompts = [encode_prompt(tok, t, PromptSpec()) for t in TEXTS]     # three different lengths
    assert len({len(p) for p in prompts}) == 3
    cfg = _cfg(max_new_tokens=12)
    together = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
    alone = [generate.generate_batch(model, tok, [p], cfg, CPU, "fp32")[0] for p in prompts]
    assert [o["ids"] for o in together] == [o["ids"] for o in alone]


def test_right_padding_would_change_the_output(causal, monkeypatch):
    """Sanity check of the test above: the wrong padding side is detectable."""
    model, tok = causal
    prompts = [encode_prompt(tok, t, PromptSpec()) for t in TEXTS]
    cfg = _cfg(max_new_tokens=12)
    good = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
    real = generate.pad_batch
    monkeypatch.setattr(generate, "pad_batch", lambda seqs, pad_id, side: real(seqs, pad_id, "right"))
    bad = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
    assert [o["ids"] for o in good] != [o["ids"] for o in bad]


# ------------------------------------------------------- output bookkeeping
def test_outputs_are_cut_at_eos_and_counted(causal, monkeypatch):
    model, tok = causal
    eos, pad = tok.eos_token_id, tok.pad_token_id
    prompts = [[11, 12, 13], [14]]

    def fake_generate(input_ids, attention_mask, **kwargs):
        new = torch.tensor([[21, 22, eos, pad], [31, 32, 33, 34]])   # row 0 stops, row 1 hits the limit
        return torch.cat([input_ids, new], dim=1)

    monkeypatch.setattr(model, "generate", fake_generate)
    out = generate.generate_batch(model, tok, prompts, _cfg(max_new_tokens=4), CPU, "fp32")
    assert out[0] == {"ids": [21, 22], "n_tokens": 3, "hit_max": False, "stop_token": eos}
    assert out[1] == {"ids": [31, 32, 33, 34], "n_tokens": 4, "hit_max": True, "stop_token": None}


def test_seq2seq_generation_drops_the_decoder_start_token(seq2seq):
    model, tok = seq2seq
    prompts = [encode_prompt(tok, t, PromptSpec(sep=ALT_SEP)) for t in TEXTS]
    out = generate.generate_batch(model, tok, prompts, _cfg(max_new_tokens=5), CPU, "fp32")
    assert len(out) == 3
    for o in out:
        assert o["n_tokens"] <= 5 and (o["hit_max"] or len(o["ids"]) == o["n_tokens"] - 1)
        assert len(o["ids"]) <= 5      # the leading <pad> start token is not counted as output


def test_eos_ids_merges_tokenizer_and_model_lists(causal):
    model, tok = causal
    old = model.generation_config.eos_token_id
    try:
        model.generation_config.eos_token_id = [tok.eos_token_id, tok.pad_token_id]
        assert generate.eos_ids(model, tok) == sorted({tok.eos_token_id, tok.pad_token_id})
        model.generation_config.eos_token_id = None
        assert generate.eos_ids(model, tok) == [tok.eos_token_id]
    finally:
        model.generation_config.eos_token_id = old


# ---------------------------------------------------------------- evaluation
def test_evaluate_scores_parsed_output_with_the_project_metric(causal, monkeypatch):
    model, tok = causal
    samples = _samples()[:3]
    answers = {
        samples[0].text: "Alan Bean | birth place | Wheeler, Texas",          # right, different surface form
        samples[1].text: "<think>\nGreece | capital | Sparta\n</think>\n\nGreece | capital | Rome",   # wrong
        samples[2].text: "no triples here",                                    # unparsable
    }
    spec = PromptSpec()
    by_prompt = {tuple(encode_prompt(tok, text, spec)): answer for text, answer in answers.items()}

    def fake_generate_batch(model, tokenizer, prompts, cfg, device, precision):
        out = []
        for p in prompts:
            ids = tok(by_prompt[tuple(p)], add_special_tokens=False).input_ids
            out.append({"ids": ids, "n_tokens": len(ids) + 1, "hit_max": False})
        return out

    monkeypatch.setattr(generate, "generate_batch", fake_generate_batch)
    metrics, rows = generate.evaluate(model, tok, samples, _cfg(), CPU, "fp32")
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 2)
    assert metrics["micro_f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert metrics["unparse_rate"] == pytest.approx(1 / 3)
    assert metrics["avg_gen_tokens"] == pytest.approx(sum(r["n_gen_tokens"] for r in rows) / 3)
    assert rows[1]["pred"] == [["Greece", "capital", "Rome"]]      # the draft inside <think> is not a prediction
    assert rows[2]["pred"] is None and rows[0]["gold"] == [["Alan_Bean", "birthPlace", "Wheeler,_Texas"]]


def test_eval_subset_is_fixed_and_refuses_test(monkeypatch):
    pool = [Sample(f"v{i}", "validation", f"t{i}", (("a", "b", "c"),), "City", "w") for i in range(50)]
    monkeypatch.setattr(generate, "load_samples", lambda split, *a, **k: list(reversed(pool)))
    cfg = _cfg(eval_samples=10, eval_sets=["val"])
    first = [s.sample_id for s in generate.pick_eval_samples("val", cfg)]
    assert first == [s.sample_id for s in generate.pick_eval_samples("val", cfg)] and len(set(first)) == 10
    assert first != [s.sample_id for s in generate.pick_eval_samples("val", _cfg(eval_samples=10, eval_seed=1))]
    with pytest.raises(ValueError, match="allow_test"):
        generate.pick_eval_samples("test", cfg)


def test_val_hard_and_few_shot_never_overlap(monkeypatch):
    train = _samples()
    cfg = _cfg(few_shot=2, eval_samples=0)
    held = generate.pick_eval_samples("val_hard", cfg, train)
    assert {s.category for s in held} == {"WrittenWork", "Politician"}
    shots = generate.pick_few_shot(cfg, train)
    assert len(shots) == 2 and not {text for text, _ in shots} & {s.text for s in held}
    assert generate.pick_few_shot(_cfg(), train) == ()


def test_few_shot_examples_are_in_the_prompt(causal):
    _, tok = causal
    shots = (("Athens is the capital of Greece.", (("Greece", "capital", "Athens"),)),)
    prompt = render_prompt(tok, "New text.", PromptSpec(), shots)
    assert "<|im_start|>assistant\nGreece | capital | Athens<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>user\nNew text.<|im_end|>\n<|im_start|>assistant\n")


# ----------------------------------------------------------------------- CLI
@pytest.mark.parametrize("thinking", [None, True, False])
def test_zero_shot_cli_writes_a_result_line(tmp_path, monkeypatch, thinking):
    def fake_load(split, *a, **k):
        return _samples(split)

    monkeypatch.setattr(generate, "load_samples", fake_load)
    cfg = _cfg(tmp_path, enable_thinking=thinking, few_shot=1, eval_sets=["val", "val_hard"])
    generate.main(["--set", f"exp=z{thinking}", "model=tiny:causal", "method=none", "few_shot=1", "eval_samples=2",
                   "max_new_tokens=6", f"enable_thinking={json.dumps(thinking)}",
                   f"output_dir={cfg.output_dir}", f"results_file={cfg.results_file}"])
    (line,) = (tmp_path / "results.json").read_text(encoding="utf-8").splitlines()
    result = json.loads(line)
    assert result["method"] == "none" and result["n_trainable"] == 0 and result["enable_thinking"] is thinking
    assert result["val_n"] == 2 and result["val_hard_n"] == 2
    assert 0.0 <= result["val_unparse_rate"] <= 1.0 and result["val_avg_gen_tokens"] <= 6
    assert "train_minutes" not in result          # nothing was trained


# ------------------------------------------------- real tokenizers (optional)
network = pytest.mark.skipif(os.environ.get("KGT_NET_TESTS") != "1", reason="set KGT_NET_TESTS=1 (downloads tokenizers)")


@network
@pytest.mark.parametrize("name,thinking,tail", [
    ("Qwen/Qwen3-1.7B", False, "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("Qwen/Qwen3-1.7B", True, "<|im_start|>assistant\n"),
    ("Qwen/Qwen2.5-1.5B", None, "<|im_start|>assistant\n"),
])
def test_real_qwen_label_mask(name, thinking, tail):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    spec = PromptSpec(enable_thinking=thinking)
    triples = (("Alan_Bean", "birthPlace", "Wheeler,_Texas"), ("Bărăgan", "country", "Türk_Şehitleri_Anıtı"))
    ex = sft.build_example(tok, "Alan Bean was born in Wheeler, Texas.", triples, spec, seq2seq=False)
    n = ex["labels"].count(sft.IGNORE)
    assert ex["labels"][:n] == [sft.IGNORE] * n
    assert tok.decode(ex["input_ids"][:n]).endswith(tail)
    assert tok.decode(ex["labels"][n:]) == spec.answer(triples) + tok.eos_token
    assert tok.decode(ex["input_ids"][:n]).startswith("<|im_start|>system\nExtract every")   # no default system prompt


@network
def test_real_flan_t5_needs_the_alt_separator():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/flan-t5-large")
    samples = _samples() + [Sample("x", "train", "t", (("A", "p", "x"), ("B", "q", "y")), "City", "w")]
    assert sft.check_answers_survive_tokenizer(tok, samples, PromptSpec()) < 1.0                  # newline is lost
    assert sft.check_answers_survive_tokenizer(tok, samples, PromptSpec(sep=ALT_SEP)) == 1.0
    assert sft.check_answers_survive_tokenizer(tok, samples, PromptSpec(fmt="json")) == 0.0       # no { } in vocab
    ex = sft.build_example(tok, "Some text.", samples[-1].triples, PromptSpec(sep=ALT_SEP), seq2seq=True)
    assert ex["labels"][-1] == tok.eos_token_id and ex["labels"].count(tok.eos_token_id) == 1
    assert ex["input_ids"][-1] == tok.eos_token_id                                                  # T5 encoder input ends with </s>


# -------------------------------------------------------------- review tests
def test_greedy_ignores_the_sampling_settings_shipped_with_the_model(causal):
    """Qwen ships do_sample=true, temperature, top_k, top_p (and Qwen2.5 a repetition penalty) in its
    generation_config; a greedy evaluation must give the same tokens with or without them."""
    model, tok = causal
    prompts = [encode_prompt(tok, t, PromptSpec()) for t in TEXTS]
    cfg = _cfg(max_new_tokens=12)
    plain = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
    old = model.generation_config.to_dict()
    try:
        model.generation_config.update(do_sample=True, temperature=0.6, top_k=20, top_p=0.95, repetition_penalty=1.1)
        first = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
        second = generate.generate_batch(model, tok, prompts, cfg, CPU, "fp32")
    finally:
        model.generation_config.update(do_sample=old.get("do_sample", False), temperature=old.get("temperature"),
                                       top_k=old.get("top_k"), top_p=old.get("top_p"),
                                       repetition_penalty=old.get("repetition_penalty", 1.0))
    assert [o["ids"] for o in first] == [o["ids"] for o in second] == [o["ids"] for o in plain]


def test_evaluate_halves_the_batch_when_gpu_memory_runs_out(causal, monkeypatch):
    model, tok = causal
    samples = _samples() + _samples("validation")           # 8 samples
    sizes = []

    def fake_generate_batch(model, tokenizer, prompts, cfg, device, precision):
        sizes.append(len(prompts))
        if len(prompts) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return [{"ids": tok("A | b | c", add_special_tokens=False).input_ids, "n_tokens": 5, "hit_max": False}
                for _ in prompts]

    monkeypatch.setattr(generate, "generate_batch", fake_generate_batch)
    metrics, rows = generate.evaluate(model, tok, samples, _cfg(gen_batch_size=8), CPU, "fp32")
    assert sizes == [8, 4, 2, 2, 2, 2]                      # 8 fails, 4 fails, then four batches of 2
    assert len(rows) == 8 and all(r["pred"] == [["A", "b", "c"]] for r in rows)   # every sample answered once
    assert metrics["gen_batch_size"] == 2

    def always_fails(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

    monkeypatch.setattr(generate, "generate_batch", always_fails)
    with pytest.raises(torch.cuda.OutOfMemoryError):        # a batch of one that does not fit is a real error
        generate.evaluate(model, tok, samples, _cfg(gen_batch_size=2), CPU, "fp32")


def test_decode_ids_keeps_specials_and_switches_clean_up_off():
    from kgt.llm.format import decode_ids

    class Recorder:
        def decode(self, ids, **kwargs):
            self.kwargs = kwargs
            return "x"

    tok = Recorder()
    assert decode_ids(tok, (1, 2)) == "x"
    assert tok.kwargs == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}


def test_evaluate_all_can_write_into_a_sub_folder(tmp_path, causal, monkeypatch):
    model, tok = causal
    monkeypatch.setattr(generate, "load_samples", lambda split, *a, **k: _samples(split))
    cfg = _cfg(tmp_path, eval_sets=["val"])
    generate.evaluate_all(model, tok, cfg, CPU, "fp32", _samples(), out_dir=tmp_path / "out" / "epoch_1")
    assert (tmp_path / "out" / "epoch_1" / "predictions_val.jsonl").exists()
    assert not (tmp_path / "out" / "predictions_val.jsonl").exists()


@network
def test_real_t5_decoding_does_not_rewrite_spaces():
    from transformers import AutoTokenizer

    from kgt.llm.format import decode_ids

    tok = AutoTokenizer.from_pretrained("google/flan-t5-large")
    text = 'A | b | "x , y" || C | d | 1.0 (kg) ?'
    ids = tok(text, add_special_tokens=False).input_ids
    assert decode_ids(tok, ids) == text
    assert tok.decode(ids, clean_up_tokenization_spaces=True) != text       # what an old default would do


@network
@pytest.mark.skipif(not all(parquet_path(s).exists() for s in ("train", "validation")),
                    reason="WebNLG parquet files not in KGT_DATA_DIR or ./data")
def test_shipped_configs_never_cut_or_drop_a_gold_answer():
    """For every config with a real model: no training example exceeds max_length (it would be dropped)
    and no gold answer of val/val-hard is longer than max_new_tokens (it could never be generated in full).
    A1 switches the format on the command line, so its three formats are checked with the notebook's limits."""
    from pathlib import Path

    from transformers import AutoTokenizer

    from kgt.data import load_samples, val_hard_split
    from kgt.llm.config import load_config

    train = load_samples("train")
    fit, held = val_hard_split(train)
    val = load_samples("validation")
    folder = Path(__file__).resolve().parents[1] / "configs" / "llm"
    cases = []
    for path in sorted(folder.glob("*.yaml")):
        if "grpo" in path.name:                      # RL configs have their own class (extra fields)
            from kgt.llm.config import GRPOConfig

            cfg = load_config(path, cls=GRPOConfig)
        else:
            cfg = load_config(path)
        if cfg.model.startswith("tiny:") or cfg.method == "none":
            continue
        if path.name.startswith("a1_"):
            cases += [(path.name, load_config(path, ["format=rebel"])),
                      (path.name, load_config(path, ["format=json", "max_new_tokens=320"]))]
        cases.append((path.name, cfg))
    assert len(cases) >= 8
    tokenizers = {}
    for name, cfg in cases:
        tok = tokenizers.setdefault(cfg.model, AutoTokenizer.from_pretrained(cfg.model))
        spec = cfg.prompt_spec()
        seq = "t5" in cfg.model
        answers = tok([spec.answer(s.triples) for s in train + val], add_special_tokens=False).input_ids
        longest_answer = max(len(a) for a in answers) + 1                     # + EOS
        assert longest_answer <= cfg.max_new_tokens, (name, cfg.format, longest_answer)
        # the longest examples by characters are the candidates for being dropped
        longest = sorted(fit, key=lambda s: -(len(s.text) + len(spec.answer(s.triples))))[:300]
        _, examples, dropped = sft.build_examples(tok, longest, spec, seq, cfg.max_length)
        assert dropped == 0, (name, cfg.format, dropped)
        assert sft.check_answers_survive_tokenizer(tok, fit, spec) >= 0.9, name
