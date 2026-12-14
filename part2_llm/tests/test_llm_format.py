"""kgt.llm.format and kgt.llm.config: no torch needed."""
import json

import pytest

from kgt.data.webnlg import parquet_path
from kgt.eval import normalize_set
from kgt.llm.config import LLMConfig, load_config
from kgt.llm.format import (
    ALT_SEP,
    FORMATS,
    PromptSpec,
    build_messages,
    encode_prompt,
    instruction,
    linearize,
    parse_output,
    plain_prompt,
    render_prompt,
    strip_thinking,
)

TRIPLES = [
    ("Alan_Bean", "birthPlace", "Wheeler,_Texas"),
    ("Alan_Bean", "occupation", "Test_pilot"),
    ("Apollo_12", "operator", "NASA"),
]
# Things that really occur in WebNLG: quoted literals, parentheses, non-ASCII,
# numbers, a subject that looks like a numbered list item, an object in <...>.
TRICKY = [
    ("Aarhus_Airport", "location", '"Aarhus, Denmark"'),
    ("Turn_Me_On_(album)", "runtime", "35.1"),
    ("1._FC_Köln", "manager", "Peter_Stöger"),
    ("Ampara_Hospital", "website", "<http://www.ghampara.gov.lk/>"),
    ("Bărăgan", "country", "Türk_Şehitleri_Anıtı"),
]


# ----------------------------------------------------------------- linearize
def test_linearize_gem_is_the_dataset_form_one_triple_per_line():
    assert linearize(TRIPLES, "gem") == (
        "Alan_Bean | birthPlace | Wheeler,_Texas\n"
        "Alan_Bean | occupation | Test_pilot\n"
        "Apollo_12 | operator | NASA"
    )


def test_linearize_rebel_writes_a_shared_subject_once():
    assert linearize(TRIPLES, "rebel") == (
        "<triplet> Alan_Bean <subj> Wheeler,_Texas <obj> birthPlace <subj> Test_pilot <obj> occupation "
        "<triplet> Apollo_12 <subj> NASA <obj> operator"
    )


def test_linearize_json_is_valid_json():
    data = json.loads(linearize(TRIPLES, "json"))
    assert data[0] == {"subject": "Alan_Bean", "predicate": "birthPlace", "object": "Wheeler,_Texas"}
    assert len(data) == 3


def test_linearize_rejects_unknown_format():
    with pytest.raises(ValueError):
        linearize(TRIPLES, "xml")


# ---------------------------------------------------------------- round trip
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("triples", [TRIPLES, TRICKY, TRIPLES[:1]])
def test_round_trip_is_exact(fmt, triples):
    # rebel regroups by subject, so compare as sets (the metric does the same)
    assert set(parse_output(linearize(triples, fmt), fmt)) == set(triples)


@pytest.mark.parametrize("fmt", ["gem", "json"])
def test_round_trip_keeps_order_and_duplicates(fmt):
    triples = TRIPLES + TRIPLES[:1]
    assert parse_output(linearize(triples, fmt), fmt) == triples


@pytest.mark.parametrize("fmt", FORMATS)
def test_spaces_variant_is_equal_under_the_metric(fmt):
    text = linearize(TRIPLES + TRICKY, fmt, spaces=True)
    assert "_" not in text
    assert normalize_set(parse_output(text, fmt)) == normalize_set(TRIPLES + TRICKY)


def test_alt_separator_round_trip():
    text = linearize(TRIPLES, "gem", sep=ALT_SEP)
    assert "\n" not in text
    assert parse_output(text, "gem") == TRIPLES


@pytest.mark.skipif(not all(parquet_path(s).exists() for s in ("train", "validation")),
                    reason="WebNLG parquet files not in KGT_DATA_DIR or ./data")
def test_round_trip_on_the_real_dataset():
    from kgt.data import load_samples

    sets = {s.triples for split in ("train", "validation") for s in load_samples(split, download=False)}
    for fmt in FORMATS:
        for spaces in (False, True):
            for triples in sets:
                parsed = parse_output(linearize(triples, fmt, spaces=spaces), fmt)
                assert normalize_set(parsed) == normalize_set(triples), (fmt, spaces, triples)


# ----------------------------------------------------------- broken outputs
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("text", ["", "   \n ", "I cannot find any triples.", "<think>still thinking"])
def test_unparsable_output_is_none(fmt, text):
    assert parse_output(text, fmt) is None


def test_gem_drops_broken_lines_and_keeps_the_rest():
    text = "Triples:\nA | p | x\nB | q\n- C | r | z\nD | s | t | extra\nE | u |"
    assert parse_output(text, "gem") == [("A", "p", "x"), ("C", "r", "z")]


def test_gem_tolerates_missing_spaces_around_the_bar():
    assert parse_output("A|p|x", "gem") == [("A", "p", "x")]


def test_gem_does_not_mistake_an_entity_for_a_numbered_list():
    assert parse_output("1. FC Köln | manager | Peter Stöger", "gem") == [("1. FC Köln", "manager", "Peter Stöger")]


def test_rebel_drops_incomplete_segments():
    text = "noise <triplet> A <subj> x <obj> p <subj> y <triplet> <subj> z <obj> q <triplet> B <subj> w <obj>"
    assert parse_output(text, "rebel") == [("A", "p", "x")]


def test_json_salvages_a_truncated_list():
    full = linearize(TRIPLES, "json")
    assert parse_output(full[: full.rfind("{") + 20], "json") == TRIPLES[:2]


def test_json_accepts_other_shapes():
    assert parse_output('Here: [["A", "p", "x"], {"s": "B", "p": "q", "o": 3}]', "json") == [
        ("A", "p", "x"), ("B", "q", "3")]
    assert parse_output('{"triples": [{"head": "A", "relation": "p", "tail": "x"}]}', "json") == [("A", "p", "x")]
    assert parse_output('[{"subject": "A"}, 5, ["a", "b"], {"subject": "A", "predicate": "p", "object": null}]',
                        "json") is None


def test_parse_rejects_unknown_format():
    with pytest.raises(ValueError):
        parse_output("A | p | x", "xml")


# ------------------------------------------------------------------ thinking
def test_strip_thinking():
    assert strip_thinking("<think>\nA | wrong | y\n</think>\n\nA | p | x") == "\n\nA | p | x"
    assert strip_thinking("reasoning without opening tag</think>A | p | x") == "A | p | x"
    assert strip_thinking("<think>never closed A | p | x") == ""
    assert strip_thinking("A | p | x") == "A | p | x"


def test_triples_drafted_inside_the_reasoning_are_not_counted():
    assert parse_output("<think>maybe A | wrong | y</think>A | p | x", "gem") == [("A", "p", "x")]


# -------------------------------------------------------------------- prompt
class FakeChatTokenizer:
    """Records what the chat template was called with."""

    chat_template = "yes"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        self.kwargs = kwargs
        assert tokenize is False and add_generation_prompt is True
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens):
        self.add_special_tokens = add_special_tokens
        self.text = text

        class Encoded:
            input_ids = [ord(c) for c in text]

        return Encoded()


class FakePlainTokenizer(FakeChatTokenizer):
    chat_template = None


@pytest.mark.parametrize("fmt", FORMATS)
def test_instruction_names_the_format(fmt):
    text = instruction(PromptSpec(fmt=fmt))
    assert {"gem": "subject | predicate | object", "rebel": "<triplet>", "json": "JSON"}[fmt] in text
    assert "||" in instruction(PromptSpec(fmt="gem", sep=ALT_SEP))


def test_build_messages_with_few_shot():
    spec = PromptSpec()
    messages = build_messages("New text.", spec, few_shot=[("Old text.", TRIPLES[:1])])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "Alan_Bean | birthPlace | Wheeler,_Texas"
    assert messages[-1]["content"] == "New text."


def test_plain_prompt_ends_where_the_answer_starts():
    prompt = plain_prompt("New text.", PromptSpec(), few_shot=[("Old text.", TRIPLES[:1])])
    assert prompt.endswith("Text: New text.\nTriples:\n")
    assert "Text: Old text.\nTriples:\nAlan_Bean | birthPlace | Wheeler,_Texas" in prompt


def test_render_prompt_passes_enable_thinking_only_when_set():
    tok = FakeChatTokenizer()
    render_prompt(tok, "x", PromptSpec())
    assert tok.kwargs == {}
    render_prompt(tok, "x", PromptSpec(enable_thinking=False))
    assert tok.kwargs == {"enable_thinking": False}


def test_prompt_style_selection():
    assert PromptSpec().uses_chat(FakeChatTokenizer()) is True
    assert PromptSpec().uses_chat(FakePlainTokenizer()) is False
    assert PromptSpec(style="plain").uses_chat(FakeChatTokenizer()) is False
    with pytest.raises(ValueError):
        PromptSpec(style="chat").uses_chat(FakePlainTokenizer())


def test_encode_prompt_adds_tokenizer_specials_only_for_plain_prompts():
    chat, plain = FakeChatTokenizer(), FakePlainTokenizer()
    encode_prompt(chat, "x", PromptSpec())
    encode_prompt(plain, "x", PromptSpec())
    assert chat.add_special_tokens is False     # the chat template already wrote them
    assert plain.add_special_tokens is True
    assert plain.text.endswith("Text: x\nTriples:\n")


# -------------------------------------------------------------------- config
def test_config_file_and_overrides(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"exp": "e1", "lr": "2e-5", "epochs": "2", "spaces": "true"}), encoding="utf-8")
    cfg = load_config(path, ["batch_size=4", "eval_sets=[\"val\"]", "model=tiny:causal", "enable_thinking=false"])
    assert cfg.lr == pytest.approx(2e-5) and cfg.epochs == 2 and cfg.spaces is True
    assert cfg.batch_size == 4 and cfg.eval_sets == ["val"] and cfg.model == "tiny:causal"
    assert cfg.enable_thinking is False
    assert cfg.prompt_spec() == PromptSpec("gem", True, "\n", "auto", False)


def test_config_yaml_scientific_notation(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "c.yaml"
    path.write_text("lr: 2e-5\nmax_train_samples: 100\nsep: ' || '\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.lr == pytest.approx(2e-5) and cfg.max_train_samples == 100 and cfg.sep == " || "


def test_config_rejects_typos_and_bad_values():
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(None, ["learning_rate=1e-4"])
    with pytest.raises(ValueError):
        load_config(None, ["format=xml"])
    with pytest.raises(ValueError):
        load_config(None, ["method=qlora"])


def test_config_refuses_val_hard_leakage_and_test_split():
    with pytest.raises(ValueError, match="leaks"):
        load_config(None, ["train_split=full"])                       # default eval_sets has val_hard
    load_config(None, ["train_split=full", 'eval_sets=["val"]'])      # fine
    load_config(None, ["train_split=full", "method=none"])            # no training, no leakage
    with pytest.raises(ValueError, match="allow_test"):
        load_config(None, ['eval_sets=["test"]'])


def test_shipped_configs_load():
    pytest.importorskip("yaml")
    from pathlib import Path

    paths = sorted((Path(__file__).resolve().parents[1] / "configs" / "llm").glob("*.yaml"))
    assert paths
    for path in paths:
        if "grpo" in path.name:                      # RL configs have their own class (extra fields)
            from kgt.llm.config import GRPOConfig

            cfg = load_config(path, cls=GRPOConfig)
        else:
            cfg = load_config(path)
        assert isinstance(cfg, LLMConfig) and cfg.exp != "debug", path


def test_config_new_fields_and_their_validation():
    cfg = load_config(None, ["gpu_mem_gb=14", "eval_every_epoch=true"])
    assert cfg.gpu_mem_gb == 14 and cfg.eval_every_epoch is True
    assert LLMConfig().gpu_mem_gb is None
    for bad in ("batch_size=0", "grad_accum=0", "epochs=0", "gen_batch_size=0", "max_new_tokens=0"):
        with pytest.raises(ValueError, match="at least 1"):
            load_config(None, [bad])
    with pytest.raises(ValueError, match="eval_every_epoch"):
        load_config(None, ["eval_every_epoch=true", "eval_sets=[]"])
