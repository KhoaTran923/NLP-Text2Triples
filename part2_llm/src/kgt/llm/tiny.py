"""A tiny randomly initialised model and tokenizer, built offline.

Purpose: run the *whole* pipeline (tokenize -> train a few steps -> generate ->
parse -> score) on a CPU in seconds, in the unit tests and with
``model: tiny:causal`` / ``model: tiny:seq2seq`` in a config. Nothing is
downloaded. The models are far too small to learn the task; they only prove
that the code path works before real GPU time is spent.

* ``tiny:causal``   a 2-layer Qwen2-architecture decoder (same module names as
  the real Qwen models, so the LoRA target detection is exercised) with a
  ChatML chat template that understands ``enable_thinking`` like Qwen3's.
* ``tiny:seq2seq``  a 2-layer T5 encoder-decoder, no chat template.
"""
from __future__ import annotations

from typing import Iterable

from .format import FORMATS, PromptSpec, instruction

TINY_PREFIX = "tiny:"

# ChatML, plus the Qwen3 behaviour for enable_thinking=False: the generation
# prompt already contains an empty reasoning block.
_CHATML_TEMPLATE = (
    "{%- for m in messages %}"
    "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)

# Always part of the BPE training text, so the (long) instruction of every
# format compresses to a few tokens and prompts stay short.
_BASE_CORPUS = [instruction(PromptSpec(fmt=fmt)) for fmt in FORMATS] + [
    "Alan Bean was born in Wheeler, Texas and worked as a test pilot.",
    "Alan_Bean | birthPlace | Wheeler,_Texas",
    '[{"subject": "Alan_Bean", "predicate": "birthPlace", "object": "Wheeler,_Texas"}]',
    "<triplet> Alan_Bean <subj> Wheeler,_Texas <obj> birthPlace",
    "<|im_start|>system <|im_start|>user <|im_start|>assistant Text: Triples:",
]


def is_tiny(model_name: str) -> bool:
    return model_name.startswith(TINY_PREFIX)


def build_tiny_tokenizer(kind: str, corpus: Iterable[str] | None = None, vocab_size: int = 800):
    """Byte-level BPE trained on ``corpus``; byte-level means any text round-trips exactly."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<pad>", "</s>", "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(_BASE_CORPUS + list(corpus or []), trainer)

    if kind == "causal":
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>", unk_token="<unk>"
        )
        fast.chat_template = _CHATML_TEMPLATE
    elif kind == "seq2seq":
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
        )
    else:
        raise ValueError(f"kind must be 'causal' or 'seq2seq', got {kind!r}")
    return fast


def build_tiny_model(kind: str, tokenizer, hidden: int = 64, layers: int = 2, heads: int = 4):
    """Random weights; the caller seeds torch beforehand for reproducibility."""
    vocab = len(tokenizer)
    if kind == "causal":
        from transformers import Qwen2Config, Qwen2ForCausalLM

        config = Qwen2Config(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=2 * hidden,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=heads,
            max_position_embeddings=2048,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=None,
        )
        return Qwen2ForCausalLM(config)
    if kind == "seq2seq":
        from transformers import T5Config, T5ForConditionalGeneration

        config = T5Config(
            vocab_size=vocab,
            d_model=hidden,
            d_kv=hidden // heads,
            d_ff=2 * hidden,
            num_layers=layers,
            num_decoder_layers=layers,
            num_heads=heads,
            dropout_rate=0.0,           # memorising a handful of samples must be deterministic
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            decoder_start_token_id=tokenizer.pad_token_id,
        )
        return T5ForConditionalGeneration(config)
    raise ValueError(f"kind must be 'causal' or 'seq2seq', got {kind!r}")


def build_tiny(model_name: str, corpus: Iterable[str] | None = None):
    """``"tiny:causal"`` -> ``(model, tokenizer)``."""
    kind = model_name[len(TINY_PREFIX):]
    tokenizer = build_tiny_tokenizer(kind, corpus)
    return build_tiny_model(kind, tokenizer), tokenizer
