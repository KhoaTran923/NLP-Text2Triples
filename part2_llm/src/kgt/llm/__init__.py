"""Bài 2: supervised fine-tuning of a pretrained LLM (< 6B parameters).

Modules:

* ``format``       prompts, the three answer formats, parsing (no torch needed)
* ``config``       one flat config object, read from YAML/JSON
* ``modeling``     loading model + tokenizer, precision, LoRA
* ``sft``          tokenization with the loss on the answer only + training loop (CLI)
* ``generate``     batched generation -> parse -> ``kgt.eval.score`` (CLI)
* ``count_tokens`` experiment A1 without a GPU: answer length per format/tokenizer (CLI)
* ``tiny``         a tiny random model + tokenizer built offline, for smoke tests

Only ``format`` is imported here, so ``import kgt.llm`` works without torch.
"""
from .format import (
    ALT_SEP,
    FORMATS,
    PromptSpec,
    build_messages,
    decode_ids,
    encode_prompt,
    instruction,
    linearize,
    parse_output,
    plain_prompt,
    render_prompt,
    strip_thinking,
)

__all__ = [
    "ALT_SEP",
    "FORMATS",
    "PromptSpec",
    "build_messages",
    "decode_ids",
    "encode_prompt",
    "instruction",
    "linearize",
    "parse_output",
    "plain_prompt",
    "render_prompt",
    "strip_thinking",
]
