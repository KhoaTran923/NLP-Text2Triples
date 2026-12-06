# Text-to-Triples on WebNLG+ 2020

Extract (subject, predicate, object) triples from English text and merge them
into a knowledge graph. Two methods are compared on the same data and metric:

1. a Transformer encoder–decoder implemented from scratch and trained from zero;
2. supervised fine-tuning of a pretrained LLM with fewer than 3B parameters.

## Quick start: data

Python ≥ 3.10

```bash
python -m src.data.download      # raw GEM WebNLG JSON, checked against SHA-256
python -m src.data.build_pairs   # data/processed/{train,val,val_1k,test}.jsonl
python -m unittest discover -s tests -t .
```

Format, construction rules and statistics: [data/README.md](data/README.md).

## Environment for the models

Tested with Python 3.14, PyTorch 2.14.1 (CUDA 13.0) on Windows 11.

```bash
python -m venv .venv
.venv/Scripts/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .   # tests needing torch or the tokenizer skip without them
```

## Output format

Both models emit the triples of a text as one line:

```
<S> Trane <P> foundingDate <O> 1913-01-01 <S> Trane <P> location <O> Ireland
```

## Evaluation

Every reported number comes from one scorer, `src/eval/metrics.py`. Models only
write their raw outputs; they never parse or score them themselves.

1. Write predictions to `results/predictions/<run>.<split>.jsonl`, one line per
   text of the split: `{"id": "test-00000-0", "raw_output": "<S> ... <P> ... <O> ..."}`.
   `raw_output` is the decoded output with special tokens removed (keep
   `<S> <P> <O>`) and no other post-processing.
2. Score it:

   ```bash
   python -m src.eval.metrics --pred results/predictions/RUN.test.jsonl \
       --gold data/processed/test.jsonl --out results/metrics/RUN.test.json
   ```

   Besides the metrics JSON this writes `RUN.test.examples.jsonl`: for every text
   the gold triples, the raw output, the parsed prediction and its own F1. Tables,
   plots and error analysis start from these two files. The scorer stops if a
   prediction id is missing, unknown or repeated (`--allow-missing` scores
   missing ones as empty outputs).

For text *i* with predicted triples *P_i* and gold triples *G_i*, both sets of
canonical triples (`src/data/canon.py`), so a repeated prediction counts once and
order does not matter. A triple counts only if subject, predicate and object all match.

| Metric | Definition |
|---|---|
| Micro precision / recall | Σ\|P_i ∩ G_i\| / Σ\|P_i\| and Σ\|P_i ∩ G_i\| / Σ\|G_i\| |
| Micro F1 | 2PR / (P + R) |
| Macro F1 | mean over texts of 2\|P_i ∩ G_i\| / (\|P_i\| + \|G_i\|) |
| Exact-set accuracy | share of texts with P_i = G_i |
| Unparseable rate | share of outputs that are empty, yield no valid triple or contain a malformed piece (`src/eval/parse.py`); their valid triples still count |

The JSON also breaks the scores down by number of gold triples (1, 2, ≥3 and
1–7), by category and by seen/unseen category; at triple level by how often the
predicate occurs in train (0, 1–9, 10–99, 100–999, ≥1000) and by whether the
triple itself occurs in train. `lenient` repeats the scores after lowercasing
and dropping parenthesised text and quotes, to measure surface-form errors.
`kg` merges all triples of the split into one graph per side and compares
edges, nodes and predicates.

In code, e.g. for a validation loop or a GRPO reward:

```python
from src.eval.metrics import corpus_scores, score_example

corpus_scores(outputs, [row["triples"] for row in rows])["micro_f1"]
score_example(completion, gold_triples).f1   # .parse_ok for a format bonus
```

Each metrics file records the evaluator version and a fingerprint, a hash of
the scoring code (`canon.py`, `linearize.py`, `parse.py`, `metrics.py`). Once the
evaluator is frozen, changing any of these files means bumping
`EVALUATOR_VERSION` and re-scoring every run.

## Method 1: Transformer from scratch

An encoder–decoder Transformer (Vaswani et al., 2017) written from basic tensor
operations: attention, masks, LayerNorm, positional encoding and decoding are
our own code (`src/transformer/`). `nn.Transformer*`, `nn.MultiheadAttention`,
`F.scaled_dot_product_attention` and `nn.LayerNorm` are used only in the tests,
as references, and a test checks that the model code never calls them.

**Tokenizer.** One byte-level BPE vocabulary for sources and targets, learned on
train only; `<pad> <bos> <eos> <unk> <S> <P> <O>` have ids 0–6. Fields of a
target are encoded like words of the text, so an entity gets the same ids in
both. The tokenizers in `data/tokenizer/` are tracked and can be rebuilt
deterministically:

```bash
python -m src.tokenizer.train_bpe --vocab-size 8000    # bpe_8000.json + bpe_8000.stats.json
```

**Baseline** (`configs/transformer_base.yaml`): Transformer base, 6+6 layers,
d_model 512, 8 heads, d_ff 2048, dropout 0.1, Post-LN, tied embeddings,
48,242,496 parameters with the 8k vocabulary. Label-smoothed cross-entropy
(0.1), Adam (0.9, 0.98, 1e-9), Noam schedule with 4,000 warm-up steps, gradient
clipping 1.0, bf16 autocast, batches of ≤ 4,096 padded tokens grouped by length.
After every epoch the script computes the loss on all of val, decodes `val_1k`
greedily and scores it with `src/eval/metrics.py`. It keeps the checkpoint with
the best val_1k micro F1 (ties: lower val NLL) and stops after 10 epochs
without improvement (60 at most). Evaluation runs in float32, so a text's output
(almost) never depends on which texts share its batch.

```bash
# 1. sanity check: memorise one batch of 64 texts (~20 s; must print PASSED)
python -m src.train_transformer --config configs/transformer_base.yaml --overfit-batch
# 2. short trial run
python -m src.train_transformer --config configs/transformer_base.yaml --run-name smoke --max-epochs 2
# 3. baseline
python -m src.train_transformer --config configs/transformer_base.yaml
# variants: override any config value, e.g. Pre-LN
python -m src.train_transformer --config configs/transformer_base.yaml --run-name preln --set model.norm_first=true
```

| File | Content |
|---|---|
| `config.yaml` | configuration actually used, overrides included |
| `train_log.csv` | per epoch: train/val loss, val NLL and perplexity, learning rate, val_1k P/R/F1, macro F1, exact-set accuracy, unparseable rate, outputs without `<eos>`, timings, VRAM |
| `steps.csv` | every 100 steps: loss, learning rate, gradient norm, tokens/s |
| `meta.json` | parameters, hardware, versions, git commit, data and tokenizer SHA-256, evaluator fingerprint, best epoch, stop reason, total time, peak VRAM |
| `val_1k.best.jsonl` | greedy outputs of the best checkpoint, in the prediction format above |
| `best.pt` | best checkpoint (git-ignored; load with `src.transformer.runtime.load_checkpoint`) |

**Predictions** for val and test come from `src/predict_transformer.py`. It
loads `best.pt` and decodes a whole split, greedily or with beam search, in
float32 unless `--bf16` is given. Beam search ranks hypotheses by
log P / ((5 + length) / 6)^α, the GNMT length penalty, with α = 0.6 by default.
It stops a text only when no unfinished prefix can still beat its k best
finished hypotheses: a prefix's log P only falls as it grows, so it can reach at
most log P / ((5 + max_len) / 6)^α (the bound used by tensor2tensor). Stopping
early therefore never changes the result. `--stopping first_k` switches to
fairseq's rule, which stops as soon as k hypotheses have finished; on this task
it stops too early, because at every triple boundary `<eos>` competes with
`<S>`, so short outputs fill the k places before a longer, better one ends.
Tests check beam search against a plain version that runs every step, and that
beam size 1 with α = 0 gives the greedy output.

```bash
python -m src.predict_transformer --run results/runs/transformer_base --split val --score
python -m src.predict_transformer --run results/runs/transformer_base --split test --beam-size 4 --score
```

This writes `results/predictions/transformer_base.<greedy|beam4>.<split>.jsonl`
(beam settings other than the defaults go into the name, e.g. `beam4-lp1-first_k`)
and, next to it, a `.meta.json` with the checkpoint, data and tokenizer hashes,
decoding settings, time and the number of outputs cut at `max_len`. `--score`
then runs the evaluator, which writes
`results/metrics/transformer_base.<greedy|beam4>.<split>.json`. `--batch-size`
counts decoder rows (texts × beams), so beam 4 decodes 125 texts per batch at the
default of 500.

## Repository layout

```
src/data/         download.py, build_pairs.py, canon.py, linearize.py, jsonl.py
src/eval/         parse.py, metrics.py
src/tokenizer/    train_bpe.py (learn the BPE), bpe.py (TripleTokenizer)
src/transformer/  masks, attention, layers, model, loss, schedule, data (batching),
                  decode (greedy, beam search), runtime (shared by the two scripts below)
src/train_transformer.py     training loop of method 1 (and the --overfit-batch check)
src/predict_transformer.py   predictions of method 1 for val / test (greedy or beam)
configs/          run configurations (YAML)
tests/            unit tests (python -m unittest discover -s tests -t .)
data/             README.md, stats.json and tokenizer/ are tracked; raw/ and processed/ are generated
results/          runs/, predictions/ and metrics/ (created by the runs)
```
