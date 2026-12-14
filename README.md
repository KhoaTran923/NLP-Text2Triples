# Text-to-Triples on WebNLG+ 2020

Extract (subject, predicate, object) triples from English text and merge them
into a knowledge graph. The project compares two methods on the same data and metric:

1. an encoder–decoder Transformer implemented from scratch and trained from zero;
2. supervised fine-tuning of a pretrained LLM with fewer than 6B parameters.

The two methods live in separate places:

```
src/ configs/ tests/ data/ results/   method 1: Transformer from scratch (this README)
part2_llm/                            method 2: fine-tuned LLM, self-contained (code, tests, notebooks, results)
```

Method 2 (Qwen3-4B + LoRA, GRPO, test-time consensus) is documented in
[part2_llm/README.md](part2_llm/README.md) (in Vietnamese).

This README covers method 1: data, evaluator, tables and figures. The technical document
[docs/tai_lieu_ky_thuat.pdf](docs/tai_lieu_ky_thuat.pdf) (in Vietnamese) gives
the approach, the improvements and every experiment in detail.

## Requirements

- Python ≥ 3.10. Tested with Python 3.14.7, PyTorch 2.14.1 (CUDA 13.0) on
  Windows 11 with an RTX 5080 (16 GB). The RTX 50 series needs a PyTorch build
  for CUDA ≥ 12.8.
- `src/data` and `src/eval` need only the standard library; `src/eval/figures.py`
  also needs matplotlib.
- The models need `torch`, `tokenizers`, `PyYAML` and `numpy` (`requirements.txt`).

```bash
python -m venv .venv
.venv/Scripts/activate                      # Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .   # 147 tests; those needing torch or the tokenizer skip without them
```

## Data

```bash
python -m src.data.download      # raw GEM WebNLG JSON, checked against SHA-256
python -m src.data.build_pairs   # data/processed/{train,val,val_1k,test}.jsonl
python -m src.data.val_hard      # data/processed/{fit,val_hard_dev,val_hard_eval}.jsonl
```

Format, construction rules and statistics: [data/README.md](data/README.md).
The tokenizer (`data/tokenizer/bpe_8000.json`) is tracked. It is learned on
train only and can be rebuilt with `python -m src.tokenizer.train_bpe --vocab-size 8000`.

## Output format and evaluation

A model writes one line per text, `results/predictions/<run>.<method>.<split>.jsonl`:

```
{"id": "test-00000-0", "raw_output": "<S> Trane <P> foundingDate <O> 1913-01-01 <S> Trane <P> location <O> Ireland"}
```

Every method-1 number comes from one scorer, `src/eval/metrics.py`. Its code
has not changed since the first commit. Method 2 reports its numbers with its own
evaluator (`part2_llm/src/kgt/eval`);
[part2_llm/docs/scorer_crosscheck.md](part2_llm/docs/scorer_crosscheck.md)
compares the two on the same predictions.

```bash
python -m src.eval.metrics --pred results/predictions/RUN.test.jsonl --gold data/processed/test.jsonl \
    --train data/processed/train.jsonl --out results/metrics/RUN.test.json
```

- **Metrics:** micro P/R/F1 over full triples, macro F1, exact-set accuracy and
  the unparseable rate.
- **Matching:** triples are compared in a canonical form (`src/data/canon.py`).
  Duplicates count once, and order does not matter.
- **Breakdowns:** by number of triples, category, seen/unseen category,
  predicate frequency in train and triple in / not in train.
- **Per-text file:** the scorer also writes `RUN.test.examples.jsonl`, used for
  error analysis.

## Method 1: train, predict, score

Configuration: `configs/transformer_base.yaml`, a Transformer base (6+6 layers,
d_model 512, 8 heads, d_ff 2048). Any value can be overridden with `--set`.
A run writes `results/runs/<run>/`:
- `config.yaml`;
- `train_log.csv` (per epoch) and `steps.csv` (every 100 steps);
- `meta.json`;
- `best.pt`, the checkpoint with the best greedy micro F1 on `val_1k`
  (git-ignored).

```bash
# sanity check: memorise one batch (~20 s, must print PASSED)
python -m src.train_transformer --config configs/transformer_base.yaml --overfit-batch
# baseline (Post-LN), seed 13; other seeds: --run-name transformer_base-s2 --seed 2
python -m src.train_transformer --config configs/transformer_base.yaml
# final model: Pre-LN + copy mechanism + EntitySwap, three seeds
python -m src.train_transformer --config configs/transformer_base.yaml --run-name transformer_preln_copy_swap \
    --set model.norm_first=true model.copy=true data.entity_swap=0.5
python -m src.train_transformer --config configs/transformer_base.yaml --run-name transformer_preln_copy_swap-s2 \
    --seed 2 --set model.norm_first=true model.copy=true data.entity_swap=0.5
python -m src.train_transformer --config configs/transformer_base.yaml --run-name transformer_preln_copy_swap-s3 \
    --seed 3 --set model.norm_first=true model.copy=true data.entity_swap=0.5
```

Decode a split with greedy decoding (default) or beam search, optionally with
constrained entities, and score it. The method name in the output files is built
from the settings, e.g. `greedy`, `beam4-lp1`, `beam4-lp1-ent`.

```bash
python -m src.predict_transformer --run results/runs/transformer_preln_copy_swap --split test \
    --beam-size 4 --length-penalty 1 --constrain-entities --score
```

Final configuration: keep a triple when at least 2 of the 3 seeds predict it,
then score the vote.

```bash
python -m src.eval.vote --pred results/predictions/transformer_preln_copy_swap{,-s2,-s3}.beam4-lp1-ent.test.jsonl \
    --out results/predictions/vote3_transformer_preln_copy_swap.beam4-lp1-ent.test.jsonl
python -m src.eval.metrics --pred results/predictions/vote3_transformer_preln_copy_swap.beam4-lp1-ent.test.jsonl \
    --gold data/processed/test.jsonl --train data/processed/train.jsonl \
    --out results/metrics/vote3_transformer_preln_copy_swap.beam4-lp1-ent.test.json
```

## Tables and figures

```bash
# ablation: mean ± std over seeds and a paired t-test against the first variant; RUN@METHOD picks another decoding
python -m src.eval.ablation --split test --method beam4-lp1 \
    --variant Pre-LN transformer_preln transformer_preln-s2 transformer_preln-s3 \
    --variant "Pre-LN + copy + EntitySwap" transformer_preln_copy_swap transformer_preln_copy_swap-s2 \
        transformer_preln_copy_swap-s3
# F1 by number of triples, category, predicate frequency and predicate; one --system per model
python -m src.eval.breakdown --split test --system "Pre-LN" transformer_preln.beam4-lp1 \
    transformer_preln-s2.beam4-lp1 transformer_preln-s3.beam4-lp1 \
    --system "Final" vote3_transformer_preln_copy_swap.beam4-lp1-ent --out results/breakdown.test.md
# loss curves and the warm-up experiment, PDF + PNG in results/figures/
python -m src.eval.figures
```

The generated tables are in `results/ablation.*.md` and `results/breakdown.test.md`.
`src.eval.breakdown` reads the per-text files `results/metrics/*.examples.jsonl`. These are not committed,
except the one of the final configuration. Rebuild the others with `src.eval.metrics` first.

## Results

Test set (5,150 texts) with beam search (4 beams, length penalty α = 1.0). Each
row adds one change to the one above it. Rows marked with ± show the mean and
standard deviation over seeds 13, 2 and 3. The vote row is one ensemble of
those three seeds.

| Model | P | R | F1 | Exact-set | F1 seen categories | F1 unseen categories | F1 val |
|---|---|---|---|---|---|---|---|
| Baseline (Post-LN) | 0.226 | 0.246 | 0.236 ± 0.007 | 0.043 | 0.414 | 0.003 | 0.811 |
| + Pre-LN | 0.316 | 0.301 | 0.308 ± 0.004 | 0.120 | 0.524 | 0.009 | 0.915 |
| + copy mechanism + EntitySwap | 0.392 | 0.392 | 0.392 ± 0.005 | 0.164 | 0.610 | 0.094 | 0.908 |
| + constrained entities | 0.396 | 0.400 | 0.398 ± 0.005 | 0.169 | 0.621 | 0.096 | 0.911 |
| + vote of 3 seeds (final) | 0.620 | 0.403 | **0.489** | 0.188 | 0.680 | 0.136 | 0.927 |

- Val shares 99.2% of its triples with train, so val F1 is high for every
  model. Test is far harder: only 36% of its triples occur in train, and three
  of its categories are absent from train.
- Test was scored three times:
  1. the first ablation, after Pre-LN had been chosen on val;
  2. EntitySwap;
  3. the final configuration, fixed beforehand.

  After the first run, every change was chosen on `val_hard` (held-out train
  categories), not on test. The technical document gives the order of the
  experiments and all intermediate results.