# Data: WebNLG+ 2020 (English) as Text-to-Triples pairs

Source: [`GEM/web_nlg`](https://huggingface.co/datasets/GEM/web_nlg), English
config, i.e. WebNLG 3.0 as used in the WebNLG+ 2020 challenge. Licence:
CC BY-NC-SA 4.0, so the data files themselves are not committed (see `.gitignore`).

## Build

Python ≥ 3.10, standard library only. Run from the repository root:

```bash
python -m src.data.download      # data/raw/*.json, checked against SHA-256
python -m src.data.build_pairs   # data/processed/*.jsonl + data/stats.json
python -m src.data.val_hard      # data/processed/{fit,val_hard_dev,val_hard_eval}.jsonl (optional)
python -m unittest discover -s tests -t .
```

`load_dataset("GEM/web_nlg", "en")` fails with `datasets>=4`, because the Hub
repository still uses a loading script (`web_nlg.py`). That script only points
at three JSON files on Google Cloud Storage, so `download.py` fetches them
directly and `build_pairs.py` rebuilds the examples. Fallback if those URLs
ever disappear: `pip install "datasets<4"` and
`load_dataset("GEM/web_nlg", "en", trust_remote_code=True)`.

The build is deterministic: the same raw files give byte-identical outputs on
any OS. `data/stats.json` records the SHA-256 of every raw and processed file,
and `tests/test_processed_data.py` checks your copy against it.

## Files in `data/processed/`

| File | Rows | Use |
|---|---:|---|
| `train.jsonl` | 35,426 | training; the tokenizer is fitted on this split only |
| `val.jsonl` | 4,464 | model selection, full run at the end |
| `val_1k.jsonl` | 1,000 | fast checkpoint selection during training |
| `test.jsonl` | 5,150 | final scores only, never for tuning |
| `fit.jsonl` | 29,745 | train without the categories WrittenWork and Politician |
| `val_hard_dev.jsonl` | 1,000 | checkpoint selection for runs trained on `fit` |
| `val_hard_eval.jsonl` | 2,957 | comparing runs trained on `fit` on unseen categories |

One line per (text, triple set) pair:

```json
{"id": "val-00000-0",
 "text": "The leader of Aarhus is Jacob Bundsgaard.",
 "triples": [["Aarhus", "leader", "Jacob Bundsgaard"]],
 "target": "<S> Aarhus <P> leader <O> Jacob Bundsgaard",
 "category": "Airport", "n_triples": 1, "seen_category": true,
 "set_id": "val-00000", "webnlg_id": "dev/Airport/1/Id1",
 "raw_triples": ["Aarhus | leader | Jacob_Bundsgaard"]}
```

| Field | Meaning |
|---|---|
| `id` | `<split>-<triple-set index>-<reference index>`, unique across splits |
| `text` | input sentence(s); whitespace runs collapsed (no other change) |
| `triples` | gold triples `[subject, predicate, object]`, canonical, de-duplicated, in dataset order |
| `target` | `triples` linearised as `<S> s <P> p <O> o <S> ...` (model output format) |
| `category` | DBpedia category of the triple set |
| `n_triples` | `len(triples)`, 1 to 7 |
| `seen_category` | `false` only for the test-only categories Film, Scientist, MusicalWork |
| `set_id` | shared by all reference texts of one triple set |
| `webnlg_id` | original WebNLG identifier |
| `raw_triples` | original `subject \| predicate \| object` strings, e.g. for the official scorer |

## Construction rules

- **Pairs.** Every reference text becomes its own example in all three splits.
  (GEM's loader does this for train only; val and test keep one row per triple
  set with a list of references.)
- **Canonical triples** (`src/data/canon.py`), the same function used on model
  predictions: `_` becomes a space, whitespace is collapsed, enclosing double
  quotes are removed; predicates keep their camelCase and matching is
  case-sensitive. A lenient variant (lowercase, no `(...)`, no quotes) exists
  for error analysis only.
- **Target order.** Triples keep the order of the dataset; the evaluator ignores order.
- **`val_1k`.** One text from each of 1,000 of the 1,667 val triple sets. Both
  choices come from SHA-256 hashes (salt `webnlg-val-1k`), so the subset does
  not depend on the Python version or a random seed. Rows are in hash order,
  so any prefix is itself a random subset: when generation is slow (LLM), use
  the first 500 rows.
- **`val_hard`** (`src/data/val_hard.py`). Val shares 99.2% of its triples
  with train, so it cannot tell whether a model generalises to new entities.
  `fit` holds out two train categories, the same as part 2 (LLM). Their texts,
  minus those whose triple set also occurs in `fit`, are split by triple set:
  `val_hard_dev` takes one text from each of 1,000 sets (SHA-256, salt
  `webnlg-val-hard-dev`) and `val_hard_eval` every text of the other 1,110 sets.
  In `val_hard_eval`, 81% of the gold entity mentions never occur in `fit`, 43%
  of the triples have a predicate that never occurs there, and only 8.5% of the
  triples occur there. Rows keep their fields; `seen_category` is false.
- **Checks.** The build stops if a triple does not split into exactly three
  fields, a field is empty after canonicalisation, a field contains `<S>`,
  `<P>` or `<O>`, or the split sizes differ from the published ones. None of
  these happen, no text is empty and no triple set collapses under canonicalisation.

## Statistics

From `data/stats.json`, which has more detail (per category, per triple count).

| Split | Triple sets | Texts | Texts with 1 triple | 2 triples | ≥3 triples | Texts in unseen categories |
|---|---:|---:|---:|---:|---:|---:|
| train | 13,211 | 35,426 | 7,686 | 6,948 | 20,792 | 0 |
| val | 1,667 | 4,464 | 961 | 875 | 2,628 | 0 |
| test | 1,779 | 5,150 | 1,013 | 1,026 | 3,111 | 2,361 (45.8%) |

Train has 372 distinct predicates, 3,193 distinct entities and 3,838 distinct
triples; val has 290 predicates, test 220.

Length in whitespace-separated words (p50 / p95 / p99 / max). Subword counts
will be higher; measure them with the tokenizer before fixing maximum lengths.

| Split | Text | Target (markers included) |
|---|---|---|
| train | 18 / 37 / 46 / 72 | 24 / 48 / 62 / 109 |
| val | 18 / 38 / 47 / 64 | 24 / 47 / 63 / 92 |
| test | 20 / 45 / 57 / 80 | 26 / 65 / 82 / 96 |

### Overlap with train: val is much easier than test

Triple shares are counted once per triple set.

| Subset | Texts also in train | Triples seen in train | Triples whose predicate never occurs in train | Such predicates |
|---|---:|---:|---:|---:|
| val | 20 | 99.2% | 0.0% | 0 |
| test, all | 0 | 36.6% | 16.7% | 39 |
| test, seen categories | 0 | 61.5% | 2.6% | 10 |
| test, unseen categories | 0 | 0.8% | 37.0% | 31 |

Consequences:

- Val scores will be far above test scores. Choosing checkpoints on val is
  still the rule, but the report should state this gap.
- On the unseen categories, more than a third of the gold triples use a
  predicate the training data never shows. A model trained only on WebNLG
  cannot produce those exactly. This bounds the scratch Transformer and is
  where a pretrained LLM can gain.
- A model that can only output triples seen in train, even without a single
  mistake, reaches at most recall 0.363 and micro F1 0.533 on test (0.016 on the
  unseen categories). Measured by scoring exactly that output with
  `src/eval/metrics.py`.

## Known quirks (kept as they are)

- Objects such as `"52.0"(minutes)` and `"Squeezed" or "smashed" fried chicken ...`
  start with a quote that does not enclose the whole value, so canonicalisation keeps it.
- Wiki markup remains in a few objects, e.g. `''Alvinegro` (the text says "Alvinegro").
- One object is a URL in angle brackets: `<http://www.ghampara.gov.lk/>`.
- 93 train texts occur more than once: 46 with the same triples (repeated
  triple sets) and 47 with different triples, i.e. one sentence, two labels.
  20 val texts also occur in train.