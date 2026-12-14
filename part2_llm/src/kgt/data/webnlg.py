"""Loading GEM/web_nlg (English) from the parquet files HuggingFace converts itself.

The dataset repo still ships a loading script (``web_nlg.py``), which recent
``datasets`` releases may refuse to run, so we read the converted parquet files
directly. The data is licensed cc-by-nc-sa-4.0: it is downloaded into a local cache
directory (``KGT_DATA_DIR`` or ``./data``, git-ignored) and never committed.

The original corpus is data-to-text (triples -> text); the task here is the
reverse, so every (text, triple set) pair becomes one :class:`Sample`:

* ``train``: one row = one text (``target``) and its triple set;
* ``validation``/``test``: one row = one triple set with several reference texts
  (``references``); each reference text becomes its own sample.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Tried in order. The ``/api/.../parquet`` route may fail; the ``refs/convert/parquet`` branch
# serves the same bytes (sha256 checked for train/validation).
PARQUET_URLS = (
    "https://huggingface.co/datasets/GEM/web_nlg/resolve/refs%2Fconvert%2Fparquet/en/{split}/0000.parquet",
    "https://huggingface.co/api/datasets/GEM/web_nlg/parquet/en/{split}/0.parquet",
)
SPLITS = ("train", "validation", "test")
# Train categories held out of `fit` to build val_hard. Chosen because, measured on the data, they
# resemble the unseen-category part of test: 91.1% unseen entities and 48 unseen predicates
# (test unseen categories: 85.6% and 31).
VAL_HARD_HOLDOUT = ("WrittenWork", "Politician")

Triple = tuple[str, str, str]


@dataclass(frozen=True)
class Sample:
    sample_id: str          # gem_id, plus "#k" for the k-th reference of a validation/test row
    split: str
    text: str
    triples: tuple[Triple, ...]   # raw (un-normalized) triples, in dataset order
    category: str
    webnlg_id: str

    @property
    def n_triples(self) -> int:
        return len(self.triples)


def split_triple(line: str) -> Triple:
    """``'Alan_Bean | birthPlace | Wheeler,_Texas'`` -> ``('Alan_Bean', 'birthPlace', 'Wheeler,_Texas')``."""
    parts = line.split(" | ")
    if len(parts) != 3:
        raise ValueError(f"triple does not split into 3 parts on ' | ': {line!r}")
    return parts[0], parts[1], parts[2]


def data_dir(cache_dir: str | os.PathLike | None = None) -> Path:
    return Path(cache_dir or os.environ.get("KGT_DATA_DIR") or "data")


def parquet_path(split: str, cache_dir: str | os.PathLike | None = None) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return data_dir(cache_dir) / f"{split}.parquet"


def ensure_split(split: str, cache_dir: str | os.PathLike | None = None, download: bool = True) -> Path:
    """Return the local parquet path, downloading it first if missing."""
    path = parquet_path(split, cache_dir)
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(f"{path} not found (download disabled)")
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for template in PARQUET_URLS:
        url = template.format(split=split)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "kgt-data-loader/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
        except OSError as exc:  # urllib.error.URLError / HTTPError are OSError subclasses
            errors.append(f"{url}: {exc}")
            continue
        if payload[:4] == b"PAR1":
            break
        errors.append(f"{url}: not a parquet file")
    else:
        raise RuntimeError(f"could not download the {split} split:\n  " + "\n  ".join(errors))
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return path


def to_samples(rows: Iterable[dict], split: str) -> list[Sample]:
    """Expand dataset rows (dicts with the GEM fields) into per-text samples."""
    samples: list[Sample] = []
    for row in rows:
        triples = tuple(split_triple(t) for t in row["input"])
        references = list(row["references"]) if row["references"] is not None else []
        texts = references if references else [row["target"]]
        for k, text in enumerate(texts):
            sid = f"{row['gem_id']}#{k}" if references else row["gem_id"]
            samples.append(Sample(sid, split, text, triples, row["category"], row["webnlg_id"]))
    return samples


def load_samples(split: str, cache_dir: str | os.PathLike | None = None, download: bool = True) -> list[Sample]:
    import pandas as pd  # local import: the evaluation code must not need pandas

    frame = pd.read_parquet(ensure_split(split, cache_dir, download))
    return to_samples(frame.to_dict("records"), split)


def categories(samples: Iterable[Sample]) -> frozenset[str]:
    return frozenset(s.category for s in samples)


def is_unseen_category(sample: Sample, train_categories: frozenset[str]) -> str:
    """``'unseen'`` if the sample's DBpedia category never occurs in train, else ``'seen'``."""
    return "unseen" if sample.category not in train_categories else "seen"


def val_hard_split(
    train: Sequence[Sample], holdout: Sequence[str] = VAL_HARD_HOLDOUT
) -> tuple[list[Sample], list[Sample]]:
    """Split train by whole categories into ``(fit, held_out)``.

    Splitting by whole categories (never by row) keeps rows of one category together,
    but the same triple set can appear under two categories: 18 triple sets occur on both
    sides (53 held-out rows); 7 of those rows are among the 1,000 val_hard rows used in the
    experiments (measured: they raise val_hard micro-F1 by about 0.001).
    """
    held = set(holdout)
    unknown = held - categories(train)
    if unknown:
        raise ValueError(f"categories not in train: {sorted(unknown)}")
    fit = [s for s in train if s.category not in held]
    out = [s for s in train if s.category in held]
    return fit, out
