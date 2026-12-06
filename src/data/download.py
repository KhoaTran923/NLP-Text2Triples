"""Download the raw English WebNLG+ 2020 JSON files behind GEM/web_nlg into data/raw/ (--force: again).
datasets>=4 no longer runs the dataset's loading script, so we fetch the files it points at and build
the examples ourselves (build_pairs.py). Run: python -m src.data.download"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://storage.googleapis.com/huggingface-nlp/datasets/gem/gem_web_nlg/"

# split -> (file name, SHA-256 of the file as downloaded on 2026-12-03).
# The hashes let every team member confirm they work on identical data.
FILES = {
    "train": ("webnlg_en_train.json", "959646a986465c436362dfc44bb4966d5a2d39f2725b39fe32701981daf666d0"),
    "val": ("webnlg_en_val.json", "8214bf87ff0369e505ba5c11cdbbaa1127f7908ad77a75a2f1d1a76730c3a954"),
    "test": ("webnlg_en_test.json", "68a4a919a9b805e17959a52f7d5c14a6083bba1459645b4189824fca468e362d"),
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Stream `url` to `dest`; a partial download never replaces a good file."""
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download raw GEM WebNLG (en) JSON files.")
    ap.add_argument("--out", type=Path, default=Path("data/raw"), help="target folder")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    problems = 0
    for split, (name, expected) in FILES.items():
        dest = args.out / name
        if args.force or not dest.exists():
            print(f"[{split}] downloading {BASE_URL + name}", flush=True)
            fetch(BASE_URL + name, dest)
        digest = sha256_of(dest)
        size_mb = dest.stat().st_size / 2**20
        if expected is None:
            status = "no reference hash recorded"
        elif digest == expected:
            status = "sha256 ok"
        else:
            status = "SHA256 MISMATCH: file differs from the team's copy"
            problems += 1
        print(f"[{split}] {dest} ({size_mb:.1f} MB) sha256={digest} -> {status}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
