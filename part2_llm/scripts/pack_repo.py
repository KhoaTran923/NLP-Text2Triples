"""Zip this folder (part2_llm/) for upload to Colab / a GPU VM.

    python scripts/pack_repo.py                 # -> dist/kg-text2triples.zip (inside part2_llm/, git-ignored)

The zip keeps the name kg-text2triples.zip (the earlier name of this code folder) because every
notebook in notebooks/ and notebooks/exploration/ looks for that file (on Google Drive or next to the
notebook) and unpacks it into a folder of the same name.
Leaves out data (cc-by-nc-sa-4.0), run outputs, the small results/ folder, caches and git metadata.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Skipped only at the repo root: src/kgt/data/ is code and must be packed.
SKIP_TOP = {"data", "outputs", "runs", "checkpoints", "wandb", "venv", ".venv", "dist", "results"}
# Skipped at any depth.
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".parquet", ".pt", ".safetensors", ".zip"}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "kg-text2triples.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if (path.is_dir() or rel.parts[0] in SKIP_TOP or SKIP_DIRS.intersection(rel.parts)
                    or path.suffix in SKIP_SUFFIXES):
                continue
            if any(part.endswith(".egg-info") for part in rel.parts):
                continue
            zf.write(path, rel.as_posix())
            n += 1
    print(f"{out}  ({n} files, {out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
