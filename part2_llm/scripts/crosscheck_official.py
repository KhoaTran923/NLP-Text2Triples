#!/usr/bin/env python3
"""Cross-check our normalization against the official WebNLG+ 2020 evaluation script.

The official script (https://github.com/WebNLG/WebNLG-Text-to-triples, GPL-3.0) is
NOT vendored here. Clone it yourself, install its dependencies in a separate
virtualenv, and point this script at both::

    python scripts/crosscheck_official.py \
        --official-dir path/to/WebNLG-Text-to-triples \
        --official-python path/to/venv/python \
        --ref-xml "path/to/semantic-parsing-test-data-with-refs-en(2).xml" --n 200

What it does: take ``--n`` entries from the official reference XML, build
deterministic perturbed candidates (dropped triples, edited objects, case and
quote changes, duplicates), run the real script as a subprocess, and compare its
printed "Full triple scores" with ``kgt.eval.crosscheck.official_fulltriple_macro``
computed on the same data. Expected to agree to ~1e-9; not yet run. Quotes are
kept in this comparison, as the official script does.
"""
from __future__ import annotations

import argparse
import random
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kgt.eval.crosscheck import official_fulltriple_macro  # noqa: E402


def read_ref_entries(path: Path):
    root = ET.parse(path).getroot()
    entries = []
    for e in root.find("entries").findall("entry"):
        triples = [m.text for m in e.find("modifiedtripleset").findall("mtriple")]
        entries.append((e.attrib.get("category", ""), e.attrib.get("eid", ""), triples))
    return entries


def perturb(triples: list[str], rng: random.Random) -> list[str]:
    out = list(triples)
    r = rng.random()
    if r < 0.30:
        return out                                            # perfect
    if r < 0.45 and len(out) > 1:
        out.pop(rng.randrange(len(out)))                      # missing triple
    elif r < 0.60:
        out.append(out[0])                                    # duplicate (must count once)
    elif r < 0.72:
        i = rng.randrange(len(out)); s, p, o = out[i].split(" | "); out[i] = f"{s} | {p} | {o}_X"   # wrong object
    elif r < 0.82:
        i = rng.randrange(len(out)); out[i] = out[i].lower()  # case change (must still match)
    elif r < 0.90:
        i = rng.randrange(len(out)); s, p, o = out[i].split(" | "); out[i] = f'{s} | {p} | "{o}"'   # added quotes (official keeps them)
    else:
        out = [f"Spurious_{rng.randrange(50)} | knownFor | Thing"]  # entirely wrong
    rng.shuffle(out)
    return out


def write_xml(path: Path, entries, tag_set: str, tag_triple: str, data):
    lines = ["<?xml version='1.0' encoding='UTF-8'?>", "<benchmark>", "  <entries>"]
    for (cat, eid, _), triples in zip(entries, data):
        lines.append(f'    <entry category="{escape(cat)}" eid="{escape(eid)}">')
        lines.append(f"      <{tag_set}>")
        lines += [f"        <{tag_triple}>{escape(t)}</{tag_triple}>" for t in triples]
        lines.append(f"      </{tag_set}>")
        lines.append("    </entry>")
    lines += ["  </entries>", "</benchmark>"]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_official(stdout: str) -> dict[str, float]:
    block = stdout.split("Full triple scores", 1)[1]
    m = re.search(r"Precision:\s*([\d.eE+-]+)\s+Recall:\s*([\d.eE+-]+)\s*\nF1:\s*([\d.eE+-]+)", block)
    if not m:
        raise RuntimeError("could not parse the official script's full-triple output:\n" + block[:500])
    return {"precision": float(m.group(1)), "recall": float(m.group(2)), "f1": float(m.group(3))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official-dir", required=True, type=Path)
    ap.add_argument("--official-python", required=True, type=Path, help="interpreter that has the official script's dependencies")
    ap.add_argument("--ref-xml", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    entries = read_ref_entries(args.ref_xml)
    entries = rng.sample(entries, min(args.n, len(entries)))
    cands = [perturb(t, rng) for _, _, t in entries]

    with tempfile.TemporaryDirectory() as tmp:
        ref_path, cand_path = Path(tmp) / "ref.xml", Path(tmp) / "cand.xml"
        write_xml(ref_path, entries, "modifiedtripleset", "mtriple", [t for _, _, t in entries])
        write_xml(cand_path, entries, "generatedtripleset", "gtriple", cands)
        proc = subprocess.run([str(args.official_python), "Evaluation_script.py", str(ref_path), str(cand_path)],
                              cwd=args.official_dir, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)
        return 2
    official = parse_official(proc.stdout)

    golds = [[tuple(t.split(" | ")) for t in ts] for _, _, ts in entries]
    preds = [[tuple(t.split(" | ")) for t in ts] for ts in cands]
    ours = official_fulltriple_macro(golds, preds, quotes="keep")

    print(f"entries: {len(entries)}  seed: {args.seed}")
    ok = True
    for k in ("precision", "recall", "f1"):
        d = abs(ours[k] - official[k])
        ok &= d <= args.tol
        print(f"{k:9s} official={official[k]:.10f}  ours={ours[k]:.10f}  |diff|={d:.2e}")
    print("AGREE" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
