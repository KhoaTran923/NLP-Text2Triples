"""Knowledge Graph merging, canonicalization, statistics, and export (requirement R-15).

    python -m kgt.kg_merge --input results/predictions/t1_grpo_v2_full_s13_test.jsonl.gz --out outputs/kg
    python -m kgt.kg_merge --input outputs/exp/predictions_val.jsonl --field pred --out outputs/exp/kg

Merges predicted triples across multiple input texts into a single directed,
labeled Knowledge Graph:

* Every input record is one text: its id comes from ``id`` (or ``sample_id``) and
  its triples from one chosen field (``--field``: ``vote_pred``, ``greedy_pred``,
  ``pred`` ...); ``None`` in that field marks an unparsable output.
* Normalization and deduplication delegate exclusively to ``kgt.eval.normalize``
  (``normalize_label``): the metric's object-only rule that drops a trailing
  parenthetical is *not* applied, so ``Castle_(comics)`` and ``Castle_(novel)`` stay
  separate nodes and an entity has the same node id as subject and as object.
* Each canonical entity and predicate keeps its most frequent raw surface form
  as the display label (ties broken lexicographically for determinism).
* Every merged node and edge retains provenance (``doc_ids`` and ``support_count``).
* Exports JSON, GraphML, and Graphviz DOT using the Python standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kgt.eval.normalize import Triple, normalize_label

DEFAULT_FIELD = "vote_pred"


# --------------------------------------------------------------------------- #
# Loading and extracting triples from prediction records
# --------------------------------------------------------------------------- #
def extract_record_triples(
    record: Mapping[str, Any], field: str = DEFAULT_FIELD
) -> tuple[str, list[Sequence[str]] | None]:
    """Return ``(doc_id, triples_or_none)`` from one prediction record.

    Raises ``KeyError`` if the record has no ``field`` or no ``id``/``sample_id``.
    """
    doc_id = next((record[k] for k in ("id", "sample_id") if record.get(k) is not None), None)
    if doc_id is None:
        raise KeyError(f"prediction record has no 'id' or 'sample_id': keys {sorted(record)}")
    if field not in record:
        raise KeyError(f"prediction record {doc_id!r} has no field {field!r}: keys {sorted(record)}")
    triples = record[field]
    return str(doc_id), None if triples is None else list(triples)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file (plain or ``.gz``) into a list of dicts."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# --------------------------------------------------------------------------- #
# Core merge, canonicalization, and graph statistics
# --------------------------------------------------------------------------- #
def _most_frequent_surface(counter: Counter[str], fallback: str) -> str:
    """Pick the highest-count surface form; break ties lexicographically."""
    if not counter:
        return fallback
    return min(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def _count_connected_components(node_ids: Iterable[str], edges: Sequence[Mapping[str, Any]]) -> int:
    """Count weakly connected components using BFS (stdlib only)."""
    adjacency: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for edge in edges:
        src, dst = edge["source"], edge["target"]
        adjacency[src].add(dst)
        adjacency[dst].add(src)

    visited: set[str] = set()
    components = 0
    for start in adjacency:
        if start in visited:
            continue
        components += 1
        queue: deque[str] = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            for nxt in adjacency[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return components


def merge_knowledge_graph(
    records: Sequence[Mapping[str, Any]],
    field: str = DEFAULT_FIELD,
    quotes: str = "strip",
    top_k: int = 10,
) -> dict[str, Any]:
    """Merge multi-document triple predictions into a canonical Knowledge Graph.

    Parameters
    ----------
    records:
        Prediction dicts, each with ``id`` (or ``sample_id``) and ``field``.
    field:
        Record key holding the predicted triples (``None`` = unparsable output).
    quotes:
        Passed directly to ``kgt.eval.normalize.normalize_label`` (``"strip"`` or ``"keep"``).
    top_k:
        Number of top entities and predicates included in ``stats``.
    """
    n_docs = len(records)
    n_unparsed_docs = 0
    n_raw_triples = 0

    entity_surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    pred_surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    node_docs: dict[str, set[str]] = defaultdict(set)
    edge_docs: dict[Triple, set[str]] = defaultdict(set)
    edge_mentions: Counter[Triple] = Counter()

    for record in records:
        doc_id, triples = extract_record_triples(record, field)
        if triples is None:
            n_unparsed_docs += 1
            continue

        for raw_triple in triples:
            if len(raw_triple) != 3:
                raise ValueError(f"a triple needs exactly 3 components, got {len(raw_triple)}: {raw_triple!r}")
            cs, cp, co = (normalize_label(part, quotes=quotes) for part in raw_triple)
            n_raw_triples += 1

            s_surf = str(raw_triple[0]).strip()
            p_surf = str(raw_triple[1]).strip()
            o_surf = str(raw_triple[2]).strip()
            entity_surfaces[cs][s_surf] += 1
            entity_surfaces[co][o_surf] += 1
            pred_surfaces[cp][p_surf] += 1

            node_docs[cs].add(doc_id)
            node_docs[co].add(doc_id)
            edge_key: Triple = (cs, cp, co)
            edge_docs[edge_key].add(doc_id)
            edge_mentions[edge_key] += 1

    # Choose the canonical display label (most frequent surface form) per entity & predicate.
    entity_label = {nid: _most_frequent_surface(cnt, nid) for nid, cnt in entity_surfaces.items()}
    pred_label = {pid: _most_frequent_surface(cnt, pid) for pid, cnt in pred_surfaces.items()}

    # Build deduplicated edges and compute node degrees on the merged graph.
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    pred_edge_counts: Counter[str] = Counter()
    pred_support_sums: Counter[str] = Counter()

    edges: list[dict[str, Any]] = []
    for (cs, cp, co), docs in edge_docs.items():
        sorted_docs = sorted(docs)
        support = len(sorted_docs)
        out_degree[cs] += 1
        in_degree[co] += 1
        pred_edge_counts[cp] += 1
        pred_support_sums[cp] += support
        edges.append({
            "source": cs,
            "source_label": entity_label[cs],
            "predicate_id": cp,
            "predicate": pred_label[cp],
            "target": co,
            "target_label": entity_label[co],
            "support_count": support,
            "mention_count": edge_mentions[(cs, cp, co)],
            "doc_ids": sorted_docs,
        })
    edges.sort(key=lambda e: (-e["support_count"], e["source"], e["predicate_id"], e["target"]))

    nodes: list[dict[str, Any]] = []
    for nid, docs in node_docs.items():
        deg = in_degree[nid] + out_degree[nid]
        nodes.append({
            "id": nid,
            "label": entity_label[nid],
            "aliases": sorted(entity_surfaces[nid].keys()),
            "support_count": len(docs),
            "in_degree": in_degree[nid],
            "out_degree": out_degree[nid],
            "degree": deg,
            "doc_ids": sorted(docs),
        })
    nodes.sort(key=lambda n: (-n["degree"], -n["support_count"], n["id"]))

    n_nodes = len(nodes)
    n_edges = len(edges)
    dedup_ratio = (1.0 - n_edges / n_raw_triples) if n_raw_triples > 0 else 0.0
    n_components = _count_connected_components(node_docs.keys(), edges)

    top_entities = [
        {
            "id": n["id"],
            "label": n["label"],
            "degree": n["degree"],
            "support_count": n["support_count"],
        }
        for n in nodes[:top_k]
    ]
    top_predicates = [
        {
            "id": pid,
            "label": pred_label[pid],
            "count": pred_edge_counts[pid],
            "support_sum": pred_support_sums[pid],
        }
        for pid in sorted(
            pred_edge_counts.keys(),
            key=lambda pid: (-pred_edge_counts[pid], -pred_support_sums[pid], pid),
        )[:top_k]
    ]

    stats = {
        "n_docs": n_docs,
        "n_unparsed_docs": n_unparsed_docs,
        "n_raw_triples": n_raw_triples,
        "n_unique_triples": n_edges,
        "dedup_ratio": dedup_ratio,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_predicates": len(pred_edge_counts),
        "n_connected_components": n_components,
        "top_entities": top_entities,
        "top_predicates": top_predicates,
    }
    return {"stats": stats, "nodes": nodes, "edges": edges}


# --------------------------------------------------------------------------- #
# Exporters: JSON, GraphML, DOT (stdlib only)
# --------------------------------------------------------------------------- #
def export_json(kg: Mapping[str, Any], path: str | Path) -> Path:
    """Write the merged Knowledge Graph (stats, nodes, edges) as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(kg, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def export_graphml(kg: Mapping[str, Any], path: str | Path) -> Path:
    """Write the merged Knowledge Graph as standard GraphML 1.0 XML."""
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")

    keys = [
        ("n_label", "node", "label", "string"),
        ("n_support", "node", "support_count", "int"),
        ("n_degree", "node", "degree", "int"),
        ("n_docs", "node", "doc_ids", "string"),
        ("e_pred", "edge", "predicate", "string"),
        ("e_pred_id", "edge", "predicate_id", "string"),
        ("e_support", "edge", "support_count", "int"),
        ("e_docs", "edge", "doc_ids", "string"),
    ]
    for key_id, target_for, attr_name, attr_type in keys:
        ET.SubElement(
            root,
            f"{{{ns}}}key",
            {"id": key_id, "for": target_for, "attr.name": attr_name, "attr.type": attr_type},
        )

    graph = ET.SubElement(root, f"{{{ns}}}graph", {"id": "KG", "edgedefault": "directed"})

    # Map canonical node IDs to clean XML-safe IDs ("n0", "n1", ...) while storing canonical id in data.
    node_xml_id: dict[str, str] = {}
    for idx, node in enumerate(kg["nodes"]):
        xml_id = f"n{idx}"
        node_xml_id[node["id"]] = xml_id
        elem = ET.SubElement(graph, f"{{{ns}}}node", {"id": xml_id})
        for key_id, val in (
            ("n_label", node["label"]),
            ("n_support", str(node["support_count"])),
            ("n_degree", str(node["degree"])),
            ("n_docs", ",".join(node["doc_ids"])),
        ):
            data = ET.SubElement(elem, f"{{{ns}}}data", {"key": key_id})
            data.text = val

    for idx, edge in enumerate(kg["edges"]):
        elem = ET.SubElement(
            graph,
            f"{{{ns}}}edge",
            {"id": f"e{idx}", "source": node_xml_id[edge["source"]], "target": node_xml_id[edge["target"]]},
        )
        for key_id, val in (
            ("e_pred", edge["predicate"]),
            ("e_pred_id", edge["predicate_id"]),
            ("e_support", str(edge["support_count"])),
            ("e_docs", ",".join(edge["doc_ids"])),
        ):
            data = ET.SubElement(elem, f"{{{ns}}}data", {"key": key_id})
            data.text = val

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def export_dot(kg: Mapping[str, Any], path: str | Path) -> Path:
    """Write the merged Knowledge Graph in Graphviz DOT format."""
    lines = ["digraph KG {", '  rankdir=LR;', '  node [shape=box];']
    node_dot_id: dict[str, str] = {}
    for idx, node in enumerate(kg["nodes"]):
        did = f"n{idx}"
        node_dot_id[node["id"]] = did
        label = _dot_escape(node["label"])
        lines.append(f'  {did} [label="{label}", support={node["support_count"]}];')

    for edge in kg["edges"]:
        src = node_dot_id[edge["source"]]
        dst = node_dot_id[edge["target"]]
        pred_lbl = _dot_escape(edge["predicate"])
        if edge["support_count"] > 1:
            edge_lbl = f"{pred_lbl} ({edge['support_count']})"
        else:
            edge_lbl = pred_lbl
        lines.append(f'  {src} -> {dst} [label="{edge_lbl}", support={edge["support_count"]}];')
    lines.append("}")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def export_all(kg: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Export ``kg.json``, ``kg_stats.json``, ``kg.graphml``, and ``kg.dot`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "kg_stats.json"
    stats_path.write_text(json.dumps(kg["stats"], indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "json": export_json(kg, out / "kg.json"),
        "stats": stats_path,
        "graphml": export_graphml(kg, out / "kg.graphml"),
        "dot": export_dot(kg, out / "kg.dot"),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Merge predicted triples from multiple texts into a canonical Knowledge Graph (R-15)."
    )
    parser.add_argument("--input", required=True, help="Input predictions JSONL file (plain or .gz)")
    parser.add_argument("--out", required=True, help="Output directory for kg.json, kg.graphml, kg.dot")
    parser.add_argument(
        "--field",
        default=DEFAULT_FIELD,
        help=f"record key holding the predicted triples (default: {DEFAULT_FIELD}; e.g. greedy_pred, pred)",
    )
    parser.add_argument("--quotes", default="strip", choices=("strip", "keep"))
    parser.add_argument("--top-k", type=int, default=10, help="Number of top entities/predicates in stats")
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    kg = merge_knowledge_graph(records, field=args.field, quotes=args.quotes, top_k=args.top_k)
    paths = export_all(kg, args.out)
    print(json.dumps(kg["stats"], indent=2, ensure_ascii=False))
    for kind, p in paths.items():
        print(f"wrote {kind}: {p}")


if __name__ == "__main__":
    main()
