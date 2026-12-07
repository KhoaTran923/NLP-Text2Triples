"""Unit tests for R-15 Knowledge Graph merging, canonicalization, and export."""
from __future__ import annotations

import gzip
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from kgt.kg_merge import (
    export_all,
    export_dot,
    export_graphml,
    export_json,
    extract_record_triples,
    load_jsonl,
    main,
    merge_knowledge_graph,
)


def test_merge_dedup_provenance_and_most_frequent_surface():
    records = [
        {
            "sample_id": "d1",
            "vote_pred": [
                ("Alan_Bean", "birthPlace", "Wheeler,_Texas"),
                ("Alan Bean", "birth place", "Wheeler, Texas"),  # duplicate within same doc
                ("Alan Bean", "occupation", "Test_pilot"),
            ],
        },
        {
            "sample_id": "d2",
            "vote_pred": [
                ("Alan Bean", "birthPlace", '"Wheeler, Texas"'),  # merges under quotes="strip"
                ("Alan Bean", "almaMater", "UT_Austin"),
            ],
        },
        {
            "sample_id": "d3",
            "vote_pred": None,  # unparsable output
        },
    ]

    kg = merge_knowledge_graph(records, quotes="strip")
    stats = kg["stats"]

    assert stats["n_docs"] == 3
    assert stats["n_unparsed_docs"] == 1
    assert stats["n_raw_triples"] == 5
    assert stats["n_unique_triples"] == 3
    assert stats["n_edges"] == 3
    assert math.isclose(stats["dedup_ratio"], 1.0 - 3 / 5)
    assert stats["n_nodes"] == 4
    assert stats["n_predicates"] == 3
    assert stats["n_connected_components"] == 1

    # Most frequent surface form for "alan bean" is "Alan Bean" (4 times vs 1 "Alan_Bean").
    nodes_by_id = {n["id"]: n for n in kg["nodes"]}
    assert nodes_by_id["alan bean"]["label"] == "Alan Bean"
    assert set(nodes_by_id["alan bean"]["aliases"]) == {"Alan Bean", "Alan_Bean"}
    assert nodes_by_id["alan bean"]["support_count"] == 2
    assert nodes_by_id["alan bean"]["doc_ids"] == ["d1", "d2"]
    assert nodes_by_id["alan bean"]["out_degree"] == 3
    assert nodes_by_id["alan bean"]["in_degree"] == 0
    assert nodes_by_id["alan bean"]["degree"] == 3

    # Edge provenance: (alan bean, birth place, wheeler, texas) seen 3 times across 2 distinct docs.
    edges_by_key = {(e["source"], e["predicate_id"], e["target"]): e for e in kg["edges"]}
    bp_edge = edges_by_key[("alan bean", "birth place", "wheeler, texas")]
    assert bp_edge["support_count"] == 2
    assert bp_edge["mention_count"] == 3
    assert bp_edge["doc_ids"] == ["d1", "d2"]
    assert bp_edge["predicate"] == "birthPlace"  # appears twice vs "birth place" once


def test_merge_multiple_connected_components_and_top_rankings():
    records = [
        {
            "id": "a",
            "vote_pred": [
                ("Hub", "relA", "Leaf1"),
                ("Hub", "relA", "Leaf2"),
                ("Hub", "relB", "Leaf3"),
            ],
        },
        {
            "id": "b",
            "vote_pred": [
                ("Island1", "relA", "Island2"),
            ],
        },
    ]
    kg = merge_knowledge_graph(records, top_k=2)
    stats = kg["stats"]

    assert stats["n_nodes"] == 6
    assert stats["n_edges"] == 4
    assert stats["n_connected_components"] == 2
    assert stats["top_entities"][0]["id"] == "hub"
    assert stats["top_entities"][0]["degree"] == 3
    assert len(stats["top_entities"]) == 2
    assert stats["top_predicates"][0]["id"] == "rel a"
    assert stats["top_predicates"][0]["count"] == 3


def test_quotes_keep_option_and_object_parenthetical():
    records = [
        {"sample_id": "1", "vote_pred": [("A", "p", '"Foo"'), ("A", "q", "Bar_(city)")]},
        {"sample_id": "2", "vote_pred": [("A", "p", "Foo"), ("A", "q", "Bar")]},
    ]
    kg_strip = merge_knowledge_graph(records, quotes="strip")
    kg_keep = merge_knowledge_graph(records, quotes="keep")

    # The metric drops an object's trailing parenthetical; KG node ids keep it.
    assert kg_strip["stats"]["n_unique_triples"] == 3   # Bar_(city) and Bar stay distinct
    assert kg_keep["stats"]["n_unique_triples"] == 4    # and '"foo"' != 'foo' under quotes="keep"
    assert {n["id"] for n in kg_strip["nodes"]} == {"a", "foo", "bar (city)", "bar"}


def test_entity_has_one_node_as_subject_and_object_and_qualifiers_stay_apart():
    records = [
        {"id": "1", "vote_pred": [("Castle_(comics)", "creator", "Jim_Smith")]},
        {"id": "2", "vote_pred": [("Batman", "appearsIn", "Castle_(comics)")]},
        {"id": "3", "vote_pred": [("Mary", "author", "Castle_(novel)")]},
    ]
    kg = merge_knowledge_graph(records)
    ids = {n["id"] for n in kg["nodes"]}
    assert ids == {"castle (comics)", "castle (novel)", "jim smith", "batman", "mary"}
    comics = next(n for n in kg["nodes"] if n["id"] == "castle (comics)")
    assert (comics["in_degree"], comics["out_degree"], comics["doc_ids"]) == (1, 1, ["1", "2"])


def test_field_selection_id_keys_and_empty_input():
    records = [
        {"id": "d1", "greedy_pred": [("A", "p", "B")], "vote_pred": [("A", "p", "B"), ("A", "q", "C")]},
        {"sample_id": "d2", "greedy_pred": None, "vote_pred": [("A", "p", "B")]},
    ]
    vote = merge_knowledge_graph(records)                          # default field: vote_pred
    assert vote["stats"]["n_unique_triples"] == 2 and vote["stats"]["n_unparsed_docs"] == 0
    assert {d for e in vote["edges"] for d in e["doc_ids"]} == {"d1", "d2"}
    greedy = merge_knowledge_graph(records, field="greedy_pred")
    assert greedy["stats"]["n_unique_triples"] == 1 and greedy["stats"]["n_unparsed_docs"] == 1

    empty_kg = merge_knowledge_graph([])
    assert empty_kg["stats"]["n_docs"] == 0
    assert empty_kg["stats"]["dedup_ratio"] == 0.0
    assert empty_kg["stats"]["n_connected_components"] == 0


def test_missing_field_or_id_is_a_clear_error():
    with pytest.raises(KeyError, match="has no field 'vote_pred'"):
        merge_knowledge_graph([{"id": "d1", "pred": [("A", "p", "B")]}])
    with pytest.raises(KeyError, match="'id' or 'sample_id'"):
        merge_knowledge_graph([{"vote_pred": [("A", "p", "B")]}])
    assert extract_record_triples({"id": 7, "pred": None}, field="pred") == ("7", None)


def test_none_id_falls_back_to_sample_id():
    record = {"id": None, "sample_id": "d1", "vote_pred": [("A", "p", "B")]}
    assert extract_record_triples(record) == ("d1", [("A", "p", "B")])
    with pytest.raises(KeyError, match="'id' or 'sample_id'"):
        extract_record_triples({"id": None, "sample_id": None, "vote_pred": []})


def test_load_jsonl_reads_plain_and_gzip_files(tmp_path):
    records = [{"id": "d1", "vote_pred": [["São Paulo", "country", "Brazil"]]}, {"id": "d2", "vote_pred": None}]
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    plain = tmp_path / "preds.jsonl"
    plain.write_text(text, encoding="utf-8")
    packed = tmp_path / "preds.jsonl.gz"
    with gzip.open(packed, "wt", encoding="utf-8") as handle:
        handle.write(text)
    assert load_jsonl(plain) == load_jsonl(packed) == records

    main(["--input", str(packed), "--out", str(tmp_path / "kg"), "--field", "vote_pred"])
    stats = json.loads((tmp_path / "kg" / "kg_stats.json").read_text(encoding="utf-8"))
    assert stats["n_docs"] == 2 and stats["n_unparsed_docs"] == 1 and stats["n_edges"] == 1


def test_exports_json_graphml_dot_and_cli():
    records = [
        {
            "sample_id": "doc_1",
            "vote_pred": [
                ('Estádio "A"', "location", "São Paulo"),
                ("São Paulo", "country", "Brazil"),
            ],
        },
        {
            "sample_id": "doc_2",
            "vote_pred": [
                ("São Paulo", "country", "Brazil"),
            ],
        },
    ]
    kg = merge_knowledge_graph(records, quotes="keep")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        json_p = export_json(kg, tmp_dir / "one.json")
        graphml_p = export_graphml(kg, tmp_dir / "one.graphml")
        dot_p = export_dot(kg, tmp_dir / "one.dot")

        # Validate JSON round-trip.
        loaded = json.loads(json_p.read_text(encoding="utf-8"))
        assert loaded["stats"]["n_edges"] == 2
        assert loaded["stats"]["n_nodes"] == 3

        # Validate GraphML XML structure and attributes.
        ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
        root = ET.parse(graphml_p).getroot()
        xml_nodes = root.findall(".//g:node", ns)
        xml_edges = root.findall(".//g:edge", ns)
        assert len(xml_nodes) == 3
        assert len(xml_edges) == 2

        # Validate DOT syntax and quote escaping.
        dot_text = dot_p.read_text(encoding="utf-8")
        assert dot_text.startswith("digraph KG {")
        assert dot_text.strip().endswith("}")
        assert r'Estádio \"A\"' in dot_text
        assert "country (2)" in dot_text

        # Validate CLI end-to-end.
        in_jsonl = tmp_dir / "preds.jsonl"
        in_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        out_dir = tmp_dir / "cli_out"
        main(["--input", str(in_jsonl), "--out", str(out_dir), "--quotes", "keep"])
        for fname in ("kg.json", "kg_stats.json", "kg.graphml", "kg.dot"):
            assert (out_dir / fname).exists()

        paths = export_all(kg, tmp_dir / "all_out")
        assert set(paths.keys()) == {"json", "stats", "graphml", "dot"}
