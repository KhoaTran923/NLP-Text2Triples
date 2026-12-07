"""Unit tests for kgt.llm.eval_consensus (pure-Python offline + optional tiny:causal)."""
from __future__ import annotations

import importlib.util
import json
import math
import tempfile
from pathlib import Path

from kgt.eval import paired_bootstrap, score
from kgt.llm import eval_consensus

try:
    import pytest
except ImportError:  # pragma: no cover - allows running pure-Python tests without pytest
    pytest = None

_HAS_TORCH_TRANSFORMERS = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)

if pytest is not None:
    _skip_without_torch = pytest.mark.skipif(
        not _HAS_TORCH_TRANSFORMERS,
        reason="requires torch and transformers",
    )
else:
    def _skip_without_torch(fn):
        return fn


REPO = Path(__file__).resolve().parents[1]

T1 = ["Alan_Bean", "birthPlace", "Wheeler,_Texas"]
T2 = ["Alan_Bean", "occupation", "Test_pilot"]
T3 = ["Alan_Bean", "almaMater", "UT_Austin"]
T4 = ["Bacon_Explosion", "country", "United_States"]
T5 = ["Bacon_Explosion", "ingredient", "Bacon"]
T6 = ["Greece", "capital", "Athens"]
SPURIOUS_A = ["Alan_Bean", "nationality", "Mars"]
SPURIOUS_B = ["Greece", "leader", "Zeus"]
SPURIOUS_C = ["Bacon_Explosion", "creator", "Unknown"]


def _assert_raises(exc_type, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _build_synthetic_records() -> list[dict]:
    """Six records spanning size buckets 1, 2, >=3 and seen/unseen categories.

    Greedy makes over-generation or unparsable errors, while K=8 samples agree on gold.
    """
    return [
        {
            "id": "val-0",
            "category": "Astronaut",
            "text": "Alan Bean was born in Wheeler, Texas, worked as a test pilot, and attended UT Austin.",
            "gold": [T1, T2, T3],
            # Greedy misses T3 and hallucinates SPURIOUS_A.
            "greedy_pred": [T1, T2, SPURIOUS_A],
            "candidates": [
                [T1, T2, T3],
                [T1, T2, T3, SPURIOUS_A],
                [T1, T2, T3],
                [T1, T2],
                [T1, T2, T3],
                [T1, T2, T3],
                [T1, T3],
                [T1, T2, T3],
            ],
        },
        {
            "id": "val-1",
            "category": "Food",
            "text": "Bacon Explosion is from the United States and contains bacon.",
            "gold": [T4, T5],
            # Greedy over-generates SPURIOUS_C.
            "greedy_pred": [T4, T5, SPURIOUS_C],
            "candidates": [
                [T4, T5],
                [T4, T5, SPURIOUS_C],
                [T4, T5],
                [T4],
                [T4, T5],
                [T4, T5],
                [T4, T5],
                [T4, T5, SPURIOUS_C],
            ],
        },
        {
            "id": "val-2",
            "category": "City",
            "text": "Athens is the capital of Greece.",
            "gold": [T6],
            # Greedy fails to parse (None), while 6/8 samples recover T6.
            "greedy_pred": None,
            "candidates": [
                [T6],
                [T6, SPURIOUS_B],
                None,
                [T6],
                [T6],
                [T6],
                [T6],
                None,
            ],
        },
        {
            "id": "val-3",
            "category": "WrittenWork",
            "text": "Alan Bean was born in Wheeler, Texas and was a test pilot.",
            "gold": [T1, T2],
            "greedy_pred": [T1, SPURIOUS_A],
            "candidates": [
                [T1, T2],
                [T1, T2],
                [T1, T2, SPURIOUS_A],
                [T1, T2],
                [T1, T2],
                [T1],
                [T1, T2],
                [T1, T2],
            ],
        },
        {
            "id": "val-4",
            "category": "Astronaut",
            "text": "Alan Bean attended UT Austin.",
            "gold": [T3],
            "greedy_pred": [T3, SPURIOUS_A],
            "candidates": [
                [T3],
                [T3],
                [T3],
                [T3, SPURIOUS_A],
                [T3],
                [T3],
                [T3],
                [T3],
            ],
        },
        {
            "id": "val-5",
            "category": "Politician",
            "text": "Greece capital is Athens.",
            "gold": [T6],
            "greedy_pred": [T6, SPURIOUS_B],
            "candidates": [
                [T6],
                [T6],
                [T6, SPURIOUS_B],
                [T6],
                [T6],
                [T6],
                [T6],
                [T6],
            ],
        },
    ]


def test_evaluate_consensus_records_vote_mbr_and_breakdowns():
    records = _build_synthetic_records()
    train_cats = {"Astronaut", "Food", "City"}

    summary, preds_by_k = eval_consensus.evaluate_consensus_records(
        records,
        ks=(4, 8),
        taus=(0.25, 0.5, 0.75),
        n_bootstrap=300,
        seed=42,
        train_categories=train_cats,
        return_predictions=True,
    )

    assert summary["n"] == len(records)
    assert summary["ks"] == [4, 8]

    # Greedy matches direct kgt.eval.score call.
    golds = [r["gold"] for r in records]
    greedy_direct = score(golds, [r["greedy_pred"] for r in records])
    assert math.isclose(summary["greedy"]["micro_f1"], greedy_direct["micro_f1"])
    assert math.isclose(summary["greedy"]["unparse_rate"], 1 / 6)

    # R-14 breakdowns exist on greedy, best_vote, and mbr.
    for section in (
        summary["greedy"],
        summary["by_k"]["8"]["best_vote"],
        summary["by_k"]["8"]["mbr"],
    ):
        bd = section["breakdown"]
        assert set(bd["by_size"].keys()) == {"1", "2", ">=3"}
        assert set(bd["by_seen_unseen"].keys()) == {"seen", "unseen"}
        assert "Astronaut" in bd["by_category"]
        assert "Politician" in bd["by_category"]

    # Both consensus vote and Set-MBR recover perfect 1.0 micro-F1 at K=8 and beat greedy.
    k8 = summary["by_k"]["8"]
    assert k8["best_vote"]["micro_f1"] == 1.0
    assert k8["mbr"]["micro_f1"] == 1.0
    assert k8["best_vote"]["micro_f1"] > summary["greedy"]["micro_f1"]
    assert k8["mbr"]["micro_f1"] > summary["greedy"]["micro_f1"]
    assert len(k8["tau_table"]) == 3

    # Returned predictions align with recorded scores.
    assert len(preds_by_k[8]["vote"]) == len(records)
    assert len(preds_by_k[8]["mbr"]) == len(records)
    assert score(golds, preds_by_k[8]["vote"])["micro_f1"] == k8["best_vote"]["micro_f1"]
    assert score(golds, preds_by_k[8]["mbr"])["micro_f1"] == k8["mbr"]["micro_f1"]


def test_paired_bootstrap_ci_matches_kgt_eval_and_is_deterministic():
    records = _build_synthetic_records()
    golds = [r["gold"] for r in records]
    greedy_preds = [r["greedy_pred"] for r in records]
    perfect_preds = [r["gold"] for r in records]

    b1 = eval_consensus.paired_bootstrap_vs_greedy(
        golds, perfect_preds, greedy_preds, n_bootstrap=500, seed=123
    )
    b2 = eval_consensus.paired_bootstrap_vs_greedy(
        golds, perfect_preds, greedy_preds, n_bootstrap=500, seed=123
    )
    direct = paired_bootstrap(golds, perfect_preds, greedy_preds, n_boot=500, seed=123)

    assert b1 == b2
    assert math.isclose(b1["delta_f1"], direct["delta_micro_f1"])
    assert math.isclose(b1["ci95_low"], direct["ci95_low"])
    assert math.isclose(b1["ci95_high"], direct["ci95_high"])
    assert math.isclose(b1["p_better"], direct["win_rate_a"])
    assert b1["ci95_low"] > 0.0
    assert b1["ci95_low"] <= b1["delta_f1"] <= b1["ci95_high"]
    assert b1["p_better"] == 1.0

    b0 = eval_consensus.paired_bootstrap_vs_greedy(
        golds, perfect_preds, greedy_preds, n_bootstrap=0, seed=0
    )
    assert b0["n_boot"] == 0
    assert math.isclose(b0["delta_f1"], b1["delta_f1"])
    _assert_raises(
        ValueError,
        eval_consensus.paired_bootstrap_vs_greedy,
        golds,
        perfect_preds,
        greedy_preds,
        n_bootstrap=-1,
    )


def test_offline_from_samples_cli_writes_summary_and_predictions():
    records = _build_synthetic_records()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        samples_path = tmp / "samples_k8_val_hard.jsonl"
        eval_consensus.write_jsonl(samples_path, records)
        out_dir = tmp / "rescore_out"

        summary = eval_consensus.main([
            "--from-samples", str(samples_path),
            "--ks", "4", "8",
            "--taus", "0.25", "0.5", "0.75",
            "--bootstrap", "200",
            "--seed", "7",
            "--out", str(out_dir),
        ])

        assert summary["mode"] == "offline"
        assert "val_hard" in summary["splits"]
        summary_file = out_dir / "consensus_summary.json"
        assert summary_file.exists()
        loaded = json.loads(summary_file.read_text(encoding="utf-8"))
        assert loaded["splits"]["val_hard"]["by_k"]["8"]["best_vote"]["micro_f1"] == 1.0
        assert loaded["splits"]["val_hard"]["by_k"]["8"]["mbr"]["micro_f1"] == 1.0

        for k in (4, 8):
            for method in ("vote", "mbr"):
                pred_file = out_dir / f"predictions_val_hard_{method}_k{k}.jsonl"
                assert pred_file.exists(), f"missing {pred_file}"
                lines = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines() if line]
                assert len(lines) == len(records)
                assert all(row["method"] == method and row["k"] == k for row in lines)


def test_offline_refuses_tau_sweep_on_test():
    records = _build_synthetic_records()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        samples_path = tmp / "samples_k8_test.jsonl"
        eval_consensus.write_jsonl(samples_path, records)
        out_dir = tmp / "out"
        _assert_raises(ValueError, eval_consensus.main, [
            "--from-samples", str(samples_path), "--taus", "0.5", "0.625", "--bootstrap", "10", "--out", str(out_dir),
        ])
        assert not (out_dir / "consensus_summary.json").exists()
        summary = eval_consensus.main([
            "--from-samples", str(samples_path), "--taus", "0.625", "--bootstrap", "10", "--out", str(out_dir),
        ])
        assert summary["taus"] == [0.625] and "test" in summary["splits"]
    eval_consensus.check_test_taus(["val"], [0.25, 0.5])          # sweeps stay allowed off test


def test_refuses_test_split_when_allow_test_false():
    # Direct guardrail checks (pure Python).
    _assert_raises(ValueError, eval_consensus.validate_splits, ["test"], False)
    _assert_raises(ValueError, eval_consensus.validate_splits, ["val", "test"], False)
    _assert_raises(ValueError, eval_consensus.validate_splits, ["val_hard"], False, "full")
    _assert_raises(ValueError, eval_consensus.validate_splits, [], False)
    assert eval_consensus.validate_splits(["test"], allow_test=True) == ["test"]
    assert eval_consensus.validate_splits(["val", "val_hard"], allow_test=False, train_split="fit") == [
        "val",
        "val_hard",
    ]

    # CLI check: must refuse --splits test before attempting to load torch or weights.
    cfg_path = REPO / "configs" / "llm" / "a2_qwen3_4b_lora.yaml"
    _assert_raises(
        ValueError,
        eval_consensus.main,
        ["--config", str(cfg_path), "--splits", "test"],
    )


@_skip_without_torch
def test_tiny_causal_inference_end_to_end():
    from unittest import mock

    from kgt.data import Sample

    fake_train = [
        Sample("train-0", "train", "Alan Bean was born in Wheeler, Texas.", (tuple(T1),), "Astronaut", "w0"),
        Sample("train-1", "train", "Athens is the capital of Greece.", (tuple(T6),), "City", "w1"),
        Sample("train-2", "train", "Bacon Explosion contains bacon.", (tuple(T5),), "Food", "w2"),
        Sample("train-3", "train", "Alan Bean was a test pilot.", (tuple(T2),), "WrittenWork", "w3"),
        Sample("train-4", "train", "Alan Bean attended UT Austin.", (tuple(T3),), "Politician", "w4"),
    ]
    fake_val = [
        Sample("val-0", "validation", "Alan Bean was born in Wheeler, Texas.", (tuple(T1),), "Astronaut", "v0"),
        Sample("val-1", "validation", "Athens is the capital of Greece.", (tuple(T6),), "City", "v1"),
    ]

    def _fake_load(split: str):
        return fake_train if split == "train" else fake_val

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "tiny_cons"
        with mock.patch("kgt.data.load_samples", side_effect=_fake_load), mock.patch(
            "kgt.llm.generate.load_samples", side_effect=_fake_load
        ):
            summary = eval_consensus.main([
                "--set",
                "model=tiny:causal",
                "train_split=fit",
                "eval_samples=2",
                "max_new_tokens=8",
                "gen_batch_size=4",
                "allow_test=false",
                "--splits", "val", "val_hard",
                "--k", "4",
                "--ks", "2", "4",
                "--taus", "0.25", "0.5", "0.75",
                "--bootstrap", "20",
                "--out", str(out_dir),
            ])

        assert summary["mode"] == "inference"
        assert summary["k"] == 4
        assert set(summary["splits"].keys()) == {"val", "val_hard"}
        assert (out_dir / "samples_k4_val.jsonl").exists()
        assert (out_dir / "samples_k4_val_hard.jsonl").exists()
        assert (out_dir / "consensus_summary.json").exists()
        assert (out_dir / "predictions_val_vote_k4.jsonl").exists()
        assert (out_dir / "predictions_val_mbr_k4.jsonl").exists()
        assert (out_dir / "predictions_val_hard_vote_k4.jsonl").exists()
        assert (out_dir / "predictions_val_hard_mbr_k4.jsonl").exists()


if __name__ == "__main__":
    test_evaluate_consensus_records_vote_mbr_and_breakdowns()
    test_paired_bootstrap_ci_matches_kgt_eval_and_is_deterministic()
    test_offline_from_samples_cli_writes_summary_and_predictions()
    test_refuses_test_split_when_allow_test_false()
    if _HAS_TORCH_TRANSFORMERS:
        test_tiny_causal_inference_end_to_end()
    print("All pure-Python eval_consensus tests passed!")
