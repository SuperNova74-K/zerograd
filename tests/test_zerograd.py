"""Focused unit tests for ZeroGrad core modules (deterministic, zero network required)."""

from __future__ import annotations

import json
from pathlib import Path

from zerograd.audit import audit_dataset_tfidf_baseline, build_audit_benchmark
from zerograd.baselines import evaluate_classical_baselines
from zerograd.client import CallUsage
from zerograd.generate import build_erp_json_benchmark, load_pair_file, score_structured_predictions
from zerograd.datasets import (
    ABSTAIN_LABEL,
    Example,
    load_custom_file,
    sample_eval_with_oos,
    sample_up_to_token_budget,
    stratified_sample,
    to_opaque,
)
from zerograd.icl import (
    build_dataset_prefix,
    compute_classification_metrics,
    make_cache_key,
    parse_batch_predictions,
)
from zerograd.report import build_html_report


def _make_synthetic_dataset() -> tuple[list[Example], list[Example], list[str]]:
    labels = ["billing_refund", "card_lost", "wire_transfer", "pin_reset"]
    templates = {
        "billing_refund": "I was double charged and need a refund on invoice",
        "card_lost": "My physical debit card was stolen on the subway today",
        "wire_transfer": "How long does an international SWIFT wire transfer take",
        "pin_reset": "I forgot my four digit ATM PIN code and need to reset it",
    }
    train: list[Example] = []
    test: list[Example] = []
    for i in range(40):
        lbl = labels[i % len(labels)]
        train.append(Example(row_id=i, text=f"{templates[lbl]} variant {i}", label=lbl, raw_label=lbl))
    for i in range(12):
        lbl = labels[i % len(labels)]
        test.append(Example(row_id=i, text=f"{templates[lbl]} test case {i}", label=lbl, raw_label=lbl))
    return train, test, labels


def test_call_usage_prefix_cache_economics() -> None:
    usage = CallUsage(input_tokens=2_000_000, cached_tokens=1_998_000, output_tokens=200)
    assert round(usage.cache_hit_rate, 4) == 0.999
    assert usage.uncached_input_tokens == 2_000
    assert usage.list_cost_usd < usage.uncached_equivalent_cost_usd * 0.15


def test_prefix_immutability_and_cache_key_determinism() -> None:
    train, _, labels = _make_synthetic_dataset()
    p1 = build_dataset_prefix(train, labels, allow_abstain=True)
    p2 = build_dataset_prefix(train, labels, allow_abstain=True)
    assert p1 == p2
    assert make_cache_key(p1, "t") == make_cache_key(p2, "t")
    assert ABSTAIN_LABEL in p1


def test_parse_batch_predictions_handles_noise_and_case() -> None:
    raw = 'Sure! Here is JSON:\n{"Q0": "c01", "Q1": "ABSTAIN"}\nExtra trailing note.'
    parsed = parse_batch_predictions(raw, ["Q0", "Q1", "Q2"], {"C01", "C02", ABSTAIN_LABEL})
    assert parsed["Q0"] == "C01"
    assert parsed["Q1"] == ABSTAIN_LABEL
    assert "Q2" not in parsed


def test_metrics_with_calibrated_abstain() -> None:
    test = [
        Example(0, "a", "C01"),
        Example(1, "b", "C02"),
        Example(2, "c", ABSTAIN_LABEL, is_oos=True),
        Example(3, "d", ABSTAIN_LABEL, is_oos=True),
    ]
    preds = ["C01", ABSTAIN_LABEL, ABSTAIN_LABEL, "C02"]
    m = compute_classification_metrics(test, preds, allow_abstain=True)
    assert m["accuracy_pct"] == 50.0
    assert m["in_scope_accuracy_pct"] == 50.0
    assert m["oos_abstain_recall_pct"] == 50.0
    assert m["oos_abstain_precision_pct"] == 50.0
    assert m["oos_abstain_f1_pct"] == 50.0
    assert m["oos_hallucination_rate_pct"] == 50.0


def test_opaque_mapping_preserves_abstain_and_sampling() -> None:
    train, test, labels = _make_synthetic_dataset()
    l2o = {l: f"C{i:02d}" for i, l in enumerate(labels)}
    oos = [Example(99, "What is the weather on Mars?", ABSTAIN_LABEL, is_oos=True)]
    eval_set = sample_eval_with_oos(test, n_in_scope=8, n_oos=1, extra_oos_pool=oos, seed=1)
    opaque_eval = to_opaque(eval_set, l2o)
    assert sum(1 for ex in opaque_eval if ex.label == ABSTAIN_LABEL) == 1
    assert all(ex.label in set(l2o.values()) | {ABSTAIN_LABEL} for ex in opaque_eval)

    sub = stratified_sample(train, 8, seed=42)
    assert len(sub) == 8
    assert len({ex.label for ex in sub}) == 4

    budgeted = sample_up_to_token_budget(train, target_tokens=500, seed=42)
    assert 0 < len(budgeted) < len(train)


def test_audit_benchmark_and_baselines() -> None:
    train, test, labels = _make_synthetic_dataset()
    gt = build_audit_benchmark(
        train,
        test,
        labels,
        n_train=36,
        n_test_check=8,
        n_flips=4,
        n_contradictions=2,
        n_leakage=2,
        seed=7,
    )
    assert len(gt.planted_flips) == 4
    assert len(gt.planted_contradictions) == 2
    assert len(gt.planted_leakage) == 2
    # Contradictions are placed far apart (first third vs last third)
    for c in gt.planted_contradictions:
        assert abs(c["row_b"] - c["row_a"]) >= len(gt.corrupted_train) // 3

    tfidf_res = audit_dataset_tfidf_baseline(gt, top_k=10)
    assert "label_flips" in tfidf_res["verification"]

    classical = evaluate_classical_baselines(train, test, allow_abstain=False)
    assert classical["tfidf_logreg"]["accuracy_pct"] == 100.0


def test_custom_csv_loader_and_html_report(tmp_path: Path) -> None:
    csv_file = tmp_path / "mini.csv"
    csv_file.write_text("text,label\nReset my PIN,pin_reset\nCard stolen,card_lost\n", encoding="utf-8")
    loaded = load_custom_file(csv_file)
    assert len(loaded) == 2
    assert loaded[0].label == "pin_reset"

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    sample_scaling = {
        "benchmark_type": "scaling_curve",
        "dataset": "clinc150",
        "dataset_description": "Test desc",
        "opaque_labels": True,
        "allow_abstain": True,
        "n_classes": 150,
        "n_eval_total": 60,
        "n_eval_in_scope": 45,
        "n_eval_oos": 15,
        "classical_baselines": {"tfidf_logreg": {"accuracy_pct": 70.0}},
        "rag_baseline": {
            "method": "RAG-20 + SubQ Savant 1.4",
            "avg_input_tokens": 900,
            "avg_elapsed_s": 1.5,
            "total_list_cost_usd": 0.01,
            "metrics": {"accuracy_pct": 65.0, "in_scope_accuracy_pct": 75.0, "oos_abstain_f1_pct": 40.0},
        },
        "icl_curve": [
            {
                "shots": 20,
                "input_tokens": 1200,
                "warm_cache_hit_pct": 85.0,
                "cold_elapsed_s": 4.0,
                "warm_elapsed_s": 3.0,
                "total_list_cost_usd": 0.002,
                "cache_cost_savings_pct": 50.0,
                "metrics": {"accuracy_pct": 25.0, "in_scope_accuracy_pct": 15.0, "oos_abstain_f1_pct": 50.0},
            },
            {
                "shots": 15000,
                "input_tokens": 340000,
                "warm_cache_hit_pct": 99.8,
                "cold_elapsed_s": 14.0,
                "warm_elapsed_s": 9.0,
                "total_list_cost_usd": 0.05,
                "cache_cost_savings_pct": 72.0,
                "metrics": {"accuracy_pct": 92.0, "in_scope_accuracy_pct": 93.0, "oos_abstain_f1_pct": 88.0},
            },
        ],
    }
    (res_dir / "scaling_clinc150.json").write_text(json.dumps(sample_scaling), encoding="utf-8")
    out_html = build_html_report(res_dir, tmp_path / "report.html")
    text = out_html.read_text(encoding="utf-8")
    assert "ZeroGrad — Live SubQ Savant 1.4 Verification Report" in text
    assert "99.8%" in text
    assert "<svg" in text


def test_generative_json_benchmark_and_scoring(tmp_path: Path) -> None:
    train, test = build_erp_json_benchmark(n_train=30, n_test=5, seed=42)
    assert len(train) == 30 and len(test) == 5
    gold = [ex.output_text for ex in test]
    perfect = score_structured_predictions(gold, gold)
    assert perfect["exact_match_pct"] == 100.0
    assert perfect["field_accuracy_pct"] == 100.0

    # Test JSONL pair loading
    p = tmp_path / "pairs.jsonl"
    p.write_text('{"input": "a", "output": {"k": 1}}\n{"input": "b", "output": {"k": 2}}\n', encoding="utf-8")
    loaded = load_pair_file(p)
    assert len(loaded) == 2 and '"k":1' in loaded[0].output_text
