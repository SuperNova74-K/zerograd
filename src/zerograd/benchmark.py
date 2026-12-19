"""Reproducible benchmark runners for ZeroGrad (scaling curves, 2M+ scale, RAG ablation, audit & repair)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .audit import (
    audit_dataset_chunked_baseline,
    audit_dataset_tfidf_baseline,
    audit_dataset_whole_context,
    build_audit_benchmark,
    run_zero_gradient_repair_loop,
)
from .baselines import evaluate_classical_baselines, evaluate_rag_savant
from .client import SavantClient
from .datasets import (
    load_builtin_dataset,
    sample_eval_with_oos,
    sample_up_to_token_budget,
    stratified_sample,
    to_opaque,
)
from .icl import evaluate_many_shot_icl


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_scaling_benchmark(
    client: SavantClient,
    *,
    dataset_name: str = "clinc150",
    shots_list: list[int] | None = None,
    opaque: bool = True,
    allow_abstain: bool = True,
    n_in_scope: int = 45,
    n_oos: int = 15,
    batch_size: int = 15,
    rag_top_k: int = 20,
    effort: str = "low",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Many-Shot ICL scaling curve vs matched RAG-topK + Savant 1.4 & classical baselines."""
    t0 = time.perf_counter()
    bundle = load_builtin_dataset(dataset_name)

    if opaque:
        train_all = to_opaque(bundle.train, bundle.label_to_opaque)
        test_all = to_opaque(bundle.test, bundle.label_to_opaque)
        labels = [bundle.label_to_opaque[l] for l in bundle.labels]
    else:
        train_all = bundle.train
        test_all = bundle.test
        labels = bundle.labels

    extra_oos = None
    if allow_abstain and not bundle.has_oos:
        # Use Banking77 / CLINC OOS queries as genuine out-of-domain ABSTAIN queries when dataset has no native OOS
        clinc_bundle = load_builtin_dataset("clinc150")
        extra_oos = [ex for ex in clinc_bundle.test if ex.is_oos]

    eval_set = sample_eval_with_oos(
        test_all,
        n_in_scope=n_in_scope,
        n_oos=n_oos if allow_abstain else 0,
        extra_oos_pool=extra_oos,
        seed=123,
    )

    if shots_list is None:
        shots_list = [20, 150, 1500, len(train_all)]

    classical = evaluate_classical_baselines(train_all, eval_set, allow_abstain=allow_abstain)
    run_tag = str(int(time.time()))[-5:]

    curve: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "benchmark_type": "scaling_curve",
        "timestamp_utc": _now_iso(),
        "dataset": dataset_name,
        "dataset_description": bundle.description,
        "opaque_labels": opaque,
        "allow_abstain": allow_abstain,
        "n_train_total": len(train_all),
        "n_classes": len(labels),
        "n_eval_total": len(eval_set),
        "n_eval_in_scope": n_in_scope,
        "n_eval_oos": n_oos if allow_abstain else 0,
        "classical_baselines": classical,
        "rag_baseline": None,
        "icl_curve": curve,
        "wall_time_s": 0.0,
    }

    for shots in shots_list:
        n_use = min(shots, len(train_all))
        sub = stratified_sample(train_all, n_use, seed=42)
        res = evaluate_many_shot_icl(
            client,
            sub,
            eval_set,
            labels,
            allow_abstain=allow_abstain,
            batch_size=batch_size,
            effort=effort,
            cache_tag=f"{dataset_name}-{'op' if opaque else 'real'}-{n_use}-{run_tag}",
        )
        curve.append(res)
        m = res["metrics"]
        ab_str = f" | OOS-F1={m.get('oos_abstain_f1_pct', 0):.1f}%" if allow_abstain and n_oos > 0 else ""
        print(
            f"[{dataset_name} {'opaque' if opaque else 'real'}] shots={n_use:5d} | "
            f"in_tok={res['input_tokens']:7d} | acc={m['accuracy_pct']:5.1f}% "
            f"(in={m.get('in_scope_accuracy_pct', m['accuracy_pct']):5.1f}%{ab_str}) | "
            f"cache={res['warm_cache_hit_pct']:5.1f}% | cold={res['cold_elapsed_s']:5.1f}s warm={res['warm_elapsed_s']:5.1f}s",
            flush=True,
        )
        if out_path:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            payload["wall_time_s"] = round(time.perf_counter() - t0, 1)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rag_res = evaluate_rag_savant(
        client,
        train_all,
        eval_set,
        labels,
        top_k=rag_top_k,
        allow_abstain=allow_abstain,
        effort=effort,
    )
    rm = rag_res["metrics"]
    print(
        f"[{dataset_name}] RAG-{rag_top_k} + Savant 1.4 | avg_tok={rag_res['avg_input_tokens']:5d} | "
        f"acc={rm['accuracy_pct']:5.1f}% (in={rm.get('in_scope_accuracy_pct', rm['accuracy_pct']):5.1f}% "
        f"OOS-F1={rm.get('oos_abstain_f1_pct', 0):.1f}%) | recall@{rag_top_k}={rag_res['retrieval_recall_at_k_pct']:.1f}%",
        flush=True,
    )
    payload["rag_baseline"] = rag_res
    payload["wall_time_s"] = round(time.perf_counter() - t0, 1)

    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_multimillion_scale_benchmark(
    client: SavantClient,
    *,
    target_token_budgets: list[int] | None = None,
    opaque: bool = True,
    n_in_scope: int = 24,
    n_oos: int = 6,
    batch_size: int = 10,
    rag_top_k: int = 20,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run true multi-million-token Mega-ICL benchmark on 20 Newsgroups (up to ~2.5M tokens in ONE cached prompt)."""
    t0 = time.perf_counter()
    # Cap individual outlier documents at 2,800 chars (~700 tokens) so one huge email doesn't dominate
    bundle = load_builtin_dataset("newsgroups20", max_doc_chars=2800)
    clinc_bundle = load_builtin_dataset("clinc150")
    oos_pool = [ex for ex in clinc_bundle.test if ex.is_oos]

    if opaque:
        train_all = to_opaque(bundle.train, bundle.label_to_opaque)
        test_all = to_opaque(bundle.test, bundle.label_to_opaque)
        labels = [bundle.label_to_opaque[l] for l in bundle.labels]
    else:
        train_all = bundle.train
        test_all = bundle.test
        labels = bundle.labels

    eval_set = sample_eval_with_oos(
        test_all,
        n_in_scope=n_in_scope,
        n_oos=n_oos,
        extra_oos_pool=oos_pool,
        seed=77,
    )

    if target_token_budgets is None:
        # Clean progression from 10K -> 250K -> 1.0M -> 2.4M tokens (safely inside 4M context & 5M Start-tier cap!)
        target_token_budgets = [10_000, 250_000, 1_000_000, 2_400_000]

    classical = evaluate_classical_baselines(train_all, eval_set, allow_abstain=True)
    run_tag = str(int(time.time()))[-5:]

    curve: list[dict[str, Any]] = []
    for budget in target_token_budgets:
        sub = sample_up_to_token_budget(train_all, budget, seed=42)
        res = evaluate_many_shot_icl(
            client,
            sub,
            eval_set,
            labels,
            allow_abstain=True,
            batch_size=batch_size,
            effort="low",
            cache_tag=f"20ng-{budget // 1000}k-{run_tag}",
            max_workers=1 if budget >= 900_000 else 2,
        )
        res["target_token_budget"] = budget
        curve.append(res)
        m = res["metrics"]
        print(
            f"[20Newsgroups 2M+ Scale] budget={budget:9d} | docs={len(sub):5d} | "
            f"actual_in_tok={res['input_tokens']:9d} | acc={m['accuracy_pct']:5.1f}% "
            f"(in={m.get('in_scope_accuracy_pct', 0):5.1f}% OOS-F1={m.get('oos_abstain_f1_pct', 0):5.1f}%) | "
            f"cache={res['warm_cache_hit_pct']:5.1f}% | cold={res['cold_elapsed_s']:5.1f}s warm={res['warm_elapsed_s']:5.1f}s",
            flush=True,
        )

    rag_res = evaluate_rag_savant(
        client,
        train_all,
        eval_set,
        labels,
        top_k=rag_top_k,
        allow_abstain=True,
        effort="low",
    )
    rm = rag_res["metrics"]
    print(
        f"[20Newsgroups] RAG-{rag_top_k} + Savant 1.4 | avg_tok={rag_res['avg_input_tokens']:5d} | "
        f"acc={rm['accuracy_pct']:5.1f}% (in={rm.get('in_scope_accuracy_pct', 0):5.1f}% "
        f"OOS-F1={rm.get('oos_abstain_f1_pct', 0):5.1f}%)",
        flush=True,
    )

    payload: dict[str, Any] = {
        "benchmark_type": "multimillion_scale",
        "timestamp_utc": _now_iso(),
        "dataset": "newsgroups20",
        "dataset_description": bundle.description,
        "opaque_labels": opaque,
        "allow_abstain": True,
        "n_train_total": len(train_all),
        "n_classes": len(labels),
        "n_eval_total": len(eval_set),
        "n_eval_in_scope": n_in_scope,
        "n_eval_oos": n_oos,
        "classical_baselines": classical,
        "rag_baseline": rag_res,
        "icl_curve": curve,
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }

    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_audit_and_repair_benchmark(
    client: SavantClient,
    *,
    dataset_name: str = "banking77",
    n_train: int = 2500,
    n_test_check: int = 40,
    n_flips: int = 10,
    n_contradictions: int = 4,
    n_leakage: int = 6,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Whole-Dataset Audit vs Chunked/TF-IDF baselines + Closed-Loop Zero-Gradient Repair."""
    t0 = time.perf_counter()
    bundle = load_builtin_dataset(dataset_name)
    gt = build_audit_benchmark(
        bundle.train,
        bundle.test,
        bundle.labels,
        n_train=n_train,
        n_test_check=n_test_check,
        n_flips=n_flips,
        n_contradictions=n_contradictions,
        n_leakage=n_leakage,
        seed=42,
    )

    print(
        f"[Audit Benchmark] Running ZeroGrad Whole-Dataset Audit on {len(gt.corrupted_train)} rows "
        f"(+{len(gt.test_subset)} test rows for leakage)...",
        flush=True,
    )
    whole_audit = audit_dataset_whole_context(
        client,
        gt.corrupted_train,
        bundle.labels,
        test_examples=gt.test_subset,
        effort="high",
        max_label_flags=20,
        ground_truth=gt,
    )
    v = whole_audit["verification"]
    print(
        f"  Whole-Context Audit ({whole_audit['call']['usage']['input_tokens']} tok, {whole_audit['call']['elapsed_s']}s): "
        f"Flips={v['label_flips']['caught']}/{v['label_flips']['total_planted']} (Rec {v['label_flips']['recall_pct']}%) | "
        f"Contradictions={v['contradictions']['caught']}/{v['contradictions']['total_planted']} (F1 {v['contradictions']['f1_pct']}%) | "
        f"Leakage={v['train_test_leakage']['caught']}/{v['train_test_leakage']['total_planted']} (F1 {v['train_test_leakage']['f1_pct']}%)",
        flush=True,
    )

    print("[Audit Benchmark] Running matched Chunked Small-Context baseline & TF-IDF baseline...", flush=True)
    chunked_audit = audit_dataset_chunked_baseline(client, gt, bundle.labels, chunk_size=500, effort="low")
    tfidf_audit = audit_dataset_tfidf_baseline(gt, top_k=20)
    cv = chunked_audit["verification"]
    tv = tfidf_audit["verification"]
    print(
        f"  Chunked Baseline: Flips={cv['label_flips']['caught']}/{cv['label_flips']['total_planted']} | "
        f"Contradictions={cv['contradictions']['caught']}/{cv['contradictions']['total_planted']} | "
        f"Leakage=0/{cv['train_test_leakage']['total_planted']}",
        flush=True,
    )
    print(
        f"  TF-IDF OOF Baseline: Flips={tv['label_flips']['caught']}/{tv['label_flips']['total_planted']} "
        f"(Rec {tv['label_flips']['recall_pct']}%)",
        flush=True,
    )

    print("[Repair Loop] Running closed-loop Zero-Gradient Repair (0 gradient steps)...", flush=True)
    repair_res = run_zero_gradient_repair_loop(
        client,
        bundle.train,
        bundle.test,
        bundle.labels,
        n_target_classes=8,
        n_train_per_class=20,
        poison_fraction=0.35,
        opaque=True,
        seed=99,
    )
    print(
        f"  Zero-Gradient Repair Loop: Before={repair_res['accuracy_before_repair_pct']:.1f}% -> "
        f"After={repair_res['accuracy_after_repair_pct']:.1f}% "
        f"(Gain: +{repair_res['accuracy_gain_pct']:.1f} pts, "
        f"{repair_res['n_exact_fixes']}/{repair_res['n_poisoned_rows']} poisoned rows exactly fixed!)",
        flush=True,
    )

    payload: dict[str, Any] = {
        "benchmark_type": "audit_and_repair",
        "timestamp_utc": _now_iso(),
        "dataset": dataset_name,
        "planted_summary": {
            "n_train": len(gt.corrupted_train),
            "n_test_checked": len(gt.test_subset),
            "n_flips": len(gt.planted_flips),
            "n_contradictions": len(gt.planted_contradictions),
            "n_leakage": len(gt.planted_leakage),
        },
        "whole_context_audit": whole_audit,
        "chunked_baseline": chunked_audit,
        "tfidf_baseline": tfidf_audit,
        "zero_gradient_repair": repair_res,
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }

    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
