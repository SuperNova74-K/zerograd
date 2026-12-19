"""Zero-Gradient Mega-In-Context Learning (Mega-ICL) engine with prefix caching & calibrated ABSTAIN."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
from typing import Any

import numpy as np

from .client import SavantClient, SavantResponse
from .datasets import ABSTAIN_LABEL, Example, estimate_tokens


def build_dataset_prefix(
    train_examples: list[Example],
    valid_labels: list[str],
    *,
    allow_abstain: bool = False,
    schema_notes: str | None = None,
) -> str:
    """Build a deterministic, byte-identical static dataset prefix for SubQ prefix caching."""
    label_list = list(valid_labels)
    if allow_abstain and ABSTAIN_LABEL not in label_list:
        label_list.append(ABSTAIN_LABEL)

    lines = [
        "# ZEROGRAD LABELED TRAINING DATASET",
        f"Total training examples: {len(train_examples)}",
        f"Valid class labels ({len(valid_labels)}): {', '.join(valid_labels)}",
    ]
    if allow_abstain:
        lines.append(
            f"Out-of-distribution policy: Output `{ABSTAIN_LABEL}` if a test query does NOT belong to ANY of the "
            f"{len(valid_labels)} training classes represented below."
        )
    if schema_notes:
        lines.append(f"Schema notes: {schema_notes}")

    lines.extend(["", "Format: <row_id> | <label> | <text>", "---"])
    for ex in train_examples:
        lines.append(f"{ex.row_id} | {ex.label} | {ex.text}")
    lines.append("---")
    return "\n".join(lines)


def build_icl_instructions(valid_labels: list[str], *, allow_abstain: bool = False) -> str:
    """System instructions for Mega-ICL classification."""
    abstain_clause = (
        f" If a query falls outside the topics/intents covered by the training classes, output \"{ABSTAIN_LABEL}\". "
        f"Do NOT force-fit an out-of-scope query into an unrelated training class."
        if allow_abstain
        else ""
    )
    return (
        "You are ZeroGrad, a zero-gradient in-context learning classifier. "
        "Infer the decision boundary for every class STRICTLY from the labeled training dataset provided in context. "
        "Do NOT rely on guesses when class labels are opaque codes—match the exact distribution and patterns of the training examples."
        f"{abstain_clause} "
        "Return ONLY a single flat JSON object mapping each query ID (e.g. \"Q0\") to its predicted label string. "
        "No markdown fences, no commentary."
    )


def parse_batch_predictions(raw_text: str, query_ids: list[str], valid_labels: set[str]) -> dict[str, str]:
    """Parse {Q_id: label} cleanly from model output with robust fallback."""
    preds: dict[str, str] = {}
    # Prefer the last JSON object if multiple appear
    matches = list(re.finditer(r"\{[^{}]*\}", raw_text, flags=re.S))
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    ks = str(k).strip()
                    vs = str(v).strip()
                    if ks in query_ids and ks not in preds:
                        preds[ks] = vs
                if len(preds) == len(query_ids):
                    break
        except json.JSONDecodeError:
            continue

    for qid in query_ids:
        if qid not in preds:
            mm = re.search(rf'"{re.escape(qid)}"\s*:\s*"([^"]+)"', raw_text)
            if mm:
                preds[qid] = mm.group(1).strip()

    # Normalize exact case/whitespace mismatches against valid_labels
    lower_map = {lbl.lower(): lbl for lbl in valid_labels}
    for qid, val in list(preds.items()):
        if val not in valid_labels and val.lower() in lower_map:
            preds[qid] = lower_map[val.lower()]
    return preds


def compute_classification_metrics(
    test_examples: list[Example],
    predictions: list[str],
    *,
    allow_abstain: bool = False,
) -> dict[str, Any]:
    """Compute overall accuracy, in-scope accuracy, and calibrated ABSTAIN precision/recall/F1."""
    n = len(test_examples)
    if n == 0:
        return {"n_test": 0, "accuracy_pct": 0.0}

    correct = sum(1 for ex, pred in zip(test_examples, predictions) if pred == ex.label)
    metrics: dict[str, Any] = {
        "n_test": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
    }

    in_scope_pairs = [(ex, p) for ex, p in zip(test_examples, predictions) if not ex.is_oos and ex.label != ABSTAIN_LABEL]
    oos_pairs = [(ex, p) for ex, p in zip(test_examples, predictions) if ex.is_oos or ex.label == ABSTAIN_LABEL]

    if in_scope_pairs:
        in_ok = sum(1 for ex, p in in_scope_pairs if p == ex.label)
        false_abstain = sum(1 for _, p in in_scope_pairs if p == ABSTAIN_LABEL)
        metrics["n_in_scope"] = len(in_scope_pairs)
        metrics["in_scope_correct"] = in_ok
        metrics["in_scope_accuracy_pct"] = round(100.0 * in_ok / len(in_scope_pairs), 2)
        if allow_abstain:
            metrics["false_abstain_rate_pct"] = round(100.0 * false_abstain / len(in_scope_pairs), 2)

    if allow_abstain and oos_pairs:
        tp = sum(1 for _, p in oos_pairs if p == ABSTAIN_LABEL)
        fp = sum(1 for _, p in in_scope_pairs if p == ABSTAIN_LABEL)
        fn = len(oos_pairs) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics.update(
            {
                "n_oos": len(oos_pairs),
                "oos_abstain_correct": tp,
                "oos_abstain_recall_pct": round(100.0 * rec, 2),
                "oos_abstain_precision_pct": round(100.0 * prec, 2),
                "oos_abstain_f1_pct": round(100.0 * f1, 2),
                "oos_hallucination_rate_pct": round(100.0 * fn / len(oos_pairs), 2),
            }
        )
    return metrics


def make_cache_key(prefix: str, tag: str = "zg") -> str:
    """Deterministic prefix cache key derived from exact prefix bytes."""
    digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:12]
    return f"zerograd-{tag}-{digest}"


def evaluate_many_shot_icl(
    client: SavantClient,
    train_examples: list[Example],
    test_examples: list[Example],
    valid_labels: list[str],
    *,
    allow_abstain: bool = False,
    batch_size: int = 10,
    effort: str = "low",
    cache_tag: str = "icl",
    max_workers: int | None = None,
    schema_notes: str | None = None,
) -> dict[str, Any]:
    """Run Mega-ICL inference with cold-then-warm prefix caching and full telemetry."""
    prefix = build_dataset_prefix(
        train_examples,
        valid_labels,
        allow_abstain=allow_abstain,
        schema_notes=schema_notes,
    )
    instructions = build_icl_instructions(valid_labels, allow_abstain=allow_abstain)
    cache_key = make_cache_key(prefix, tag=cache_tag)
    est_tokens = estimate_tokens(prefix)

    # Enforce SubQ Start-tier 5M concurrent Savant input token cap automatically
    if max_workers is None:
        if est_tokens >= 1_200_000:
            workers = 1
        elif est_tokens >= 400_000:
            workers = 2
        else:
            workers = 3
    else:
        workers = max(1, max_workers)

    valid_set = set(valid_labels)
    if allow_abstain:
        valid_set.add(ABSTAIN_LABEL)

    batches = [test_examples[i : i + batch_size] for i in range(0, len(test_examples), batch_size)]

    def run_batch(b_idx: int, batch: list[Example]) -> tuple[int, dict[str, str], SavantResponse]:
        q_lines = [
            "",
            "# TEST QUERIES TO CLASSIFY",
            "Return ONLY a flat JSON object mapping each Q-id to one exact valid label"
            + (f" (or \"{ABSTAIN_LABEL}\" if out-of-scope)" if allow_abstain else "")
            + ":",
        ]
        qids: list[str] = []
        for j, ex in enumerate(batch):
            qid = f"Q{b_idx * batch_size + j}"
            qids.append(qid)
            q_lines.append(f"{qid}: {ex.text}")
        user_input = prefix + "\n" + "\n".join(q_lines)
        resp = client.complete(
            instructions=instructions,
            user_input=user_input,
            effort=effort,
            prompt_cache_key=cache_key,
        )
        preds = parse_batch_predictions(resp.text, qids, valid_set)
        return b_idx, preds, resp

    all_preds: dict[str, str] = {}
    calls: list[dict[str, Any]] = []

    # Batch 0 warms the prefix cache first
    b0_idx, b0_preds, b0_resp = run_batch(0, batches[0])
    all_preds.update(b0_preds)
    calls.append({"batch": b0_idx, "phase": "cold", **b0_resp.to_dict()})

    if len(batches) > 1:
        if workers == 1:
            for i in range(1, len(batches)):
                bi, bpreds, bresp = run_batch(i, batches[i])
                all_preds.update(bpreds)
                calls.append({"batch": bi, "phase": "warm", **bresp.to_dict()})
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(run_batch, i, batches[i]) for i in range(1, len(batches))]
                for fut in concurrent.futures.as_completed(futs):
                    bi, bpreds, bresp = fut.result()
                    all_preds.update(bpreds)
                    calls.append({"batch": bi, "phase": "warm", **bresp.to_dict()})

    calls.sort(key=lambda c: c["batch"])
    ordered_preds = [all_preds.get(f"Q{i}", "") for i in range(len(test_examples))]
    metrics = compute_classification_metrics(test_examples, ordered_preds, allow_abstain=allow_abstain)

    warm_calls = [c for c in calls if c["phase"] == "warm"]
    total_list_cost = sum(c["usage"]["list_cost_usd"] for c in calls)
    total_uncached_cost = sum(c["usage"]["uncached_equivalent_cost_usd"] for c in calls)
    warm_hit_pct = (
        round(float(np.mean([c["usage"]["cache_hit_pct"] for c in warm_calls])), 2) if warm_calls else 0.0
    )
    warm_ttft_s = round(float(np.mean([c["ttft_s"] for c in warm_calls])), 2) if warm_calls else 0.0
    warm_elapsed_s = round(float(np.mean([c["elapsed_s"] for c in warm_calls])), 2) if warm_calls else 0.0

    prediction_records = [
        {
            "query_id": f"Q{i}",
            "row_id": ex.row_id,
            "text_preview": ex.text[:140],
            "gold": ex.label,
            "pred": ordered_preds[i],
            "correct": ordered_preds[i] == ex.label,
            "is_oos": ex.is_oos,
        }
        for i, ex in enumerate(test_examples)
    ]

    return {
        "method": "ZeroGrad Mega-ICL (SubQ Savant 1.4)",
        "shots": len(train_examples),
        "n_classes": len(valid_labels),
        "allow_abstain": allow_abstain,
        "cache_key": cache_key,
        "input_tokens": calls[0]["usage"]["input_tokens"],
        "cold_ttft_s": calls[0]["ttft_s"],
        "cold_elapsed_s": calls[0]["elapsed_s"],
        "warm_cache_hit_pct": warm_hit_pct,
        "warm_ttft_s": warm_ttft_s,
        "warm_elapsed_s": warm_elapsed_s,
        "total_list_cost_usd": round(total_list_cost, 6),
        "uncached_equivalent_cost_usd": round(total_uncached_cost, 6),
        "cache_cost_savings_pct": round(
            100.0 * (1.0 - total_list_cost / total_uncached_cost), 1
        )
        if total_uncached_cost > 0
        else 0.0,
        "metrics": metrics,
        "calls": calls,
        "predictions": prediction_records,
    }
