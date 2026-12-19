"""Whole-Dataset Global Auditing (label noise, contradictions, train/test leakage) & Zero-Gradient Repair Loop."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .client import SavantClient
from .datasets import Example
from .icl import evaluate_many_shot_icl


@dataclass
class AuditGroundTruth:
    corrupted_train: list[Example]
    test_subset: list[Example]
    planted_flips: dict[int, dict[str, Any]]
    planted_contradictions: list[dict[str, Any]]
    planted_leakage: list[dict[str, Any]]


def build_audit_benchmark(
    train_examples: list[Example],
    test_examples: list[Example],
    valid_labels: list[str],
    *,
    n_train: int = 2500,
    n_test_check: int = 60,
    n_flips: int = 12,
    n_contradictions: int = 4,
    n_leakage: int = 6,
    seed: int = 42,
) -> AuditGroundTruth:
    """Create a deterministic, verifiable audit benchmark with planted label flips, contradictions & leakage."""
    rng = random.Random(seed)
    base_train = rng.sample(train_examples, min(n_train, len(train_examples)))
    base_test = rng.sample(test_examples, min(n_test_check, len(test_examples)))

    rows: list[Example] = [
        Example(row_id=i, text=ex.text, label=ex.label, raw_label=ex.label) for i, ex in enumerate(base_train)
    ]

    # Pick non-overlapping indices for flips
    available = list(range(len(rows)))
    rng.shuffle(available)

    planted_flips: dict[int, dict[str, Any]] = {}
    for idx in available[:n_flips]:
        orig = rows[idx]
        wrong = rng.choice([lbl for lbl in valid_labels if lbl != orig.label])
        rows[idx] = Example(row_id=idx, text=orig.text, label=wrong, raw_label=orig.label)
        planted_flips[idx] = {
            "row_id": idx,
            "true_label": orig.label,
            "corrupted_label": wrong,
            "text": orig.text,
        }

    # Inject cross-row label contradictions (far apart in the dataset so small chunks cannot see both!)
    planted_contradictions: list[dict[str, Any]] = []
    used = set(planted_flips.keys())
    src_pool = [i for i in range(0, len(rows) // 3) if i not in used]
    dst_pool = [i for i in range((2 * len(rows)) // 3, len(rows)) if i not in used]
    rng.shuffle(src_pool)
    rng.shuffle(dst_pool)

    for src_i, dst_i in zip(src_pool[:n_contradictions], dst_pool[:n_contradictions]):
        src_ex = rows[src_i]
        wrong = rng.choice([lbl for lbl in valid_labels if lbl != src_ex.label])
        # Light surface variation so naive exact-string dedup misses it
        paraphrase = src_ex.text.rstrip("?.!") + " please help."
        rows[dst_i] = Example(row_id=dst_i, text=paraphrase, label=wrong, raw_label=src_ex.label)
        used.add(src_i)
        used.add(dst_i)
        planted_contradictions.append(
            {
                "row_a": src_i,
                "row_b": dst_i,
                "label_a": src_ex.label,
                "label_b": wrong,
                "text_a": src_ex.text,
                "text_b": paraphrase,
            }
        )

    # Inject cross-split train/test leakage (lightly paraphrased test queries leaked into train)
    planted_leakage: list[dict[str, Any]] = []
    leak_dst_pool = [i for i in range(len(rows)) if i not in used]
    rng.shuffle(leak_dst_pool)
    test_labeled = [
        Example(row_id=j, text=ex.text, label=ex.label, raw_label=ex.label) for j, ex in enumerate(base_test)
    ]
    for j in range(min(n_leakage, len(test_labeled), len(leak_dst_pool))):
        t_ex = test_labeled[j]
        tr_idx = leak_dst_pool[j]
        leaked_text = "Hi, " + t_ex.text[0].lower() + t_ex.text[1:] if len(t_ex.text) > 2 else t_ex.text
        rows[tr_idx] = Example(row_id=tr_idx, text=leaked_text, label=t_ex.label, raw_label=t_ex.label)
        used.add(tr_idx)
        planted_leakage.append(
            {
                "train_row_id": tr_idx,
                "test_row_id": t_ex.row_id,
                "label": t_ex.label,
                "train_text": leaked_text,
                "test_text": t_ex.text,
            }
        )

    return AuditGroundTruth(
        corrupted_train=rows,
        test_subset=test_labeled,
        planted_flips=planted_flips,
        planted_contradictions=planted_contradictions,
        planted_leakage=planted_leakage,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract the top-level JSON object from model output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _score_id_set(found: set[int], truth: set[int]) -> dict[str, Any]:
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "caught": tp,
        "total_planted": len(truth),
        "flagged_total": len(found),
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec, 2),
        "f1_pct": round(100.0 * f1, 2),
        "caught_ids": sorted(found & truth),
    }


def audit_dataset_whole_context(
    client: SavantClient,
    train_examples: list[Example],
    valid_labels: list[str],
    *,
    test_examples: list[Example] | None = None,
    effort: str = "high",
    max_label_flags: int = 22,
    ground_truth: AuditGroundTruth | None = None,
    cache_key: str | None = None,
) -> dict[str, Any]:
    """Single-pass SubQ Savant 1.4 whole-dataset global audit (noise + contradictions + leakage)."""
    lines = [
        "# WHOLE-DATASET GLOBAL QUALITY AUDIT",
        f"Training rows: {len(train_examples)} | Valid classes ({len(valid_labels)}): {', '.join(valid_labels)}",
        "Format: <row_id> | <assigned_label> | <text>",
        "--- TRAIN SPLIT ---",
    ]
    for ex in train_examples:
        lines.append(f"{ex.row_id} | {ex.label} | {ex.text}")
    lines.append("--- END TRAIN SPLIT ---")

    if test_examples:
        lines.append("")
        lines.append(f"--- HELD-OUT TEST SPLIT ({len(test_examples)} rows, for train/test leakage audit) ---")
        for ex in test_examples:
            lines.append(f"T{ex.row_id} | {ex.text}")
        lines.append("--- END TEST SPLIT ---")

    leakage_schema = (
        '\n  "train_test_leakage": [{"train_row_id": int, "test_row_id": int, "reason": str}],'
        if test_examples
        else ""
    )
    lines.extend(
        [
            "",
            "# AUDIT TASK",
            "Inspect the ENTIRE training dataset globally (and the held-out test split if provided) in ONE holistic pass.",
            "Find ALL of the following:",
            f"1. `label_errors`: Up to {max_label_flags} most clearly MISLABELED training rows where assigned_label contradicts the text and the global class definitions.",
            "2. `contradictions`: Pairs of training rows (even far apart in the table!) with nearly identical meaning/wording but CONFLICTING assigned labels.",
            *(
                ["3. `train_test_leakage`: Training rows that are exact or near-duplicate/paraphrased copies of a held-out test row (cite numeric `train_row_id` and numeric `test_row_id`, e.g. `T5` -> `5`)."]
                if test_examples
                else []
            ),
            "",
            "Return ONLY valid JSON with this exact schema:",
            "{",
            '  "label_errors": [{"row_id": int, "assigned_label": str, "suggested_label": str, "confidence": float, "reason": str}],',
            '  "contradictions": [{"row_a": int, "row_b": int, "label_a": str, "label_b": str, "reason": str}],'
            + leakage_schema,
            '  "dataset_health_summary": str',
            "}",
        ]
    )

    resp = client.complete(
        instructions=(
            "You are ZeroGrad Auditor, an expert whole-dataset ML data-quality auditor. "
            "Output ONLY valid JSON matching the requested schema. No markdown fences."
        ),
        user_input="\n".join(lines),
        effort=effort,
        prompt_cache_key=cache_key,
    )

    parsed = _extract_json_object(resp.text)
    label_errors = parsed.get("label_errors", []) if isinstance(parsed.get("label_errors"), list) else []
    contradictions = parsed.get("contradictions", []) if isinstance(parsed.get("contradictions"), list) else []
    leakage = parsed.get("train_test_leakage", []) if isinstance(parsed.get("train_test_leakage"), list) else []

    result: dict[str, Any] = {
        "method": "ZeroGrad Whole-Dataset Audit (SubQ Savant 1.4)",
        "n_train": len(train_examples),
        "n_test_checked": len(test_examples) if test_examples else 0,
        "call": resp.to_dict(),
        "label_errors": label_errors,
        "contradictions": contradictions,
        "train_test_leakage": leakage,
        "dataset_health_summary": parsed.get("dataset_health_summary", ""),
    }

    if ground_truth is not None:
        planted_flip_ids = set(ground_truth.planted_flips.keys())
        flagged_flip_ids = {
            int(item["row_id"])
            for item in label_errors
            if isinstance(item, dict) and str(item.get("row_id", "")).isdigit()
        }
        # Also credit contradictions that catch a planted flip or contradiction pair
        planted_contra_pairs = {
            tuple(sorted((int(c["row_a"]), int(c["row_b"])))) for c in ground_truth.planted_contradictions
        }
        flagged_contra_pairs: set[tuple[int, int]] = set()
        for item in contradictions:
            if isinstance(item, dict):
                try:
                    a = int(str(item["row_a"]).lstrip("T"))
                    b = int(str(item["row_b"]).lstrip("T"))
                    flagged_contra_pairs.add(tuple(sorted((a, b))))
                except (KeyError, ValueError, TypeError):
                    pass

        contra_tp = len(flagged_contra_pairs & planted_contra_pairs)
        contra_rec = 100.0 * contra_tp / max(1, len(planted_contra_pairs))
        contra_prec = 100.0 * contra_tp / max(1, len(flagged_contra_pairs)) if flagged_contra_pairs else 0.0
        contra_f1 = (
            2 * contra_prec * contra_rec / (contra_prec + contra_rec) if (contra_prec + contra_rec) > 0 else 0.0
        )

        planted_leak_pairs = {
            (int(x["train_row_id"]), int(x["test_row_id"])) for x in ground_truth.planted_leakage
        }
        flagged_leak_pairs: set[tuple[int, int]] = set()
        for item in leakage:
            if isinstance(item, dict):
                try:
                    tr_id = int(str(item["train_row_id"]).lstrip("T"))
                    te_id = int(str(item["test_row_id"]).lstrip("T"))
                    flagged_leak_pairs.add((tr_id, te_id))
                except (KeyError, ValueError, TypeError):
                    pass
        leak_tp = len(flagged_leak_pairs & planted_leak_pairs)
        leak_rec = 100.0 * leak_tp / max(1, len(planted_leak_pairs))
        leak_prec = 100.0 * leak_tp / max(1, len(flagged_leak_pairs)) if flagged_leak_pairs else 0.0
        leak_f1 = 2 * leak_prec * leak_rec / (leak_prec + leak_rec) if (leak_prec + leak_rec) > 0 else 0.0

        # Enrich label_errors with ground truth tag so UI can distinguish planted hits vs organic benchmark errors!
        enriched_errors = []
        for item in label_errors:
            if not isinstance(item, dict):
                continue
            rid = int(item["row_id"]) if str(item.get("row_id", "")).isdigit() else -1
            entry = dict(item)
            if rid in ground_truth.planted_flips:
                entry["ground_truth_status"] = "planted_flip_hit"
                entry["true_label"] = ground_truth.planted_flips[rid]["true_label"]
            elif any(rid in (c["row_a"], c["row_b"]) for c in ground_truth.planted_contradictions):
                entry["ground_truth_status"] = "planted_contradiction_hit"
            else:
                entry["ground_truth_status"] = "organic_benchmark_finding"
            if 0 <= rid < len(train_examples):
                entry["text"] = train_examples[rid].text
            enriched_errors.append(entry)
        result["label_errors"] = enriched_errors

        result["verification"] = {
            "label_flips": _score_id_set(flagged_flip_ids, planted_flip_ids),
            "contradictions": {
                "caught": contra_tp,
                "total_planted": len(planted_contra_pairs),
                "flagged_total": len(flagged_contra_pairs),
                "precision_pct": round(contra_prec, 2),
                "recall_pct": round(contra_rec, 2),
                "f1_pct": round(contra_f1, 2),
            },
            "train_test_leakage": {
                "caught": leak_tp,
                "total_planted": len(planted_leak_pairs),
                "flagged_total": len(flagged_leak_pairs),
                "precision_pct": round(leak_prec, 2),
                "recall_pct": round(leak_rec, 2),
                "f1_pct": round(leak_f1, 2),
            },
        }
    return result


def audit_dataset_chunked_baseline(
    client: SavantClient,
    ground_truth: AuditGroundTruth,
    valid_labels: list[str],
    *,
    chunk_size: int = 350,
    effort: str = "low",
) -> dict[str, Any]:
    """Small-context chunked auditor baseline: audits disjoint chunks independently (blind to global/cross-chunk structure)."""
    train = ground_truth.corrupted_train
    chunks = [train[i : i + chunk_size] for i in range(0, len(train), chunk_size)]
    flagged_flip_ids: set[int] = set()
    flagged_contra_pairs: set[tuple[int, int]] = set()
    total_cost = 0.0
    total_elapsed = 0.0

    for chunk in chunks:
        lines = [
            f"Valid classes ({len(valid_labels)}): {', '.join(valid_labels)}",
            "Format: <row_id> | <assigned_label> | <text>",
            "--- CHUNK ---",
        ]
        for ex in chunk:
            lines.append(f"{ex.row_id} | {ex.label} | {ex.text}")
        lines.append(
            '\nReturn ONLY JSON: {"label_errors": [{"row_id": int, "suggested_label": str}], '
            '"contradictions": [{"row_a": int, "row_b": int}]} (flag only clear errors, up to 3 per chunk).'
        )
        resp = client.complete(
            instructions="You are a chunked dataset auditor. Output ONLY valid JSON.",
            user_input="\n".join(lines),
            effort=effort,
        )
        total_cost += resp.usage.list_cost_usd
        total_elapsed += resp.elapsed_s
        parsed = _extract_json_object(resp.text)
        for item in parsed.get("label_errors", []) or []:
            if isinstance(item, dict) and str(item.get("row_id", "")).isdigit():
                flagged_flip_ids.add(int(item["row_id"]))
        for item in parsed.get("contradictions", []) or []:
            if isinstance(item, dict):
                try:
                    flagged_contra_pairs.add(tuple(sorted((int(item["row_a"]), int(item["row_b"])))))
                except (KeyError, ValueError, TypeError):
                    pass

    planted_flip_ids = set(ground_truth.planted_flips.keys())
    planted_contra_pairs = {
        tuple(sorted((int(c["row_a"]), int(c["row_b"])))) for c in ground_truth.planted_contradictions
    }
    contra_tp = len(flagged_contra_pairs & planted_contra_pairs)
    contra_rec = 100.0 * contra_tp / max(1, len(planted_contra_pairs))
    contra_prec = 100.0 * contra_tp / max(1, len(flagged_contra_pairs)) if flagged_contra_pairs else 0.0
    contra_f1 = 2 * contra_prec * contra_rec / (contra_prec + contra_rec) if (contra_prec + contra_rec) > 0 else 0.0

    return {
        "method": f"Chunked Small-Context Baseline ({chunk_size} rows/chunk, {len(chunks)} chunks)",
        "n_chunks": len(chunks),
        "total_elapsed_s": round(total_elapsed, 2),
        "total_list_cost_usd": round(total_cost, 6),
        "verification": {
            "label_flips": _score_id_set(flagged_flip_ids, planted_flip_ids),
            "contradictions": {
                "caught": contra_tp,
                "total_planted": len(planted_contra_pairs),
                "flagged_total": len(flagged_contra_pairs),
                "precision_pct": round(contra_prec, 2),
                "recall_pct": round(contra_rec, 2),
                "f1_pct": round(contra_f1, 2),
            },
            "train_test_leakage": {
                "caught": 0,
                "total_planted": len(ground_truth.planted_leakage),
                "flagged_total": 0,
                "precision_pct": 0.0,
                "recall_pct": 0.0,
                "f1_pct": 0.0,
                "note": "Chunked train-only windows cannot see held-out test split or cross-chunk duplicates.",
            },
        },
    }


def audit_dataset_tfidf_baseline(ground_truth: AuditGroundTruth, top_k: int = 20) -> dict[str, Any]:
    """Classical Cleanlab-style out-of-fold TF-IDF LogisticRegression confident-learning baseline."""
    rows = ground_truth.corrupted_train
    texts = [r.text for r in rows]
    labels = np.array([r.label for r in rows])

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X = vec.fit_transform(texts)

    # 3-fold out-of-fold self-confidence scoring
    oof_self_prob = np.ones(len(rows), dtype=float)
    # Filter classes with >= 3 samples for StratifiedKFold; fallback cleanly
    unique, counts = np.unique(labels, return_counts=True)
    min_count = int(np.min(counts)) if len(counts) > 0 else 0
    n_splits = min(3, max(2, min_count))
    if min_count >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for tr_idx, va_idx in skf.split(X, labels):
            clf = LogisticRegression(max_iter=600)
            clf.fit(X[tr_idx], labels[tr_idx])
            probs = clf.predict_proba(X[va_idx])
            cls_to_col = {c: j for j, c in enumerate(clf.classes_)}
            for row_pos, orig_idx in enumerate(va_idx):
                col = cls_to_col.get(labels[orig_idx])
                oof_self_prob[orig_idx] = float(probs[row_pos, col]) if col is not None else 0.0
    else:
        clf = LogisticRegression(max_iter=600)
        clf.fit(X, labels)
        probs = clf.predict_proba(X)
        cls_to_col = {c: j for j, c in enumerate(clf.classes_)}
        for i in range(len(rows)):
            col = cls_to_col.get(labels[i])
            oof_self_prob[i] = float(probs[i, col]) if col is not None else 0.0

    flagged_ids = {int(i) for i in np.argsort(oof_self_prob)[:top_k]}
    planted_flip_ids = set(ground_truth.planted_flips.keys())
    return {
        "method": f"Classical OOF TF-IDF Confident-Learning Baseline (top-{top_k})",
        "verification": {
            "label_flips": _score_id_set(flagged_ids, planted_flip_ids),
            "contradictions": {"caught": 0, "total_planted": len(ground_truth.planted_contradictions), "f1_pct": 0.0},
            "train_test_leakage": {"caught": 0, "total_planted": len(ground_truth.planted_leakage), "f1_pct": 0.0},
        },
    }


def run_zero_gradient_repair_loop(
    client: SavantClient,
    train_examples: list[Example],
    test_examples: list[Example],
    valid_labels: list[str],
    *,
    n_target_classes: int = 8,
    n_train_per_class: int = 20,
    poison_fraction: float = 0.35,
    opaque: bool = True,
    seed: int = 99,
) -> dict[str, Any]:
    """Closed-loop verifiable experiment:
    1. Build a classification task (opaque codes by default -> zero semantic shortcuts) with label poisoning.
    2. Evaluate Mega-ICL on poisoned training set -> degraded held-out accuracy.
    3. Run ZeroGrad Whole-Dataset Audit to detect & repair poisoned labels in ONE pass (0 gradient steps!).
    4. Re-evaluate Mega-ICL on repaired training set -> verify exact held-out accuracy recovery!
    """
    rng = random.Random(seed)
    by_lbl: dict[str, list[Example]] = {}
    for ex in train_examples:
        by_lbl.setdefault(ex.label, []).append(ex)
    test_by_lbl: dict[str, list[Example]] = {}
    for ex in test_examples:
        test_by_lbl.setdefault(ex.label, []).append(ex)

    eligible = sorted(
        l
        for l in valid_labels
        if len(by_lbl.get(l, [])) >= n_train_per_class and len(test_by_lbl.get(l, [])) >= 4
    )
    raw_chosen = rng.sample(eligible, min(n_target_classes, len(eligible)))
    l2code = {lbl: f"K{idx:02d}" for idx, lbl in enumerate(raw_chosen)} if opaque else {lbl: lbl for lbl in raw_chosen}
    chosen_labels = [l2code[lbl] for lbl in raw_chosen]

    # Build clean train & held-out test across chosen classes
    clean_train: list[Example] = []
    eval_test: list[Example] = []
    for raw_lbl in raw_chosen:
        code = l2code[raw_lbl]
        tr_sample = rng.sample(by_lbl[raw_lbl], n_train_per_class)
        for ex in tr_sample:
            clean_train.append(Example(row_id=len(clean_train), text=ex.text, label=code, raw_label=code))
        te_sample = rng.sample(test_by_lbl[raw_lbl], 4)
        for ex in te_sample:
            eval_test.append(Example(row_id=len(eval_test), text=ex.text, label=code, raw_label=code))
    rng.shuffle(eval_test)

    # Poison `poison_fraction` of rows per class deterministically (leaving 65% majority intact)
    poisoned_train = list(clean_train)
    poisoned_ids: dict[int, tuple[str, str]] = {}
    n_poison_per_class = max(1, int(round(n_train_per_class * poison_fraction)))
    for cls_idx, code in enumerate(chosen_labels):
        cls_rows = [i for i, ex in enumerate(poisoned_train) if ex.label == code]
        to_poison = rng.sample(cls_rows, min(n_poison_per_class, len(cls_rows) - 1))
        # Systematic confusion into the next class ring (harder than random noise!)
        target_wrong = chosen_labels[(cls_idx + 1) % len(chosen_labels)]
        for rid in to_poison:
            old = poisoned_train[rid]
            poisoned_ids[rid] = (old.label, target_wrong)
            poisoned_train[rid] = Example(row_id=old.row_id, text=old.text, label=target_wrong, raw_label=old.label)

    # Step 1: Evaluate on poisoned dataset (zero-gradient inference before repair)
    before_res = evaluate_many_shot_icl(
        client,
        poisoned_train,
        eval_test,
        chosen_labels,
        batch_size=len(eval_test),
        effort="low",
        cache_tag="repair-before",
    )

    # Step 2: Single-pass whole-dataset audit to detect & repair poisoned rows by global cluster majority
    audit_res = audit_dataset_whole_context(
        client,
        poisoned_train,
        chosen_labels,
        effort="high",
        max_label_flags=len(poisoned_ids) + 8,
    )

    repaired_train = list(poisoned_train)
    valid_set = set(chosen_labels)
    applied_repairs: list[dict[str, Any]] = []
    for flag in audit_res["label_errors"]:
        if not isinstance(flag, dict):
            continue
        rid = int(flag["row_id"]) if str(flag.get("row_id", "")).isdigit() else -1
        suggested = str(flag.get("suggested_label", "")).strip()
        if 0 <= rid < len(repaired_train) and suggested in valid_set and suggested != repaired_train[rid].label:
            old_ex = repaired_train[rid]
            repaired_train[rid] = Example(
                row_id=old_ex.row_id, text=old_ex.text, label=suggested, raw_label=old_ex.raw_label
            )
            applied_repairs.append(
                {
                    "row_id": rid,
                    "was_poisoned": rid in poisoned_ids,
                    "old_label": old_ex.label,
                    "repaired_label": suggested,
                    "true_label": old_ex.raw_label,
                    "exact_fix": suggested == old_ex.raw_label,
                }
            )

    # Step 3: Re-evaluate on repaired dataset (ZERO gradient steps!)
    after_res = evaluate_many_shot_icl(
        client,
        repaired_train,
        eval_test,
        chosen_labels,
        batch_size=len(eval_test),
        effort="low",
        cache_tag="repair-after",
    )

    before_acc = before_res["metrics"]["accuracy_pct"]
    after_acc = after_res["metrics"]["accuracy_pct"]
    return {
        "chosen_classes": chosen_labels,
        "n_train": len(poisoned_train),
        "n_test": len(eval_test),
        "n_poisoned_rows": len(poisoned_ids),
        "n_repairs_applied": len(applied_repairs),
        "n_exact_fixes": sum(1 for r in applied_repairs if r["exact_fix"]),
        "accuracy_before_repair_pct": before_acc,
        "accuracy_after_repair_pct": after_acc,
        "accuracy_gain_pct": round(after_acc - before_acc, 2),
        "before_eval": before_res,
        "after_eval": after_res,
        "audit_call": audit_res["call"],
        "repairs": applied_repairs,
    }
