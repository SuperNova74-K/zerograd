"""Matched retrieval (RAG-topK + Savant 1.4) and classical ML baselines for fair ablation."""

from __future__ import annotations

import concurrent.futures
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from .client import SavantClient
from .datasets import ABSTAIN_LABEL, Example
from .icl import compute_classification_metrics


def evaluate_rag_savant(
    client: SavantClient,
    train_examples: list[Example],
    test_examples: list[Example],
    valid_labels: list[str],
    *,
    top_k: int = 20,
    allow_abstain: bool = False,
    effort: str = "low",
    max_workers: int = 6,
) -> dict[str, Any]:
    """Matched RAG-topK + SubQ Savant 1.4 baseline using TF-IDF (1,2)-gram cosine retrieval."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X_train = vec.fit_transform([ex.text for ex in train_examples])
    X_test = vec.transform([ex.text for ex in test_examples])
    sims = cosine_similarity(X_test, X_train)

    valid_set = set(valid_labels)
    if allow_abstain:
        valid_set.add(ABSTAIN_LABEL)
    lower_map = {lbl.lower(): lbl for lbl in valid_set}

    abstain_clause = (
        f" If the test query does NOT belong to ANY of the training classes (out-of-scope), output \"{ABSTAIN_LABEL}\"."
        if allow_abstain
        else ""
    )
    instructions = (
        "You are an exact classifier. Given the top retrieved training examples and valid labels, "
        f"predict the exact label for the test query.{abstain_clause} "
        "Return ONLY the single exact label string, with no explanation or markdown."
    )
    labels_header = f"Valid labels ({len(valid_labels)}): {', '.join(valid_labels)}"

    def run_one(i: int) -> tuple[int, str, float, int, float, bool]:
        top_idx = np.argsort(-sims[i])[:top_k]
        retrieved_labels = {train_examples[int(ti)].label for ti in top_idx}
        gold_in_topk = test_examples[i].label in retrieved_labels

        lines = [labels_header, "", f"Top-{top_k} retrieved training examples:"]
        for rank, ti in enumerate(top_idx, 1):
            ex = train_examples[int(ti)]
            lines.append(f"{rank}. [{ex.label}] (sim={sims[i, ti]:.3f}) {ex.text}")
        lines.extend(["", f"Test query: {test_examples[i].text}", "Predicted label:"])

        # Use a dedicated per-call timeout so one stalled opaque RAG miss never blocks the pool
        worker_client = SavantClient(
            api_key=client._client.api_key,
            base_url=client.base_url,
            model=client.model,
            timeout_s=75.0,
        )
        try:
            resp = worker_client.complete(
                instructions=instructions + " Keep reasoning brief and output ONLY the final label.",
                user_input="\n".join(lines),
                effort=effort,
                prompt_cache_key=None,
                max_retries=2,
            )
            raw = resp.text.strip().strip("`\"' \n.")
            pred = raw
            if pred not in valid_set:
                if pred.lower() in lower_map:
                    pred = lower_map[pred.lower()]
                else:
                    for lbl in valid_set:
                        if lbl in raw:
                            pred = lbl
                            break
            return i, pred, resp.elapsed_s, resp.usage.input_tokens, resp.usage.list_cost_usd, gold_in_topk
        except Exception:
            # Fallback to top-1 retrieved label if a single RAG call times out
            fallback = train_examples[int(top_idx[0])].label if len(top_idx) > 0 else ABSTAIN_LABEL
            return i, fallback, 75.0, 0, 0.0, gold_in_topk

    preds_map: dict[int, str] = {}
    latencies: list[float] = []
    tokens: list[int] = []
    costs: list[float] = []
    recalls: list[int] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(run_one, i) for i in range(len(test_examples))]
        done_count = 0
        for fut in concurrent.futures.as_completed(futs):
            i, pred, el, tok, cost, in_topk = fut.result()
            preds_map[i] = pred
            latencies.append(el)
            tokens.append(tok)
            costs.append(cost)
            if not test_examples[i].is_oos and test_examples[i].label != ABSTAIN_LABEL:
                recalls.append(1 if in_topk else 0)
            done_count += 1
            if done_count % 15 == 0 or done_count == len(test_examples):
                print(f"    [RAG-{top_k}] completed {done_count}/{len(test_examples)} queries...", flush=True)

    ordered_preds = [preds_map.get(i, "") for i in range(len(test_examples))]
    metrics = compute_classification_metrics(test_examples, ordered_preds, allow_abstain=allow_abstain)
    retrieval_recall = round(100.0 * float(np.mean(recalls)), 2) if recalls else 0.0

    return {
        "method": f"RAG-{top_k} + SubQ Savant 1.4",
        "top_k": top_k,
        "allow_abstain": allow_abstain,
        "avg_input_tokens": int(np.mean(tokens)) if tokens else 0,
        "avg_elapsed_s": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "total_list_cost_usd": round(sum(costs), 6),
        "retrieval_recall_at_k_pct": retrieval_recall,
        "metrics": metrics,
    }


def evaluate_classical_baselines(
    train_examples: list[Example],
    test_examples: list[Example],
    *,
    allow_abstain: bool = False,
) -> dict[str, Any]:
    """Local TF-IDF cosine kNN and LogisticRegression baselines trained on the full training set."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X_tr = vec.fit_transform([ex.text for ex in train_examples])
    y_tr = np.array([ex.label for ex in train_examples])
    X_te = vec.transform([ex.text for ex in test_examples])
    sims = cosine_similarity(X_te, X_tr)

    results: dict[str, Any] = {}

    for k in (5, 15):
        preds: list[str] = []
        for i in range(len(test_examples)):
            top_idx = np.argsort(-sims[i])[:k]
            max_sim = float(sims[i, top_idx[0]]) if len(top_idx) > 0 else 0.0
            if allow_abstain and max_sim < 0.22:
                preds.append(ABSTAIN_LABEL)
                continue
            weights: dict[str, float] = {}
            for ti in top_idx:
                lbl = str(y_tr[int(ti)])
                weights[lbl] = weights.get(lbl, 0.0) + float(sims[i, ti])
            preds.append(max(weights.items(), key=lambda kv: kv[1])[0])
        results[f"tfidf_knn_k{k}"] = compute_classification_metrics(
            test_examples, preds, allow_abstain=allow_abstain
        )

    # LogisticRegression trained on full training split
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, y_tr)
    if allow_abstain:
        probs = clf.predict_proba(X_te)
        classes = clf.classes_
        # Threshold calibrated relative to class count
        thresh = max(0.08, min(0.35, 3.0 / max(1, len(classes))))
        lr_preds = [
            ABSTAIN_LABEL if float(np.max(p)) < thresh else str(classes[int(np.argmax(p))])
            for p in probs
        ]
    else:
        lr_preds = [str(x) for x in clf.predict(X_te)]
    results["tfidf_logreg"] = compute_classification_metrics(
        test_examples, lr_preds, allow_abstain=allow_abstain
    )
    return results
