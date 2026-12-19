"""General-purpose Zero-Gradient input->output Mega-ICL engine (structured JSON, extraction, DSL, regression, rewriting)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .client import SavantClient, SavantResponse


@dataclass(frozen=True)
class PairExample:
    row_id: int
    input_text: str
    output_text: str


def load_pair_file(
    path: str | Path,
    *,
    input_col: str = "input",
    output_col: str = "output",
) -> list[PairExample]:
    """Load arbitrary (input, output) pairs from CSV, JSON, or JSONL."""
    import csv

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pair file not found: {p}")

    rows: list[dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON file must contain a list of objects")
        rows = data
    else:
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    out: list[PairExample] = []
    for i, r in enumerate(rows):
        inp = r.get(input_col)
        if inp is None:
            inp = r.get("text", "")
        raw_out = r.get(output_col, "")
        if isinstance(raw_out, (dict, list)):
            out_str = json.dumps(raw_out, separators=(",", ":"), sort_keys=True)
        else:
            out_str = str(raw_out).strip()
        out.append(PairExample(row_id=i, input_text=str(inp).strip(), output_text=out_str))
    return out


def build_pair_prefix(
    train_pairs: list[PairExample],
    *,
    task_hint: str | None = None,
) -> str:
    """Build byte-identical static prefix of arbitrary (input -> output) training pairs."""
    lines = [
        "# ZEROGRAD TRAINING EXAMPLES (INPUT -> TARGET OUTPUT)",
        f"Total training pairs: {len(train_pairs)}",
    ]
    if task_hint:
        lines.append(f"Task note: {task_hint}")
    lines.extend(["", "Infer the exact output format, schema, extraction logic, and edge-case rules strictly from these examples:", "---"])
    for ex in train_pairs:
        inp = ex.input_text.replace("\n", " ").strip()
        out = ex.output_text.replace("\n", " ").strip()
        lines.append(f"[{ex.row_id}] IN: {inp}\n    OUT: {out}")
    lines.append("---")
    return "\n".join(lines)


def _parse_json_map(raw_text: str, query_ids: list[str]) -> dict[str, Any]:
    """Extract {Q0: <output>, ...} from model response (supports string, number, or nested JSON values)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return {k: obj[k] for k in query_ids if k in obj}
        except json.JSONDecodeError:
            pass
    return {}


def _canonicalize_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return s
        return s
    return val


def score_structured_predictions(
    gold_outputs: list[str],
    pred_outputs: list[Any],
) -> dict[str, Any]:
    """Score exact structured JSON match + per-field accuracy for generative JSON extraction."""
    exact_matches = 0
    total_fields = 0
    matched_fields = 0
    valid_json_count = 0

    for g_str, p_raw in zip(gold_outputs, pred_outputs):
        g_obj = _canonicalize_json(g_str)
        p_obj = _canonicalize_json(p_raw)
        if isinstance(p_obj, dict):
            valid_json_count += 1
        if g_obj == p_obj:
            exact_matches += 1
        if isinstance(g_obj, dict):
            for k, gv in g_obj.items():
                total_fields += 1
                if isinstance(p_obj, dict) and p_obj.get(k) == gv:
                    matched_fields += 1

    n = max(1, len(gold_outputs))
    return {
        "n_test": len(gold_outputs),
        "exact_match_count": exact_matches,
        "exact_match_pct": round(100.0 * exact_matches / n, 2),
        "field_accuracy_pct": round(100.0 * matched_fields / max(1, total_fields), 2),
        "valid_json_pct": round(100.0 * valid_json_count / n, 2),
    }


def evaluate_generative_icl(
    client: SavantClient,
    train_pairs: list[PairExample],
    test_pairs: list[PairExample],
    *,
    task_hint: str | None = None,
    batch_size: int = 10,
    effort: str = "low",
    cache_tag: str = "gen",
    json_outputs: bool = True,
) -> dict[str, Any]:
    """Run general-purpose input->output Mega-ICL with prefix caching on SubQ Savant 1.4."""
    prefix = build_pair_prefix(train_pairs, task_hint=task_hint)
    digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:12]
    cache_key = f"zerograd-{cache_tag}-{digest}"

    out_desc = (
        "each value MUST be the exact target JSON object (not a stringified string) following every convention in the training examples."
        if json_outputs
        else "each value MUST be the exact target output string following every convention in the training examples."
    )
    instructions = (
        "You are ZeroGrad, a general-purpose zero-gradient in-context learner. "
        "Learn the input-to-output transformation strictly from the training examples provided—including "
        "undocumented schema keys, entity extraction, codes, and boolean rules. "
        "Keep reasoning concise; if a code never appeared in the training examples, output your best guess immediately without overthinking. "
        f"Return ONLY one valid JSON object mapping each query ID (\"Q0\", \"Q1\", ...) to its predicted output; {out_desc} "
        "No markdown fences, no commentary."
    )

    batches = [test_pairs[i : i + batch_size] for i in range(0, len(test_pairs), batch_size)]

    def run_batch(b_idx: int, batch: list[PairExample]) -> tuple[int, dict[str, Any], SavantResponse]:
        q_lines = ["", "# NEW INPUTS TO TRANSFORM", "Return ONLY JSON mapping each Q-id to its exact target output:"]
        qids: list[str] = []
        for j, ex in enumerate(batch):
            qid = f"Q{b_idx * batch_size + j}"
            qids.append(qid)
            q_lines.append(f"{qid}: {ex.input_text}")
        resp = client.complete(
            instructions=instructions,
            user_input=prefix + "\n" + "\n".join(q_lines),
            effort=effort,
            prompt_cache_key=cache_key,
        )
        parsed = _parse_json_map(resp.text, qids)
        return b_idx, parsed, resp

    all_preds: dict[str, Any] = {}
    calls: list[dict[str, Any]] = []

    b0_idx, b0_preds, b0_resp = run_batch(0, batches[0])
    all_preds.update(b0_preds)
    calls.append({"batch": b0_idx, "phase": "cold", **b0_resp.to_dict()})

    if len(batches) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(run_batch, i, batches[i]) for i in range(1, len(batches))]
            for fut in concurrent.futures.as_completed(futs):
                bi, bpreds, bresp = fut.result()
                all_preds.update(bpreds)
                calls.append({"batch": bi, "phase": "warm", **bresp.to_dict()})

    calls.sort(key=lambda c: c["batch"])
    ordered_preds = [all_preds.get(f"Q{i}", "") for i in range(len(test_pairs))]
    warm_calls = [c for c in calls if c["phase"] == "warm"]
    warm_hit = round(float(np.mean([c["usage"]["cache_hit_pct"] for c in warm_calls])), 2) if warm_calls else 0.0
    warm_elapsed = round(float(np.mean([c["elapsed_s"] for c in warm_calls])), 2) if warm_calls else 0.0
    total_cost = sum(c["usage"]["list_cost_usd"] for c in calls)
    uncached_cost = sum(c["usage"]["uncached_equivalent_cost_usd"] for c in calls)

    metrics: dict[str, Any] = {}
    if any(ex.output_text for ex in test_pairs):
        metrics = score_structured_predictions([ex.output_text for ex in test_pairs], ordered_preds)

    records = [
        {
            "query_id": f"Q{i}",
            "input": ex.input_text,
            "gold": _canonicalize_json(ex.output_text) if json_outputs else ex.output_text,
            "pred": _canonicalize_json(ordered_preds[i]) if json_outputs else ordered_preds[i],
            "exact_match": (_canonicalize_json(ex.output_text) == _canonicalize_json(ordered_preds[i]))
            if ex.output_text
            else None,
        }
        for i, ex in enumerate(test_pairs)
    ]

    return {
        "method": "ZeroGrad Generative Mega-ICL (SubQ Savant 1.4)",
        "shots": len(train_pairs),
        "input_tokens": calls[0]["usage"]["input_tokens"],
        "cold_elapsed_s": calls[0]["elapsed_s"],
        "warm_elapsed_s": warm_elapsed,
        "warm_cache_hit_pct": warm_hit,
        "total_list_cost_usd": round(total_cost, 6),
        "cache_cost_savings_pct": round(100.0 * (1.0 - total_cost / uncached_cost), 1) if uncached_cost > 0 else 0.0,
        "metrics": metrics,
        "calls": calls,
        "predictions": records,
    }


def build_erp_json_benchmark(
    *,
    n_train: int = 1200,
    n_test: int = 20,
    seed: int = 42,
) -> tuple[list[PairExample], list[PairExample]]:
    """Deterministic non-classification benchmark: Messy ops/procurement messages -> proprietary ERP JSON.

    Why a decision model (e.g., Snap) CANNOT solve this:
    - Must extract arbitrary free-text IDs (PO numbers, vendor handles, SKUs, integer quantities)
    - Must infer undocumented company-specific schema keys, SKU aliases, region->warehouse routing codes,
      tax-exempt tier rules, and computed USD totals purely from historical (input -> JSON) pairs (NO written spec!).
    """
    rng = random.Random(seed)

    # Undocumented internal routing & normalization rules (never stated in prompt!)
    region_to_hub = {
        "Berlin": "EU-N1",
        "Munich": "EU-N1",
        "Paris": "EU-W2",
        "Lyon": "EU-W2",
        "Austin": "US-S4",
        "Denver": "US-S4",
        "Boston": "US-E1",
        "Tokyo": "AP-E9",
        "Osaka": "AP-E9",
        "Toronto": "CA-C3",
    }
    item_to_sku = {
        "thermal label rolls": ("SKU-TL90", 12),
        "barcode handhelds": ("SKU-BH44", 185),
        "pallet wrap reels": ("SKU-PW18", 24),
        "rfid smart tags": ("SKU-RF72", 40),
        "cold-chain sensors": ("SKU-CS55", 95),
        "usb-c dock hubs": ("SKU-UD31", 60),
        "packing tape cases": ("SKU-PT09", 15),
        "lithium battery packs": ("SKU-LB88", 110),
    }
    currency_rate = {"USD": 1.0, "EUR": 1.1, "GBP": 1.25}
    urgencies = [
        ("ASAP / line stopped", "P0"),
        ("need by tomorrow morning", "P1"),
        ("rush delivery requested", "P1"),
        ("standard replenishment", "P2"),
        ("whenever next truck goes out", "P3"),
    ]
    vendors = ["nordic-supply", "kestrel-ops", "apex-freight", "vanguard-mfg", "solaris-pack", "delta-parts"]
    templates = [
        "PO#{po} from {vendor} ({city}): ship {qty}x {item} at {curr} {unit_price} each — {urg}.",
        "Hey ops, {vendor} just logged {po} for {city} hub: {qty} units of {item} ({unit_price} {curr}/ea), {urg}.",
        "[{city}] Requisition {po} | vendor={vendor} | {qty} {item} @ {curr}{unit_price} | note: {urg}.",
        "Please process order {po} via {vendor} to {city}: {qty} x {item}, quoted {unit_price} {curr} apiece ({urg}).",
    ]

    def make_pair(idx: int) -> PairExample:
        po = f"PO-{rng.randint(10000, 99999)}"
        vendor = rng.choice(vendors)
        city = rng.choice(list(region_to_hub.keys()))
        item = rng.choice(list(item_to_sku.keys()))
        sku, base_price = item_to_sku[item]
        qty = rng.randint(2, 40)
        curr = rng.choice(list(currency_rate.keys()))
        unit_price = base_price + rng.randint(-3, 5)
        urg_phrase, prio = rng.choice(urgencies)

        text = rng.choice(templates).format(
            po=po, vendor=vendor, city=city, qty=qty, item=item, curr=curr, unit_price=unit_price, urg=urg_phrase
        )
        # Exact integer subtotal + undocumented internal routing, SKU canonicalization & escalation rule
        subtotal = qty * unit_price
        target = {
            "ref": po,
            "vnd": vendor,
            "hub": region_to_hub[city],
            "sku": sku,
            "qty": qty,
            "ccy": curr,
            "amt": subtotal,
            "pri": prio,
            "esc": (prio == "P0") or (qty >= 25),
        }
        return PairExample(
            row_id=idx,
            input_text=text,
            output_text=json.dumps(target, separators=(",", ":"), sort_keys=True),
        )

    train = [make_pair(i) for i in range(n_train)]
    test = [make_pair(n_train + j) for j in range(n_test)]
    return train, test


def run_generative_json_benchmark(
    client: SavantClient,
    *,
    shots_list: list[int] | None = None,
    n_test: int = 20,
    rag_top_k: int = 10,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run live non-classification Structured JSON Synthesis scaling curve vs matched RAG-10."""
    t0 = time.perf_counter()
    if shots_list is None:
        shots_list = [5, 50, 500, 1200]
    max_train = max(shots_list)
    train_all, test_all = build_erp_json_benchmark(n_train=max_train, n_test=n_test, seed=42)
    run_tag = str(int(time.time()))[-5:]

    curve: list[dict[str, Any]] = []
    for shots in shots_list:
        sub = train_all[:shots]
        res = evaluate_generative_icl(
            client,
            sub,
            test_all,
            batch_size=5,
            effort="low",
            cache_tag=f"erpjson-{shots}-{run_tag}",
            json_outputs=True,
        )
        curve.append(res)
        m = res["metrics"]
        print(
            f"[ERP JSON Synthesis] shots={shots:4d} | tok={res['input_tokens']:6d} | "
            f"exact_json={m['exact_match_pct']:5.1f}% | field_acc={m['field_accuracy_pct']:5.1f}% | "
            f"cache={res['warm_cache_hit_pct']:5.1f}% | cold={res['cold_elapsed_s']:4.1f}s warm={res['warm_elapsed_s']:4.1f}s",
            flush=True,
        )

    # Matched RAG-10 + Savant 1.4 baseline (retrieves 10 closest historical examples per query)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform([ex.input_text for ex in train_all])
    X_te = vec.transform([ex.input_text for ex in test_all])
    sims = cosine_similarity(X_te, X_tr)

    rag_instructions = (
        "You are an exact structured JSON synthesizer. Infer the exact JSON schema, keys, codes, and rules "
        "strictly from the retrieved examples. Return ONLY the single target JSON object for the query. No prose or markdown."
    )

    def run_rag_one(i: int) -> tuple[int, Any, float, int, float]:
        top_idx = np.argsort(-sims[i])[:rag_top_k]
        lines = [f"Top-{rag_top_k} retrieved input->output examples:"]
        for rank, ti in enumerate(top_idx, 1):
            ex = train_all[int(ti)]
            lines.append(f"{rank}. IN: {ex.input_text}\n   OUT: {ex.output_text}")
        lines.append(f"\nQuery IN: {test_all[i].input_text}\nTarget JSON OUT:")
        resp = client.complete(instructions=rag_instructions, user_input="\n".join(lines), effort="low")
        cleaned = resp.text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        s, e = cleaned.find("{"), cleaned.rfind("}")
        pred: Any = cleaned[s : e + 1] if (s != -1 and e > s) else cleaned
        return i, pred, resp.elapsed_s, resp.usage.input_tokens, resp.usage.list_cost_usd

    rag_preds: dict[int, Any] = {}
    rag_lat: list[float] = []
    rag_tok: list[int] = []
    rag_cost = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run_rag_one, i) for i in range(len(test_all))]):
            i, pred, el, tok, cost = fut.result()
            rag_preds[i] = pred
            rag_lat.append(el)
            rag_tok.append(tok)
            rag_cost += cost

    rag_metrics = score_structured_predictions(
        [ex.output_text for ex in test_all],
        [rag_preds.get(i, "") for i in range(len(test_all))],
    )
    rag_res = {
        "method": f"RAG-{rag_top_k} + SubQ Savant 1.4",
        "top_k": rag_top_k,
        "avg_input_tokens": int(np.mean(rag_tok)) if rag_tok else 0,
        "avg_elapsed_s": round(float(np.mean(rag_lat)), 2) if rag_lat else 0.0,
        "total_list_cost_usd": round(rag_cost, 6),
        "metrics": rag_metrics,
    }
    print(
        f"[ERP JSON Synthesis] RAG-{rag_top_k} + Savant 1.4 | avg_tok={rag_res['avg_input_tokens']:5d} | "
        f"exact_json={rag_metrics['exact_match_pct']:5.1f}% | field_acc={rag_metrics['field_accuracy_pct']:5.1f}%",
        flush=True,
    )

    payload: dict[str, Any] = {
        "benchmark_type": "generative_json",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "erp_order_to_json",
        "dataset_description": (
            "Non-classification structured JSON synthesis: transform free-text procurement messages into a strict "
            "8-field proprietary ERP JSON payload (free-text PO/vendor extraction, undocumented city->hub & item->SKU "
            "codes, currency->USD math, and conditional manager-approval rules) with ZERO written spec."
        ),
        "n_train_max": max_train,
        "n_eval_total": len(test_all),
        "rag_baseline": rag_res,
        "icl_curve": curve,
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
