"""Dataset loaders, stratified sampling, opaque-code mapping, and controlled corruption helpers."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ABSTAIN_LABEL = "ABSTAIN"


@dataclass(frozen=True)
class Example:
    row_id: int
    text: str
    label: str
    is_oos: bool = False
    raw_label: str = ""


@dataclass
class DatasetBundle:
    name: str
    train: list[Example]
    test: list[Example]
    labels: list[str]
    label_to_opaque: dict[str, str]
    has_oos: bool = False
    description: str = ""


def clean_text(text: str, max_chars: int | None = None) -> str:
    """Normalize whitespace cleanly for compact tabular prompt packing."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if max_chars is not None and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + " ..."
    return cleaned


def load_builtin_dataset(name: str, *, max_doc_chars: int | None = None) -> DatasetBundle:
    """Load a canonical benchmark dataset from HuggingFace Hub."""
    from datasets import load_dataset

    key = name.lower().strip()
    if key == "banking77":
        ds = load_dataset("mteb/banking77")
        train_rows = list(ds["train"])
        test_rows = list(ds["test"])
        labels = sorted({r["label_text"] for r in train_rows})
        l2o = {lbl: f"C{idx:02d}" for idx, lbl in enumerate(labels)}
        train = [
            Example(
                row_id=i,
                text=clean_text(r["text"], max_doc_chars),
                label=r["label_text"],
                raw_label=r["label_text"],
            )
            for i, r in enumerate(train_rows)
        ]
        test = [
            Example(
                row_id=i,
                text=clean_text(r["text"], max_doc_chars),
                label=r["label_text"],
                raw_label=r["label_text"],
            )
            for i, r in enumerate(test_rows)
        ]
        return DatasetBundle(
            name="banking77",
            train=train,
            test=test,
            labels=labels,
            label_to_opaque=l2o,
            has_oos=False,
            description="Banking77: 77 fine-grained banking support intent classes (9,993 train / 3,076 test).",
        )

    if key in ("clinc150", "clinc_oos", "clinc"):
        ds = load_dataset("clinc/clinc_oos", "plus")
        feat = ds["train"].features["intent"]
        names = list(feat.names)
        oos_idx = feat.str2int("oos")
        in_scope_labels = sorted(n for n in names if n != "oos")
        l2o = {lbl: f"C{idx:03d}" for idx, lbl in enumerate(in_scope_labels)}

        train: list[Example] = []
        for i, r in enumerate(ds["train"]):
            idx = int(r["intent"])
            if idx == oos_idx:
                continue  # keep train strictly in-scope so ABSTAIN is genuine OOD detection
            lbl = names[idx]
            train.append(
                Example(
                    row_id=len(train),
                    text=clean_text(r["text"], max_doc_chars),
                    label=lbl,
                    is_oos=False,
                    raw_label=lbl,
                )
            )

        test: list[Example] = []
        for i, r in enumerate(ds["test"]):
            idx = int(r["intent"])
            is_oos = idx == oos_idx
            lbl = ABSTAIN_LABEL if is_oos else names[idx]
            test.append(
                Example(
                    row_id=i,
                    text=clean_text(r["text"], max_doc_chars),
                    label=lbl,
                    is_oos=is_oos,
                    raw_label="oos" if is_oos else lbl,
                )
            )
        return DatasetBundle(
            name="clinc150",
            train=train,
            test=test,
            labels=in_scope_labels,
            label_to_opaque=l2o,
            has_oos=True,
            description="CLINC150 (plus): 150 intent classes + 1,000 out-of-scope ABSTAIN test queries (15,000 in-scope train).",
        )

    if key in ("newsgroups20", "20newsgroups", "20ng"):
        ds = load_dataset("SetFit/20_newsgroups")
        train_raw = [r for r in ds["train"] if len(r["text"].strip()) >= 40]
        test_raw = [r for r in ds["test"] if len(r["text"].strip()) >= 40]
        labels = sorted({r["label_text"] for r in train_raw})
        l2o = {lbl: f"T{idx:02d}" for idx, lbl in enumerate(labels)}
        train = [
            Example(
                row_id=i,
                text=clean_text(r["text"], max_doc_chars),
                label=r["label_text"],
                raw_label=r["label_text"],
            )
            for i, r in enumerate(train_raw)
        ]
        test = [
            Example(
                row_id=i,
                text=clean_text(r["text"], max_doc_chars),
                label=r["label_text"],
                raw_label=r["label_text"],
            )
            for i, r in enumerate(test_raw)
        ]
        return DatasetBundle(
            name="newsgroups20",
            train=train,
            test=test,
            labels=labels,
            label_to_opaque=l2o,
            has_oos=False,
            description="20 Newsgroups: 10,800+ full raw documents across 20 topic classes (~3.4M tokens full train).",
        )

    raise ValueError(f"Unknown built-in dataset {name!r}. Choose from: banking77, clinc150, newsgroups20.")


def load_custom_file(
    path: str | Path,
    *,
    text_col: str = "text",
    label_col: str = "label",
    max_doc_chars: int | None = None,
) -> list[Example]:
    """Load a user CSV or JSONL dataset into Example records."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")

    rows: list[dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of objects")
        rows = data
    else:
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    examples: list[Example] = []
    for i, r in enumerate(rows):
        txt = clean_text(str(r[text_col]), max_doc_chars)
        lbl = str(r.get(label_col, "")).strip()
        examples.append(
            Example(
                row_id=i,
                text=txt,
                label=lbl,
                is_oos=(lbl.upper() == ABSTAIN_LABEL),
                raw_label=lbl,
            )
        )
    return examples


def to_opaque(examples: list[Example], label_to_opaque: dict[str, str]) -> list[Example]:
    """Map labels to opaque class codes (preserving ABSTAIN for OOS rows)."""
    out: list[Example] = []
    for ex in examples:
        if ex.is_oos or ex.label == ABSTAIN_LABEL:
            mapped = ABSTAIN_LABEL
        else:
            mapped = label_to_opaque[ex.label]
        out.append(
            Example(
                row_id=ex.row_id,
                text=ex.text,
                label=mapped,
                is_oos=ex.is_oos,
                raw_label=ex.raw_label or ex.label,
            )
        )
    return out


def stratified_sample(examples: list[Example], n: int, seed: int = 42) -> list[Example]:
    """Deterministic round-robin stratified sample across labels."""
    rng = random.Random(seed)
    if n >= len(examples):
        out = list(examples)
        rng.shuffle(out)
        return out

    by_label: dict[str, list[Example]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)
    labels = sorted(by_label.keys())
    for lbl in labels:
        rng.shuffle(by_label[lbl])

    selected: list[Example] = []
    idx = 0
    while len(selected) < n:
        progressed = False
        for lbl in labels:
            bucket = by_label[lbl]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        idx += 1
    rng.shuffle(selected)
    return selected


def sample_eval_with_oos(
    test_examples: list[Example],
    *,
    n_in_scope: int,
    n_oos: int = 0,
    extra_oos_pool: list[Example] | None = None,
    seed: int = 123,
) -> list[Example]:
    """Build a deterministic evaluation set combining stratified in-scope and OOS ABSTAIN items."""
    rng = random.Random(seed)
    in_scope = [ex for ex in test_examples if not ex.is_oos and ex.label != ABSTAIN_LABEL]
    oos = [ex for ex in test_examples if ex.is_oos or ex.label == ABSTAIN_LABEL]
    chosen = stratified_sample(in_scope, n_in_scope, seed=seed)

    if n_oos > 0:
        pool = oos if oos else (extra_oos_pool or [])
        if not pool:
            raise ValueError("Requested n_oos > 0 but no OOS examples or extra_oos_pool available")
        pool_copy = list(pool)
        rng.shuffle(pool_copy)
        for ex in pool_copy[:n_oos]:
            chosen.append(
                Example(
                    row_id=ex.row_id,
                    text=ex.text,
                    label=ABSTAIN_LABEL,
                    is_oos=True,
                    raw_label=ex.raw_label or "oos",
                )
            )

    rng.shuffle(chosen)
    return chosen


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.8 chars/token for mixed prose + labels)."""
    return max(1, int(len(text) / 3.8))


def sample_up_to_token_budget(
    examples: list[Example],
    target_tokens: int,
    *,
    seed: int = 42,
) -> list[Example]:
    """Stratified-balanced sample packed cleanly up to a target token budget."""
    rng = random.Random(seed)
    by_label: dict[str, list[Example]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)
    labels = sorted(by_label.keys())
    for lbl in labels:
        rng.shuffle(by_label[lbl])

    selected: list[Example] = []
    running_tokens = 250
    idx = 0
    while True:
        progressed = False
        for lbl in labels:
            bucket = by_label[lbl]
            if idx < len(bucket):
                ex = bucket[idx]
                ex_tok = estimate_tokens(f"{ex.row_id} | {ex.label} | {ex.text}\n")
                if running_tokens + ex_tok <= target_tokens:
                    selected.append(ex)
                    running_tokens += ex_tok
                    progressed = True
        if not progressed:
            break
        idx += 1
    rng.shuffle(selected)
    return selected
