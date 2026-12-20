<p align="center">
  <img src="./docs/banner.svg" alt="ZeroGrad — Stop training throwaway ML models" width="100%" />
</p>

<p align="center">
  <a href="#what-is-this"><strong>What is this?</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#proof-it-works"><strong>Proof it works</strong></a> ·
  <a href="./results/report.html"><strong>Interactive Report</strong></a> ·
  <a href="./docs/BENCHMARKS.md"><strong>Full Benchmarks</strong></a>
</p>


https://github.com/user-attachments/assets/76c32f81-feb3-42d1-b17b-d2ba61e6f649


---

## What is this?

**ZeroGrad** turns **[SubQ Savant 1.4](https://subq.ai)** into a custom ML model for **any task whose dataset fits in its 4,000,000-token context window**—yes, literally raw-dogging your entire CSV or JSONL into a cached prompt.

**Not just classification** (where a fixed-choice decision model could suffice): feed ZeroGrad arbitrary `(input → output)` examples—structured JSON extraction, undocumented legacy API/ERP transforms, custom DSL/SQL generation, domain rewriting, many-class routing with *"I don't know"* detection, or whole-dataset auditing & repair—with **zero PyTorch, zero GPUs, and zero training loops**.

---

## When is this actually useful?

- **Any throwaway or fast-turnaround ML task at scale:** Need a custom order-to-ERP JSON extractor, a 150-class ticket router, or a domain rewriter *today*? Skip weeks of ML engineering—pass a file of examples and ship in 60 seconds.
- **Zero-spec structured generation:** Have thousands of historical `(raw_message → target_json)` logs with messy, undocumented company conventions? Drop them in and let Savant infer the entire schema, entity extraction, and business rules (**33.3% → 100.0%** exact JSON, zero written spec).
- **Zero-retrain iteration:** Need to add a new JSON field, split a category, or fix 30 bad examples? Edit the file—your "model" updates immediately with **0 gradient steps**.
- **Whole-dataset X-ray & self-healing:** Drop a messy dataset in once (`zerograd audit`) to catch mislabeled rows, conflicting duplicates thousands of rows apart, and train/test leakage—then auto-patch them in-context before ever paying to fine-tune.

---

## Why couldn't we do this the old ways?

| Approach | What breaks |
| --- | --- |
| **Fine-tuning / Custom ML** | Slow to build, needs ML engineers, and forces full retraining whenever schemas or labels evolve. |
| **Decision models (e.g., Snap)** | Limited to fixed multiple-choice/yes-no/score outputs and 384K context—cannot extract free-text IDs, compute values, or synthesize structured JSON/code/text. |
| **RAG (Retrieve Top-k)** | Tiny keyhole view: misses multi-rule schema mappings (**80% vs 100%** on JSON synthesis), hallucinates on unrelated inputs (**83% vs 0%** wrong guesses), and physically cannot audit a dataset globally. |
| **ZeroGrad + SubQ Savant 1.4 (4M)** | Holds entire datasets whole (**2.09M tokens** verified), handles **any generative or classification mapping**, keeps latency nearly flat across `9×` token growth, and hits **99.9% prefix cache reuse** (`$0.01/1M` cached). |

---

## Quickstart

```bash
git clone https://github.com/SuperNova74-K/zerograd.git && cd zerograd
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # add your SUBQ_API_KEY
```

**1. Any `(input → structured JSON / text)` task (`zerograd learn`):**

```bash
zerograd learn \
  --train examples/sample_extract_train.jsonl \
  --queries examples/sample_extract_queries.jsonl
```

**2. Classification with *"I don't know"* (`ABSTAIN`) detection (`zerograd predict`):**

```bash
zerograd predict \
  --train examples/sample_train.csv \
  --queries examples/sample_queries.csv \
  --abstain
```

**3. Single-pass dataset audit for noise, contradictions & train/test leakage (`zerograd audit`):**

```bash
zerograd audit --train your_train.csv --test your_test.csv --out results/my_audit.json
```

---

## Proof it works

All results below come from live runs on `subq-savant-1.4`. Explore every run interactively in **[`results/report.html`](./results/report.html)** or inspect full tables, cost math, and honest scope notes in **[`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md)**.

### 1. Beyond classification: Zero-spec structured JSON synthesis (`33.3% → 100.0%`)

Given only historical `(free-text ops order → 9-field ERP JSON)` pairs—with free-text PO/vendor extraction, undocumented city→hub & item→SKU codes, subtotal math, and conditional escalation rules—ZeroGrad jumps from **33.3% → 100.0% exact JSON** (`99.8%` cache hit at 1,500 pairs), beating matched `RAG-10` (**80.0%**) by **+20.0 pts**.

<img src="./docs/generative_json_scaling.svg" alt="Structured JSON synthesis scaling curve" width="100%" />

### 2. Whole-corpus 2.09M-token scaling beats RAG-20 by `+26.6 pts`

Packing all **10,834 full documents** of `20 Newsgroups` (**2,086,695 tokens**) into one cached prefix beats matched `RAG-20` (**93.3% vs 66.7%**) and cuts wrong guesses on unrelated inputs from **83.3% down to 0.0%**.

<img src="./docs/newsgroups_2m_scaling.svg" alt="20 Newsgroups 2.09M-token scaling curve" width="100%" />

### 3. Learns 150 cryptic internal codes from scratch—and runs `4.2×` faster with more data

With every label stripped to `C000–C149` (`CLINC150`), accuracy climbs **53.3% → 95.0%** (`+10 pts` over `RAG-20`, while costing **less** via `99.9%` prefix caching). At full 15,000 shots, warm queries run **4.2× faster** than at 20 shots (`18.6s` vs `78.7s`).

<img src="./docs/clinc150_scaling.svg" alt="CLINC150 150-class opaque scaling curve" width="100%" />

### 4. Single-pass dataset X-ray & self-healing (`+15.6 pts`, 0 gradient steps)

In one pass over `Banking77` (2,500 train + 40 test rows), ZeroGrad caught **10/10 real label errors** (including genuine bugs in the official benchmark), **5/6 planted train/test leaks**, and contradictions **2,061 rows apart**—where chunked windows caught **0%**. Patching poisoned labels directly in-context recovered held-out accuracy from **78.1% → 93.8% (`+15.6 pts`)** with zero retraining.

<details>
<summary><strong>Expand quick numbers &amp; CLI reproduction commands</strong></summary>

- **Structured JSON Synthesis (ERP orders → 9-field JSON, 0 written spec):** `33.3%` (5 pairs) → **`100.0%`** (50 / 500 / 1,500 pairs, `99.8%` cache hit) vs **`80.0%`** (`RAG-10`).
- **20 Newsgroups (2.09M tokens, 10,834 docs):** `93.3%` overall · `91.7%` in-scope · `0.0%` wrong guesses on unrelated inputs (`RAG-20`: `66.7%` overall, `83.3%` wrong guesses) · `99.9%` cache hit.
- **CLINC150 (150 opaque codes):** `53.3%` (20) → `88.3%` (150) → `95.0%` (1,500, `$0.0086` vs `$0.0123` `RAG-20`) → `93.3%` (15,000, `18.6s` warm).
- **Banking77 Audit + Repair:** `5/6` planted leaks + contradictions `2,061` rows apart (`0` caught by chunked/TF-IDF); zero-gradient repair `78.1% → 93.8%` (`33/44` poisoned rows restored).
- **Honest scope note:** On short, single-sentence datasets with obvious label names and high word overlap (standard semantic `Banking77`), `RAG-20` ties full-train ICL (~92.5%). Full tables in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

```bash
zerograd bench-generate --shots 5,50,500,1500 --n-test 15
zerograd scale-2m --budgets 10000,250000,1000000,2400000 --opaque
zerograd scale --dataset clinc150 --shots 20,150,1500,15000 --opaque --abstain
zerograd audit --dataset banking77 --n-train 2500
zerograd report --results-dir results --out results/report.html
pytest -v
```

</details>

---

## Built with SubQ Savant 1.4

ZeroGrad talks to `subq-savant-1.4` over the OpenAI-compatible Responses API (`stream=True`) using byte-identical dataset prefixes with deterministic `prompt_cache_key` hashing (`99.4%–99.9%` cache hits at `$0.01/1M`), automatic concurrency budgeting, and `429` retry handling. See [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) for architecture details.

**Credits & License:** Uses open datasets [`mteb/banking77`](https://huggingface.co/datasets/mteb/banking77), [`clinc/clinc_oos`](https://huggingface.co/datasets/clinc/clinc_oos), and [`SetFit/20_newsgroups`](https://huggingface.co/datasets/SetFit/20_newsgroups). Released under the [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)).
