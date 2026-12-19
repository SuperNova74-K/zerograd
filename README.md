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

---

## What is this?

**ZeroGrad** turns **[SubQ Savant 1.4](https://subq.ai)** into a ready-to-use ML model for any task whose labeled dataset fits in its **4,000,000-token context window**—yes, literally raw-dogging your entire CSV into a cached prompt.

No PyTorch. No GPUs. No feature engineering. No training loops. Point `zerograd` at a CSV of 10,000+ labeled examples and start classifying, catching out-of-scope inputs, and cleaning bad labels in **one command**.

---

## When is this actually useful?

- **Throwaway & fast-turnaround ML at scale:** Need a 150-class support ticket router, moderation tagger, or internal classifier *today*? Skip two weeks of ML pipelines and ship from a CSV in 60 seconds.
- **Zero-retrain iteration:** Product wants to split a category, rename 15 labels, or fix 30 bad examples? Edit the CSV—your "model" updates immediately with **0 gradient steps**.
- **Cryptic internal taxonomies:** Works even when labels are proprietary codes (`C000–C149`) no off-the-shelf LLM has ever seen.
- **Instant dataset X-ray & self-healing:** Drop a messy dataset in once (`zerograd audit`) to catch mislabeled rows, conflicting duplicates thousands of rows apart, and train/test leakage—then auto-patch them in-context before you ever spend money fine-tuning.

---

## Why couldn't we do this the old ways?

| Approach | What breaks |
| --- | --- |
| **Fine-tuning / Classical ML** | Requires ML engineers, training pipelines, and full retraining every time your labels change—heavy overhead for throwaway or fast-moving tasks. |
| **RAG (Retrieve Top-20)** | Only shows the model a tiny keyhole view. When someone asks an unrelated question, RAG still retrieves 20 "closest" matches and **hallucinates a confident wrong label 83% of the time**—and it physically cannot audit a dataset globally. |
| **Short-context LLMs (128K–200K)** | Can't fit 10,000+ full documents at once, and quadratic attention blows up cost and latency. |
| **ZeroGrad + SubQ Savant 1.4 (4M)** | Fits entire raw datasets whole (**2.09M tokens** verified), keeps latency nearly flat across `9×` token growth, hits **99.9% prefix cache reuse** (`$0.01/1M` cached), and knows when to say *"I don't know"* (**0.0% wrong guesses** on unrelated inputs). |

---

## Quickstart

```bash
git clone https://github.com/SuperNova74-K/zerograd.git && cd zerograd
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # add your SUBQ_API_KEY
```

Classify queries directly from a raw CSV (including saying `ABSTAIN` on unrelated inputs) in ~2 seconds:

```bash
zerograd predict --train examples/sample_train.csv --queries examples/sample_queries.csv --abstain
```

Audit your own dataset for label errors, cross-corpus contradictions, and train/test leakage in one pass:

```bash
zerograd audit --train your_train.csv --test your_test.csv --out results/my_audit.json
```

---

## Proof it works

All results below come from live runs on `subq-savant-1.4`. Explore every run interactively in **[`results/report.html`](./results/report.html)** or read the full tables, cost math, and honest scope notes in **[`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md)**.

### 1. Whole-corpus 2.09M-token classification beats RAG-20 by +26.6 pts

Packing all **10,834 full documents** of `20 Newsgroups` into one cached prefix beats matched `RAG-20` (**93.3% vs 66.7%**) and cuts wrong guesses on unrelated inputs from **83.3% down to 0.0%**.

<img src="./docs/newsgroups_2m_scaling.svg" alt="20 Newsgroups 2.09M-token scaling curve" width="100%" />

### 2. Learns 150 cryptic internal codes from scratch—and gets 4.2× faster as you add data

With every label name stripped to `C000–C149` (`CLINC150`), accuracy climbs from **53.3% → 95.0%** (`+10 pts` over `RAG-20`, while costing **less** via `99.9%` prefix caching). At full 15,000 shots, warm queries run **4.2× faster** than at 20 shots (`18.6s` vs `78.7s`) because seeing the full dataset removes ambiguity.

<img src="./docs/clinc150_scaling.svg" alt="CLINC150 150-class opaque scaling curve" width="100%" />

### 3. Single-pass dataset X-ray & self-healing (`+15.6 pts`, 0 gradient steps)

In one holistic pass over `Banking77` (2,500 train + 40 test rows), ZeroGrad caught **10/10 real label errors** (including genuine bugs in the official benchmark), **5/6 planted train/test leaks**, and contradictions **2,061 rows apart**—where chunked windows caught **0%**. Patching poisoned labels directly in-context recovered held-out accuracy from **78.1% → 93.8% (`+15.6 pts`)** with zero retraining.

<details>
<summary><strong>Expand quick numbers &amp; CLI reproduction commands</strong></summary>

- **20 Newsgroups (2.09M tokens, 10,834 docs):** `93.3%` overall · `91.7%` in-scope · `0.0%` wrong guesses on out-of-scope (`RAG-20`: `66.7%` overall, `83.3%` wrong guesses) · `99.9%` cache hit · `92.6s` cold / `93.5s` warm.
- **CLINC150 (150 opaque codes):** `53.3%` (20 shots) → `88.3%` (150) → `95.0%` (1,500, `$0.0086` total vs `$0.0123` for `RAG-20`) → `93.3%` (15,000, `18.6s` warm).
- **Banking77 Audit + Repair:** `5/6` planted leaks + contradictions `2,061` rows apart (`0` caught by chunked/TF-IDF baselines); zero-gradient repair `78.1% → 93.8%` (`33/44` poisoned rows restored).
- **Honest scope note:** On short, single-sentence datasets with obvious label names and high word overlap (like standard semantic `Banking77`), `RAG-20` ties full-train ICL (~92.5%). Full details in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

```bash
zerograd scale --dataset clinc150 --shots 20,150,1500,15000 --opaque --abstain
zerograd scale-2m --budgets 10000,250000,1000000,2400000 --opaque
zerograd audit --dataset banking77 --n-train 2500
zerograd report --results-dir results --out results/report.html
pytest -v
```

</details>

---

## Built with SubQ Savant 1.4

ZeroGrad talks to `subq-savant-1.4` over the OpenAI-compatible Responses API (`stream=True`) using byte-identical dataset prefixes with deterministic `prompt_cache_key` hashing (`99.4%–99.9%` cache hits at `$0.01/1M`), automatic concurrency budgeting, and `429` retry handling. See [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md#5-full-cli-reference--subq-savant-14-engineering) for architecture details.

**Credits & License:** Uses open datasets [`mteb/banking77`](https://huggingface.co/datasets/mteb/banking77), [`clinc/clinc_oos`](https://huggingface.co/datasets/clinc/clinc_oos), and [`SetFit/20_newsgroups`](https://huggingface.co/datasets/SetFit/20_newsgroups). Released under the [MIT License](./LICENSE).
