<p align="center">
  <img src="./docs/banner.svg" alt="ZeroGrad — Zero-Gradient Mega-ICL & Whole-Dataset Auditing on SubQ Savant 1.4" width="100%" />
</p>

<p align="center">
  <a href="./results/report.html"><strong>Interactive Report</strong></a> ·
  <a href="#live-benchmarks"><strong>Verified Benchmarks</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#how-subq-savant-14-powers-zerograd"><strong>Architecture</strong></a>
</p>

---

**ZeroGrad** (`∇ = 0`) packs entire raw labeled datasets—up to **4,000,000 tokens**—directly into **[SubQ Savant 1.4](https://subq.ai)**'s prefix-cached context (`$0.01/1M` cached input) for zero-training classification with calibrated `ABSTAIN`, single-pass whole-dataset data auditing, and closed-loop in-context label repair.

### Why 4M Single-Request Context Beats Retrieval & Chunking

- **Eliminates RAG's OOS Hallucination Blindspot:** Top-`k` retrieval always surfaces plausible neighbors, forcing models to hallucinate on out-of-distribution queries (**83.3% OOS hallucination** for `RAG-20` on `20 Newsgroups` even at 100% Recall@20). Holding all **10,834 training docs (2.09M tokens)** in context drops OOS hallucination to **0.0%** (`+63.7 pts` OOS F1).
- **Makes Global Data Auditing Possible:** Spotting paraphrased label contradictions **2,061 rows apart** or paraphrased train/test leakage requires simultaneous cross-attention over the entire corpus—chunked windows caught **0%** of both.
- **Linear Latency + 99.9% Prefix Caching:** Scaling 9× from 232K → 2.09M tokens kept Savant latency nearly flat (`84.7s → 92.6s`) while hitting **99.9% cached input** (`59–65%` cost saved). On 150-class `CLINC150`, full 15,000-shot context ran **4.2× faster** warm than 20 shots (`18.6s` vs `78.7s`).

> **Scope note:** On short single-sentence tasks with transparent semantic labels and high lexical overlap (e.g., standard semantic `Banking77`, TF-IDF Recall@20 = 97.5%), `RAG-20` matches full-train ICL (~92.5%). ZeroGrad targets **opaque taxonomies, calibrated `ABSTAIN`, multi-million-token corpora, and whole-dataset auditing/repair**.

---

## Live Benchmarks

All metrics below are verified live against `subq-savant-1.4`. Raw telemetry lives in [`results/`](./results); open [`results/report.html`](./results/report.html) for the interactive Swiss-lab verification dashboard.

### 1. Multi-Million-Token Document Mega-ICL (`20 Newsgroups` · 2.09M Tokens)

<img src="./docs/newsgroups_2m_scaling.svg" alt="20 Newsgroups 2.09M Token Scaling" width="100%" />

| Method / Scale | Docs | Input Tokens | Overall | In-Scope | OOS `ABSTAIN` F1 | OOS Halluc. | Cache Hit | Cold / Warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeroGrad (`10K`) | 55 | 10,724 | 83.3% | 79.2% | 85.7% | 0.0% | 87.6% | 19.5s / 79.7s |
| ZeroGrad (`250K`) | 1,177 | 232,467 | 90.0% | 87.5% | 85.7% | 0.0% | 99.4% | 84.7s / 79.7s |
| ZeroGrad (`1.0M`) | 4,798 | 918,801 | 90.0% | 87.5% | **92.3%** | **0.0%** | **99.8%** | 83.7s / 77.6s |
| **ZeroGrad (Full · 2.09M)** | **10,834** | **2,086,695** | **93.3%** | **91.7%** | **92.3%** | **0.0%** | **99.9%** | **92.6s / 93.5s** |
| *Matched `RAG-20 + Savant 1.4`* | Top-20/q | ~4,208/q | 66.7% | 79.2% | 28.6% | 83.3% | 0% | per-query |
| *TF-IDF LogReg (full train)* | 10,834 | CPU | 66.7% | 66.7% | 57.1% | — | — | <0.5s |

### 2. 150-Class Opaque Scaling + `ABSTAIN` (`CLINC150` · `C000–C149`)

<img src="./docs/clinc150_scaling.svg" alt="CLINC150 150-Class Opaque Scaling" width="100%" />

| Method / Scale | Input Tokens | Overall | In-Scope | OOS `ABSTAIN` F1 | Cache Hit | Cold / Warm | List Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeroGrad (`20 shots`) | 1,262 | 53.3% | 40.0% | 53.9% | 79.4% | 44.1s / 78.7s | $0.0099 |
| ZeroGrad (`150 shots`) | 3,284 | 88.3% | 86.7% | **96.5%** | 61.7% | 62.2s / 89.9s | $0.0122 |
| **ZeroGrad (`1,500 shots`)** | **24,963** | **95.0%** | **95.6%** | **96.5%** | **99.9%** | 99.5s / 35.1s | **$0.0086** (-51%) |
| **ZeroGrad (`15,000 shots`)** | **241,626** | **93.3%** | **95.6%** | **92.9%** | **99.9%** | **19.3s / 18.6s** | $0.0343 (-66%) |
| *Matched `RAG-20 + Savant 1.4`* | ~1,031/q | 85.0% | 93.3% | 72.0% | 0% | per-query | $0.0123 |
| *TF-IDF LogReg (full train)* | CPU | 76.7% | 77.8% | 68.8% | — | <0.5s | $0.0000 |

### 3. Whole-Dataset Global Audit & Zero-Gradient Repair (`Banking77`)

| Method | Planted Flips | Cross-Corpus Contradictions | Train/Test Leakage |
| --- | --- | --- | --- |
| **ZeroGrad Audit (1 pass · 58.3K tok · 64.4s)** | **6/10 + 3 contra + 1 organic** (`10/10` real) | **1/4 planted + 4 organic** (up to 2,061 rows apart) | **5/6 planted (83.3%)** + organic leaks |
| *Chunked Baseline (500 rows/chunk)* | 6/10 (40% prec) | 0/4 (blind across chunks) | 0/6 (blind to test split) |
| *OOF TF-IDF Confident Learning* | 1/10 (10% rec) | 0/4 | 0/6 |

- **Closed-Loop Zero-Gradient Repair (`K00–K07`, 35% ring poisoning, `0` gradient steps):** **78.1% → 93.8% (`+15.6 pts`)** held-out accuracy recovery with **33/44** poisoned rows restored directly in-context.

---

## Quickstart

```bash
git clone https://github.com/SuperNova74-K/zerograd.git && cd zerograd
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env   # set SUBQ_API_KEY
```

Run live zero-gradient inference (with calibrated `ABSTAIN`) in ~2 seconds:

```bash
zerograd predict --train examples/sample_train.csv --queries examples/sample_queries.csv --abstain
```

| Command | Purpose |
| --- | --- |
| `zerograd predict --train data.csv --queries test.csv --abstain` | Fit any CSV/JSONL into Savant's cached prefix and classify |
| `zerograd scale --dataset clinc150 --shots 20,150,1500,15000 --opaque --abstain` | Run Many-Shot scaling + matched `RAG-20` & classical baselines |
| `zerograd scale-2m --budgets 10000,250000,1000000,2400000 --opaque` | Reproduce the 2.09M-token `20 Newsgroups` single-request run |
| `zerograd audit --dataset banking77 --n-train 2500` *(or `--train a.csv --test b.csv`)* | Single-pass noise, contradiction & leakage audit + repair loop |
| `zerograd report --results-dir results --out results/report.html` | Compile interactive dashboard + matched SVG charts |
| `pytest -v` | Run deterministic unit test suite (`7/7` passing) |

---

## How SubQ Savant 1.4 Powers ZeroGrad

- **Immutable Prefix Caching ([`icl.py`](./src/zerograd/icl.py)):** Serializes the dataset byte-identically at offset 0 with a SHA-256 `prompt_cache_key`, achieving **99.4%–99.9% cached input** (`$0.01/1M`).
- **Streaming SSE Client ([`client.py`](./src/zerograd/client.py)):** Uses OpenAI-compatible `/v1/responses` with `stream=True`, automatic Start-tier concurrency budgeting (`≤5M` concurrent input tokens), and `429/503/529` `Retry-After` backoff.
- **Effort-Matched Reasoning:** `reasoning.effort="low"` for fast Mega-ICL inference and `"high"` for single-pass global auditing, omitting `max_output_tokens` and `temperature` per Savant 1.4 specs.

---

## Credits & License

Built on open datasets [`mteb/banking77`](https://huggingface.co/datasets/mteb/banking77), [`clinc/clinc_oos`](https://huggingface.co/datasets/clinc/clinc_oos), and [`SetFit/20_newsgroups`](https://huggingface.co/datasets/SetFit/20_newsgroups), using `openai`, `datasets`, `scikit-learn`, `typer`, and `rich`. Released under the [MIT License](./LICENSE).
