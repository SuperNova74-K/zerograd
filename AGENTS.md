# AGENTS.md — ZeroGrad

Zero-gradient Mega-In-Context Learning (Mega-ICL) engine built on **SubQ Savant 1.4** (`subq-savant-1.4`, 4M-token context window, linear-scaling Subquadratic Sparse Attention).

## SubQ Savant 1.4 Verified API Guardrails

- **Base URL:** `https://api.subq.ai/v1` (OpenAI-compatible `/v1/responses` and `/v1/chat/completions`, Bearer `$SUBQ_API_KEY`).
- **Model ID:** `subq-savant-1.4` (`subq-savant-latest`).
- **ALWAYS stream (`stream: true`):** Non-streaming long-context or `max` reasoning calls can be dropped by upstream gateway idle timeouts (~300s).
- **Prefix Caching (`$0.01/1M` cached input):** Keep the immutable raw dataset prefix byte-identical at the start of every prompt and pass a consistent `prompt_cache_key` (or `x-session-id` header) across test queries; verify hits via `usage.input_tokens_details.cached_tokens`.
- **Reasoning & Sampling Rules:**
  - `temperature` must be omitted or `1` (non-`1` returns `400` on Chat Completions).
  - `reasoning.effort` must be `"low"`, `"high"`, or `"max"` (`"none"` returns `400`).
  - **Omit `max_output_tokens`** (or set >= 48,000 on `max`) because reasoning tokens share the output allowance.
  - On Responses API, never read `output[0]` (reasoning item comes first) — extract `output_text` from `type == "message"` items or `response.output_text.delta` SSE events.
- **Rate Limits (Start tier):** Max 10 concurrent Savant requests and **5M concurrent input tokens** — never fire two 3M-token Savant requests simultaneously! Honor `429` / `503` / `529` `Retry-After` headers with jitter.

## Public Repo Hygiene

- Never commit `.env`, API keys, or private/unconsented data.
- Keep `README.md` clear on how **SubQ Savant 1.4** enables whole-dataset Mega-ICL in ways chunked retrieval / short-context models cannot match, with reproducible commands and saved live run artifacts.
