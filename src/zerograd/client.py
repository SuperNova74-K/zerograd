"""SubQ Savant 1.4 streaming client with prefix caching, 429 retry, and cost accounting."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

SUBQ_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"

# SubQ Savant 1.4 flat list pricing (USD per 1M tokens)
PRICE_INPUT_PER_M = 0.10
PRICE_CACHED_INPUT_PER_M = 0.01
PRICE_OUTPUT_PER_M = 0.50


@dataclass
class CallUsage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.input_tokens

    @property
    def list_cost_usd(self) -> float:
        return (
            (self.uncached_input_tokens / 1_000_000) * PRICE_INPUT_PER_M
            + (self.cached_tokens / 1_000_000) * PRICE_CACHED_INPUT_PER_M
            + (self.output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M
        )

    @property
    def uncached_equivalent_cost_usd(self) -> float:
        return (
            (self.input_tokens / 1_000_000) * PRICE_INPUT_PER_M
            + (self.output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_hit_pct": round(100.0 * self.cache_hit_rate, 2),
            "list_cost_usd": round(self.list_cost_usd, 6),
            "uncached_equivalent_cost_usd": round(self.uncached_equivalent_cost_usd, 6),
        }


@dataclass
class SavantResponse:
    text: str
    ttft_s: float
    elapsed_s: float
    usage: CallUsage = field(default_factory=CallUsage)
    model: str = DEFAULT_MODEL
    cache_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ttft_s": round(self.ttft_s, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "model": self.model,
            "cache_key": self.cache_key,
            "usage": self.usage.to_dict(),
        }


def load_api_key() -> str:
    """Resolve SUBQ_API_KEY from environment or nearest .env file."""
    if not os.environ.get("SUBQ_API_KEY"):
        cwd = Path.cwd()
        for candidate in (cwd / ".env", cwd.parent / ".env", Path(__file__).resolve().parents[3] / ".env"):
            if candidate.exists():
                load_dotenv(candidate)
                if os.environ.get("SUBQ_API_KEY"):
                    break
    api_key = os.environ.get("SUBQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SUBQ_API_KEY is not set. Export SUBQ_API_KEY or place it in a local .env file."
        )
    return api_key


class SavantClient:
    """Thin, reliable SubQ Savant 1.4 streaming client enforcing all API guardrails."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = SUBQ_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 420.0,
    ) -> None:
        resolved_key = api_key or load_api_key()
        self.model = model
        self.base_url = base_url
        self._client = OpenAI(base_url=base_url, api_key=resolved_key, timeout=timeout_s)

    def complete(
        self,
        *,
        instructions: str,
        user_input: str,
        effort: str = "low",
        prompt_cache_key: str | None = None,
        max_retries: int = 5,
    ) -> SavantResponse:
        """Stream a SubQ Savant 1.4 Responses API call.

        Enforces verified Savant guardrails:
        - Always streams (`stream=True`) to avoid upstream idle disconnects on large contexts.
        - Omits `temperature` (fixed at 1) and `max_output_tokens` (reasoning shares budget).
        - Validates `effort` in {'low', 'high', 'max'}.
        - Honors 429/503/529 Retry-After headers with jitter.
        """
        if effort not in ("low", "high", "max"):
            raise ValueError(f"Invalid reasoning effort {effort!r}; must be 'low', 'high', or 'max'")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": user_input,
            "reasoning": {"effort": effort},
            "stream": True,
        }
        if prompt_cache_key:
            kwargs["prompt_cache_key"] = prompt_cache_key

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            ttft: float | None = None
            chunks: list[str] = []
            usage = CallUsage()
            try:
                stream = self._client.responses.create(**kwargs)
                for event in stream:
                    etype = getattr(event, "type", "")
                    if etype == "response.output_text.delta":
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks.append(getattr(event, "delta", ""))
                    elif etype == "response.completed":
                        resp = getattr(event, "response", None)
                        raw_usage = getattr(resp, "usage", None) if resp else None
                        if raw_usage is not None:
                            in_det = getattr(raw_usage, "input_tokens_details", None)
                            out_det = getattr(raw_usage, "output_tokens_details", None)
                            usage = CallUsage(
                                input_tokens=int(getattr(raw_usage, "input_tokens", 0) or 0),
                                cached_tokens=int(getattr(in_det, "cached_tokens", 0) or 0) if in_det else 0,
                                output_tokens=int(getattr(raw_usage, "output_tokens", 0) or 0),
                                reasoning_tokens=int(getattr(out_det, "reasoning_tokens", 0) or 0) if out_det else 0,
                            )
                elapsed = time.perf_counter() - t0
                return SavantResponse(
                    text="".join(chunks),
                    ttft_s=ttft if ttft is not None else elapsed,
                    elapsed_s=elapsed,
                    usage=usage,
                    model=self.model,
                    cache_key=prompt_cache_key,
                )
            except APIStatusError as exc:
                last_err = exc
                if exc.status_code in (429, 503, 529) and attempt < max_retries - 1:
                    delay = min(30.0, 2.5 * (2**attempt))
                    if exc.response is not None and "retry-after" in exc.response.headers:
                        try:
                            delay = float(exc.response.headers["retry-after"])
                        except ValueError:
                            pass
                    time.sleep(delay + random.uniform(0.25, 1.25))
                    continue
                raise
            except Exception as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)) + random.uniform(0.1, 0.7))
                    continue
                raise
        raise RuntimeError(f"Savant API request failed after {max_retries} attempts: {last_err}")
