"""Async LLM client for Task 3 with polite pacing and exponential backoff.

Supports Gemini (primary free tier) plus optional Groq / OpenRouter for evals.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings

MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemma-4-31b-it": (0.0, 0.0),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class LLMResult:
    data: dict[str, Any]
    model_used: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float


class LLMError(RuntimeError):
    """Raised when an LLM request fails after retries or is unconfigured."""


class RateLimitedLLMClient:
    """Async LLM client with global pacing and exponential backoff."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pace_lock = asyncio.Lock()
        self._last_request_monotonic = 0.0

    async def _pace(self) -> None:
        min_delay = max(0.0, self.settings.llm_min_delay_seconds)
        if min_delay == 0:
            return
        async with self._pace_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_monotonic
            if elapsed < min_delay:
                await asyncio.sleep(min_delay - elapsed)
            self._last_request_monotonic = time.monotonic()

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        base = min(16.0, 1.0 * (2**attempt))
        return base + random.uniform(0.05, 0.35)

    @staticmethod
    def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        in_rate, out_rate = MODEL_RATES_PER_1M.get(model, (0.10, 0.40))
        return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 8)

    @staticmethod
    def _parse_json_text(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from LLM")
        return parsed

    async def _post_with_backoff(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        max_retries = max(0, self.settings.llm_max_retries)
        timeout = httpx.Timeout(self.settings.llm_timeout_seconds)

        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(max_retries + 1):
                await self._pace()
                try:
                    resp = await client.post(
                        url, headers=headers, json=payload, params=params
                    )
                except httpx.HTTPError as exc:
                    if attempt >= max_retries:
                        raise LLMError(f"Network error calling LLM: {exc}") from exc
                    await asyncio.sleep(self._backoff_seconds(attempt))
                    continue

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else self._backoff_seconds(attempt)
                    )
                    await asyncio.sleep(min(delay, 30.0))
                    continue

                raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")

        raise LLMError("LLM retries exhausted")

    def resolve_provider(self, model_override: str | None = None) -> tuple[str, str]:
        if model_override:
            lowered = model_override.lower()
            if "llama" in lowered or "mixtral" in lowered:
                if self.settings.groq_configured:
                    return "groq", model_override
                if self.settings.openrouter_configured:
                    return "openrouter", model_override
            if "/" in model_override and self.settings.openrouter_configured:
                return "openrouter", model_override
            if self.settings.gemini_configured:
                return "gemini", model_override
            raise LLMError(f"Requested model '{model_override}' has no configured API key.")

        if self.settings.gemini_configured:
            return "gemini", self.settings.gemini_model
        if self.settings.groq_configured:
            return "groq", self.settings.groq_model
        if self.settings.openrouter_configured:
            return "openrouter", self.settings.openrouter_model
        raise LLMError("No LLM API key configured in .env")

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
    ) -> LLMResult:
        provider, model = self.resolve_provider(model_override)
        started = time.perf_counter()

        if provider == "gemini":
            res = await self._call_gemini_json(model, system_prompt, user_prompt)
        else:
            url = (
                "https://api.groq.com/openai/v1/chat/completions"
                if provider == "groq"
                else "https://openrouter.ai/api/v1/chat/completions"
            )
            key = (
                self.settings.groq_api_key
                if provider == "groq"
                else self.settings.openrouter_api_key
            )
            res = await self._call_openai_compat_json(
                url=url,
                api_key=key,
                provider=provider,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

        res.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return res

    async def _call_gemini_json(
        self, model: str, system_prompt: str, user_prompt: str
    ) -> LLMResult:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        raw = await self._post_with_backoff(
            url,
            headers={"Content-Type": "application/json"},
            params={"key": self.settings.gemini_api_key},
            payload=payload,
        )
        candidates = raw.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned empty candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        try:
            data = self._parse_json_text(text)
        except Exception as exc:
            raise LLMError(f"Gemini returned invalid JSON: {text[:200]}") from exc

        usage = raw.get("usageMetadata", {})
        pt = int(usage.get("promptTokenCount", 0))
        ct = int(usage.get("candidatesTokenCount", 0))
        return LLMResult(
            data=data,
            model_used=model,
            provider="gemini",
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=self._estimate_cost(model, pt, ct),
            latency_ms=0.0,
        )

    async def _call_openai_compat_json(
        self,
        *,
        url: str,
        api_key: str,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResult:
        payload = {
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        raw = await self._post_with_backoff(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            payload=payload,
        )
        choices = raw.get("choices") or []
        if not choices:
            raise LLMError(f"{provider} returned empty choices")
        text = choices[0].get("message", {}).get("content", "")
        try:
            data = self._parse_json_text(text)
        except Exception as exc:
            raise LLMError(f"{provider} returned invalid JSON: {text[:200]}") from exc

        usage = raw.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        return LLMResult(
            data=data,
            model_used=model,
            provider=provider,
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=self._estimate_cost(model, pt, ct),
            latency_ms=0.0,
        )
