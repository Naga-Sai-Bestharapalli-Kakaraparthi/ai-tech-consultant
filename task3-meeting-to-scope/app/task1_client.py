"""HTTP-only client for Task 1 (Knowledge Brain on :8001).

Task 3 uses this to verify whether a requested feature/setting already
exists in the product knowledge base before estimating custom code.
"""

from __future__ import annotations

from typing import Any

import httpx


class HttpTask1Client:
    """Strictly HTTP client communicating with Task 1."""

    def __init__(self, base_url: str, timeout_seconds: float = 25.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def health(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as client:
                resp = await client.get(f"{self.base_url}/health")
            if resp.status_code == 200:
                return {"reachable": True, "detail": resp.json()}
            return {"reachable": False, "detail": f"HTTP {resp.status_code}"}
        except Exception as exc:
            return {"reachable": False, "detail": str(exc)}

    async def ask(
        self, question: str, model_override: str | None = None
    ) -> dict[str, Any]:
        """Ask Task 1 over HTTP whether a feature/setting exists."""
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds)
            ) as client:
                resp = await client.post(
                    f"{self.base_url}/ask",
                    json={"question": question, "model": model_override},
                )
            if resp.status_code == 200:
                return resp.json()
            return self._fallback(question, f"Task 1 HTTP {resp.status_code}")
        except Exception as exc:
            return self._fallback(question, f"Task 1 unreachable: {exc}")

    @staticmethod
    def _fallback(question: str, reason: str) -> dict[str, Any]:
        return {
            "question": question,
            "answer": "",
            "sources": [],
            "confidence": 0.0,
            "needs_human": True,
            "human_task_id": None,
            "reason": reason,
            "model_used": "none",
            "latency_ms": 0.0,
            "estimated_cost_usd": 0.0,
        }
