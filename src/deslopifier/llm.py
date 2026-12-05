"""Minimal async client for a local Ollama server."""

from __future__ import annotations

from typing import Protocol

import httpx


class LLM(Protocol):
    async def complete(self, system: str, prompt: str, *, temperature: float = 0.8) -> str: ...


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    """Talks to Ollama's /api/chat endpoint (non-streaming)."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self._client = httpx.AsyncClient(base_url=host, timeout=timeout_s, transport=transport)

    async def complete(self, system: str, prompt: str, *, temperature: float = 0.8) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": temperature},
        }
        try:
            resp = await self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self._client.base_url}. Is `ollama serve` running?"
            ) from exc
        if resp.status_code == 404:
            raise OllamaError(
                f"Ollama does not have model {self.model!r}. Run `ollama pull {self.model}`."
            )
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama returned {resp.status_code}: {resp.text[:500]}")
        return resp.json()["message"]["content"].strip()

    async def aclose(self) -> None:
        await self._client.aclose()
