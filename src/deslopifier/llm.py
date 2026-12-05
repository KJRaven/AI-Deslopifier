"""Minimal async client for a local Ollama server."""

from __future__ import annotations

from typing import Protocol

import httpx


class LLM(Protocol):
    async def complete(self, system: str, prompt: str, *, temperature: float = 0.8) -> str: ...


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    """Talks to Ollama's /api/chat and /api/embed endpoints (non-streaming)."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        embed_model: str | None = None,
    ) -> None:
        self.model = model
        self.embed_model = embed_model
        self._client = httpx.AsyncClient(base_url=host, timeout=timeout_s, transport=transport)

    async def _post(self, path: str, payload: dict, model: str) -> dict:
        try:
            resp = await self._client.post(path, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self._client.base_url}. Is `ollama serve` running?"
            ) from exc
        if resp.status_code == 404:
            raise OllamaError(f"Ollama does not have model {model!r}. Run `ollama pull {model}`.")
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama returned {resp.status_code}: {resp.text[:500]}")
        return resp.json()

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
        data = await self._post("/api/chat", payload, self.model)
        return data["message"]["content"].strip()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.embed_model:
            raise OllamaError("No embedding model configured (DESLOPIFY_EMBED_MODEL).")
        data = await self._post(
            "/api/embed", {"model": self.embed_model, "input": texts}, self.embed_model
        )
        return data["embeddings"]

    async def aclose(self) -> None:
        await self._client.aclose()
