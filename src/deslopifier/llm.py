"""Minimal async client for a local Ollama server."""

from __future__ import annotations

from typing import Protocol

import httpx


class LLM(Protocol):
    async def complete(
        self, system: str, prompt: str, *, temperature: float = 0.8, top_p: float | None = None
    ) -> str: ...


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaError(RuntimeError):
    pass


def _strip_thinking(text: str) -> str:
    """Drop a <think>...</think> block if a model puts its reasoning in the reply."""
    import re

    return re.sub(r"(?s)^\s*<think>.*?</think>\s*", "", text).strip()


class OllamaClient:
    """Talks to Ollama's /api/chat and /api/embed endpoints (non-streaming)."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        embed_model: str | None = None,
        think: bool | None = False,
    ) -> None:
        self.model = model
        self.embed_model = embed_model
        # Thinking models (Qwen 3.x, DeepSeek R1) are slower and gain nothing on a
        # rewrite, so ask them not to think. None leaves it to the model.
        self.think = think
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

    async def complete(
        self, system: str, prompt: str, *, temperature: float = 0.8, top_p: float | None = None
    ) -> str:
        text, _ = await self.chat(system, prompt, temperature=temperature, top_p=top_p)
        return text

    async def chat(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.8,
        top_p: float | None = None,
        min_p: float | None = None,
        logprobs: bool = False,
    ) -> tuple[str, float | None]:
        """Returns the reply and, with logprobs=True, the mean log-probability of
        its tokens: how predictable the model found its own text (closer to 0 is
        more predictable, which is what AI detectors look for)."""
        options: dict = {"temperature": temperature}
        if top_p is not None:
            options["top_p"] = top_p
        if min_p is not None:
            options["min_p"] = min_p
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": options,
        }
        if logprobs:
            payload["logprobs"] = True
        # num_ctx and keep_alive are left out on purpose, so the server's and
        # Modelfile's settings apply.
        if self.think is not None:
            payload["think"] = self.think
        try:
            data = await self._post("/api/chat", payload, self.model)
        except OllamaError as exc:
            if "think" in payload and "think" in str(exc).lower():
                # Model has no thinking switch; remember that and retry without it.
                self.think = None
                payload.pop("think")
                data = await self._post("/api/chat", payload, self.model)
            else:
                raise
        mean_lp = None
        lps = [t.get("logprob") for t in (data.get("logprobs") or []) if isinstance(t, dict)]
        lps = [x for x in lps if isinstance(x, (int, float))]
        if lps:
            mean_lp = sum(lps) / len(lps)
        return _strip_thinking(data["message"]["content"]), mean_lp

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.embed_model:
            raise OllamaError("No embedding model configured (DESLOPIFY_EMBED_MODEL).")
        data = await self._post(
            "/api/embed", {"model": self.embed_model, "input": texts}, self.embed_model
        )
        return data["embeddings"]

    async def aclose(self) -> None:
        await self._client.aclose()
