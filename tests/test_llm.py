import json

import httpx
import pytest

from deslopifier.llm import OllamaClient, OllamaError


def make_client(handler):
    return OllamaClient("test-model", "http://ollama.test", transport=httpx.MockTransport(handler))


async def test_complete_sends_chat_request():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " out \n"}})

    client = make_client(handler)
    assert await client.complete("sys", "in", temperature=0.5) == "out"
    assert seen["model"] == "test-model"
    assert seen["stream"] is False
    assert seen["messages"][0] == {"role": "system", "content": "sys"}
    assert seen["options"]["temperature"] == 0.5
    await client.aclose()


async def test_missing_model_gives_pull_hint():
    client = make_client(lambda r: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(OllamaError, match="ollama pull test-model"):
        await client.complete("s", "p")


async def test_unreachable_server_gives_hint():
    def handler(request):
        raise httpx.ConnectError("refused")

    client = make_client(handler)
    with pytest.raises(OllamaError, match="ollama serve"):
        await client.complete("s", "p")
