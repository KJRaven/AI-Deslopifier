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


async def test_embed_calls_embed_endpoint():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/embed"
        assert body == {"model": "emb", "input": ["a", "b"]}
        return httpx.Response(200, json={"embeddings": [[1.0], [2.0]]})

    client = OllamaClient("m", "http://ollama.test", transport=httpx.MockTransport(handler),
                          embed_model="emb")
    assert await client.embed(["a", "b"]) == [[1.0], [2.0]]


async def test_embed_without_model_errors():
    client = make_client(lambda r: httpx.Response(200))
    with pytest.raises(OllamaError, match="DESLOPIFY_EMBED_MODEL"):
        await client.embed(["a"])


async def test_think_false_sent_and_dropped_when_unsupported():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"m" does not support thinking'})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = make_client(handler)
    assert await client.complete("s", "p") == "ok"
    assert bodies[0]["think"] is False and "think" not in bodies[1]
    assert await client.complete("s", "p") == "ok"
    assert len(bodies) == 3  # remembered: no retry needed the second time
    assert "num_ctx" not in bodies[0]["options"] and "keep_alive" not in bodies[0]


async def test_thinking_block_stripped():
    client = make_client(lambda r: httpx.Response(
        200, json={"message": {"content": "<think>hmm let me see</think>\n\nFinal text."}}))
    assert await client.complete("s", "p") == "Final text."


async def test_chat_returns_mean_logprob_and_sends_min_p():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={
            "message": {"content": "hi there"},
            "logprobs": [{"token": "hi", "logprob": -1.0}, {"token": " there", "logprob": -3.0}],
        })

    client = make_client(handler)
    text, lp = await client.chat("s", "p", temperature=1.3, min_p=0.1, logprobs=True)
    assert text == "hi there" and lp == -2.0
    assert seen["logprobs"] is True and seen["options"]["min_p"] == 0.1
