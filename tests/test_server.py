import httpx

from deslopifier import server
from deslopifier.config import Settings


async def test_tool_is_registered():
    tools = await server.mcp.list_tools()
    names = [t.name for t in tools]
    assert "deslopify" in names
    tool = next(t for t in tools if t.name == "deslopify")
    assert "text" in tool.input_schema["properties"]


async def test_deslopify_tool_end_to_end(monkeypatch):
    monkeypatch.setenv("DESLOPIFY_MODEL", "fake-model")
    monkeypatch.setenv("DESLOPIFY_MAX_ROUNDS", "2")
    real_init = server.OllamaClient.__init__

    paths = []

    def handler(r):
        paths.append(r.url.path)
        if r.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        return httpx.Response(200, json={"message": {"content": "Some text from a person."}})

    def init(self, model, host, timeout_s, embed_model=None, think=False):
        real_init(self, model, host, timeout_s, transport=httpx.MockTransport(handler),
                  embed_model=embed_model, think=think)

    monkeypatch.setattr(server.OllamaClient, "__init__", init)
    out = await server.deslopify("Some text that a bot wrote.", rounds=5)
    assert out["text"] == "Some text from a person."
    assert out["rounds"] == 2  # clamped to DESLOPIFY_MAX_ROUNDS
    assert out["model"] == "fake-model"
    assert "/api/embed" in paths
    assert [p["filter"] for p in out["passes"][:5]] == ["rules", "recompose", "targeted", "rhythm", "rules"]


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://box:1234/")
    monkeypatch.setenv("DESLOPIFY_MODEL", "qwen")
    s = Settings.from_env()
    assert s.ollama_host == "http://box:1234"
    assert s.model == "qwen"


async def test_unreachable_ollama_reports_reason(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="ollama serve"):
        await server.deslopify("Some AI text.")


async def test_detector_loop_through_tool(monkeypatch):
    from deslopifier.detectors import DetectorScore

    monkeypatch.setenv("DESLOPIFY_DETECTORS", "zerogpt")
    monkeypatch.setenv("DESLOPIFY_EMBED_MODEL", "")
    monkeypatch.setenv("DESLOPIFY_MAX_ROUNDS", "4")
    replies = iter(["A person wrote this one, I think.", "A person wrote this, honestly.",
                    "Some person wrote this, honestly.", "Some person wrote this one."] * 4)
    real_init = server.OllamaClient.__init__

    def init(self, model, host, timeout_s, embed_model=None, think=False):
        handler = lambda r: httpx.Response(200, json={"message": {"content": next(replies)}})
        real_init(self, model, host, timeout_s, transport=httpx.MockTransport(handler),
                  embed_model=embed_model, think=think)

    class Fake:
        name = "zerogpt"
        calls = 0

        async def score(self, text):
            Fake.calls += 1
            return DetectorScore("zerogpt", 0.9 if Fake.calls < 3 else 0.05)

    monkeypatch.setattr(server.OllamaClient, "__init__", init)
    monkeypatch.setattr(server, "build_detectors", lambda s: [Fake()])
    out = await server.deslopify("Some text that a bot wrote, clearly.")
    assert out["passed"] is True
    assert out["rounds"] == 2  # input scored, round 1 failed, round 2 passed
    assert len(out["scores"]) == 3
