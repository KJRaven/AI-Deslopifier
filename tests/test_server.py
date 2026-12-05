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

    def init(self, model, host, timeout_s):
        handler = lambda r: httpx.Response(200, json={"message": {"content": "rewritten"}})
        real_init(self, model, host, timeout_s, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(server.OllamaClient, "__init__", init)
    out = await server.deslopify("Some AI text.", rounds=5)
    assert out["text"] == "rewritten"
    assert out["rounds"] == 2  # clamped to DESLOPIFY_MAX_ROUNDS
    assert out["model"] == "fake-model"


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
