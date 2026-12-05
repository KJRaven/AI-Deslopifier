"""MCP server exposing the `deslopify` tool to agents such as Claude Code."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .config import Settings
from .filters import LLMRewriteFilter, RhythmFilter, RulesFilter
from .llm import OllamaClient, OllamaError
from .meaning import MeaningCheck
from .pipeline import Pipeline

mcp = MCPServer(
    name="deslopifier",
    instructions=(
        "Use the deslopify tool on AI-written text before it is sent to people. "
        "Pass the full text; the tool returns a rewritten version."
    ),
)


def build_pipeline(llm: OllamaClient, settings: Settings, rounds: int = 1) -> Pipeline:
    # Rules first to remove obvious tells, then the model passes, then rules again
    # because models tend to put some tells right back.
    filters = [RulesFilter(), LLMRewriteFilter(llm), RhythmFilter(llm), RulesFilter()]
    check = MeaningCheck(
        embedder=llm if settings.embed_model else None,
        min_similarity=settings.min_similarity,
    )
    return Pipeline(filters, rounds=rounds, meaning_check=check)


@mcp.tool()
async def deslopify(text: str, rounds: int = 1) -> dict:
    """Rewrite AI-generated text so it reads as human-written.

    Args:
        text: The text to rewrite (up to a few thousand words).
        rounds: How many times to run the filter chain (1 to DESLOPIFY_MAX_ROUNDS).
    """
    settings = Settings.from_env()
    rounds = max(1, min(rounds, settings.max_rounds))
    llm = OllamaClient(
        settings.model, settings.ollama_host, settings.timeout_s, embed_model=settings.embed_model
    )
    try:
        result = await build_pipeline(llm, settings, rounds).run(text)
    except (OllamaError, ValueError) as exc:
        # Anticipated failures: let the calling agent see the reason and the fix.
        raise ToolError(str(exc)) from exc
    finally:
        await llm.aclose()
    out = result.to_dict()
    out["model"] = settings.model
    return out


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
