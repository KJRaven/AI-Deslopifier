"""MCP server exposing the `deslopify` tool to agents such as Claude Code."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .config import Settings
from .detectors.web import Browser, DetectorError, build_web_detectors
from .filters import RecomposeFilter, RhythmFilter, RulesFilter, TargetedFilter
from .llm import OllamaClient, OllamaError
from .meaning import MeaningCheck
from .paraphrase import ParaphraseFilter
from .restructure import ExtractFilter, RestructureFilter
from .style import StyleFilter, load_examples
from .pipeline import Pipeline

mcp = MCPServer(
    name="deslopifier",
    instructions=(
        "Use the deslopify tool on AI-written text before it is sent to people. "
        "Pass the full text; the tool returns a rewritten version and whether it "
        "passed the AI detectors."
    ),
)

# One browser for the life of the server, so each check doesn't relaunch it.
_browser: Browser | None = None


def get_browser(settings: Settings) -> Browser:
    global _browser
    if _browser is None:
        _browser = Browser(
            headless=settings.headless,
            executable_path=settings.browser_path,
            channel=settings.browser_channel,
        )
    return _browser


def build_detectors(settings: Settings) -> list:
    return build_web_detectors(list(settings.detectors), get_browser(settings))


RESTRUCTURING_ENGINES = ("restructure", "extract")


def build_pipeline(
    llm: OllamaClient, settings: Settings, rounds: int = 1, detectors: list | None = None
) -> Pipeline:
    # Rules first to remove obvious tells, then the model passes, then rules again
    # because models tend to put some tells right back.
    if settings.engine == "llm":
        # Round 1 rebuilds the text from notes; later rounds rewrite only what the
        # detectors flagged (or rebuild again if no detector reports flags).
        filters = [RulesFilter(), RecomposeFilter(llm), TargetedFilter(llm), RhythmFilter(llm),
                   RulesFilter()]
    elif settings.engine == "hybrid":
        filters = [RulesFilter(), RecomposeFilter(llm), ParaphraseFilter(intensity=settings.intensity)]
    elif settings.engine == "style":
        # Rewrite anchored on real human examples, keep the least predictable of
        # several candidates, then a light rule-based pass for lexical variety.
        filters = [RulesFilter(),
                   StyleFilter(llm, load_examples(settings.style_examples),
                               candidates=settings.candidates),
                   ParaphraseFilter(intensity=0.5)]
    elif settings.engine == "rules":
        # No language model: phrase tables, restructuring and register changes,
        # working hardest on whatever the detector flagged last round.
        filters = [ParaphraseFilter(intensity=settings.intensity)]
    elif settings.engine == "restructure":
        # Says less on purpose: the main point and the strongest specifics, written
        # fresh as a short message, then a light rule-based pass.
        filters = [RulesFilter(),
                   RestructureFilter(llm, load_examples(settings.style_examples),
                                     candidates=settings.candidates),
                   ParaphraseFilter(intensity=0.5)]
    elif settings.engine == "extract":
        # Says less on purpose, no model: keep the sentences that carry the point.
        # Each round is a fresh paraphrase of the same cut-down text (see ParaphraseFilter).
        filters = [ExtractFilter(), ParaphraseFilter(intensity=settings.intensity, fresh=True)]
    else:
        raise ValueError(f"Unknown DESLOPIFY_ENGINE {settings.engine!r} "
                         "(rules, extract, restructure, style, llm or hybrid)")
    if settings.engine in RESTRUCTURING_ENGINES:
        # Dropping weaker points is the goal here, so only guard against losing the
        # topic altogether: big length changes are fine, most facts must survive.
        check = MeaningCheck(
            embedder=llm if settings.embed_model else None,
            min_similarity=min(settings.min_similarity, 0.7),
            min_name_recall=0.5, min_number_recall=0.5, max_length_change=None,
        )
    else:
        check = MeaningCheck(
            embedder=llm if settings.embed_model else None,
            min_similarity=settings.min_similarity,
        )
    return Pipeline(
        filters, rounds=rounds, meaning_check=check,
        detectors=detectors, threshold=settings.threshold,
    )


async def run_deslopify(
    text: str, settings: Settings, rounds: int | None, check_detectors: bool,
    include_history: bool = False,
) -> dict:
    detectors = build_detectors(settings) if check_detectors and settings.detectors else []
    if rounds is None:
        # With detectors, keep going until they pass; without, one round.
        rounds = settings.max_rounds if detectors else 1
    rounds = max(1, min(rounds, settings.max_rounds))
    llm = OllamaClient(
        settings.model, settings.ollama_host, settings.timeout_s,
        embed_model=settings.embed_model, think=settings.think,
    )
    try:
        result = await build_pipeline(llm, settings, rounds, detectors).run(text)
    finally:
        await llm.aclose()
    out = result.to_dict(include_history)
    out["model"] = settings.model
    out["threshold"] = settings.threshold
    return out


@mcp.tool()
async def deslopify(text: str, rounds: int | None = None, check_detectors: bool = True) -> dict:
    """Rewrite AI-generated text so it reads as human-written.

    With detectors on (the default), the text is rewritten round after round until
    ZeroGPT and GPTZero both score it as human, or the round limit is hit. The
    result says whether it passed and gives each round's scores. Checks open the
    detector websites in a browser, so each round takes a minute or so.

    Args:
        text: The text to rewrite (up to about 1,500 words).
        rounds: Most rounds to run (default: DESLOPIFY_MAX_ROUNDS with detectors, else 1).
        check_detectors: Set false to skip the website checks and just rewrite.
    """
    try:
        return await run_deslopify(text, Settings.from_env(), rounds, check_detectors)
    except (OllamaError, DetectorError, ValueError) as exc:
        # Anticipated failures: let the calling agent see the reason and the fix.
        raise ToolError(str(exc)) from exc


@mcp.tool()
async def check_ai_score(text: str) -> dict:
    """Score text on the configured AI detectors (ZeroGPT, GPTZero) without changing it."""
    settings = Settings.from_env()
    try:
        scores = [await d.score(text) for d in build_detectors(settings)]
    except (DetectorError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    return {
        "passed": all(s.ai_probability < settings.threshold for s in scores),
        "threshold": settings.threshold,
        "scores": [s.__dict__ for s in scores],
    }


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
