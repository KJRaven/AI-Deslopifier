"""Filters: each takes text and returns rewritten text.

- RulesFilter (rules.py): deterministic removal of common AI tells.
- LLMRewriteFilter: a local model rewrites the text in plain, casual prose.
- RhythmFilter: a local model varies sentence length and structure.

Model filters set `uses_model = True`, which tells the pipeline to run its
meaning check on their output.
"""

from __future__ import annotations

import re
from typing import Protocol

from .llm import LLM
from .rules import RulesFilter
from .text_stats import burstiness

__all__ = ["Filter", "LLMRewriteFilter", "RhythmFilter", "RulesFilter"]


class Filter(Protocol):
    name: str
    uses_model: bool

    async def apply(self, text: str) -> str: ...


_COMMON_RULES = (
    "Keep every fact, name, number, date and claim. Do not add new information. "
    "Keep the same language, the same point of view and roughly the same length. "
    "Keep paragraph breaks. Do not use em dashes, semicolons, bullet points, headings "
    "or bold text unless the original has them. Output only the rewritten text, with "
    "no preamble, notes or quotation marks."
)

REWRITE_SYSTEM = (
    "You rewrite text so it reads like a real person wrote it, not an AI. People "
    "write plainly: common words, contractions, the occasional informal phrase, and "
    "they get to the point without summarizing what they just said. Avoid stock AI "
    "phrases such as 'delve', 'tapestry', 'it's important to note', 'in today's world', "
    "'furthermore', 'moreover' and 'in conclusion'. Avoid lists of exactly three "
    "adjectives or examples. " + _COMMON_RULES
)

RHYTHM_SYSTEM = (
    "You edit text to vary its rhythm the way human writing naturally does. Mix very "
    "short sentences (two to six words) with longer ones. Start sentences in different "
    "ways, not with the subject every time. Merge some sentences and split others. "
    "Paragraphs should not all be the same length. Change wording only as much as the "
    "rhythm needs. " + _COMMON_RULES
)


class LLMRewriteFilter:
    name = "llm_rewrite"
    uses_model = True

    def __init__(self, llm: LLM, temperature: float = 0.9) -> None:
        self.llm = llm
        self.temperature = temperature

    async def apply(self, text: str) -> str:
        out = await self.llm.complete(REWRITE_SYSTEM, text, temperature=self.temperature)
        return _strip_preamble(out)


class RhythmFilter:
    """Varies sentence length. Skips the model call when rhythm is already varied."""

    name = "rhythm"
    uses_model = True

    def __init__(self, llm: LLM, temperature: float = 1.0, target: float = 0.55) -> None:
        self.llm = llm
        self.temperature = temperature
        self.target = target

    async def apply(self, text: str) -> str:
        if burstiness(text) >= self.target:
            return text
        out = await self.llm.complete(RHYTHM_SYSTEM, text, temperature=self.temperature)
        return _strip_preamble(out)


_PREAMBLE = re.compile(
    r"^(?:sure[!,.]?\s*)?(?:here(?:'s| is) (?:the |a |your )?(?:rewritten|revised|edited|updated)[^\n]*:\s*\n+)",
    re.IGNORECASE,
)


def _strip_preamble(text: str) -> str:
    """Local models sometimes add 'Here is the rewritten text:' despite instructions."""
    text = _PREAMBLE.sub("", text.strip()).strip()
    if len(text) > 1 and text[0] == text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return text
