"""Filters: each takes text and returns rewritten text.

Step 1 ships one basic LLM rewrite filter. The rules-based filter, rhythm
filter and meaning check arrive in step 2.
"""

from __future__ import annotations

import re
from typing import Protocol

from .llm import LLM


class Filter(Protocol):
    name: str

    async def apply(self, text: str) -> str: ...


REWRITE_SYSTEM = (
    "You are an editor who rewrites text so it reads like a person wrote it quickly "
    "and naturally. Keep every fact, name, number and the overall meaning. Keep the "
    "same language and roughly the same length. Output only the rewritten text, with "
    "no preamble, notes or quotation marks."
)


class LLMRewriteFilter:
    name = "llm_rewrite"

    def __init__(self, llm: LLM, temperature: float = 0.9) -> None:
        self.llm = llm
        self.temperature = temperature

    async def apply(self, text: str) -> str:
        out = await self.llm.complete(REWRITE_SYSTEM, text, temperature=self.temperature)
        return _strip_preamble(out)


_PREAMBLE = re.compile(r"^(here('s| is) (the |a )?(rewritten|revised)[^\n]*:\s*\n+)", re.IGNORECASE)


def _strip_preamble(text: str) -> str:
    """Local models sometimes add 'Here is the rewritten text:' despite instructions."""
    return _PREAMBLE.sub("", text.strip()).strip()
