"""Filters: each takes text and returns rewritten text.

- RulesFilter (rules.py): deterministic removal of common AI tells.
- RecomposeFilter: the model boils the text down to notes, then writes it again
  from scratch in a person's voice. Light edits keep the AI structure, which is
  what detectors key on, so the first round rebuilds the text.
- TargetedFilter: rewrites only the paragraphs holding sentences a detector
  flagged last check (ZeroGPT highlights them).
- LLMRewriteFilter: a lighter whole-text rewrite in plain, casual prose.
- RhythmFilter: a local model varies sentence length and structure.

Model filters set `uses_model = True`, which tells the pipeline to run its
meaning check on their output. Filters with `uses_context = True` get a
RoundContext as a second argument.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .llm import LLM
from .rules import RulesFilter
from .text_stats import burstiness, split_sentences

__all__ = [
    "Filter", "LLMRewriteFilter", "RecomposeFilter", "RhythmFilter", "RoundContext",
    "RulesFilter", "TargetedFilter",
]


@dataclass
class RoundContext:
    round: int
    # Sentences detectors flagged on the last check, and whether any detector
    # reports flags at all (so "no flags" can mean "all clear" or "unknown").
    flagged: list[str] = field(default_factory=list)
    flags_available: bool = False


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


_BANNED_WORDS = (
    "enhance, foster, streamline, crucial, vital, pivotal, landscape, journey, valuable, "
    "meaningful, ensure, seamless, robust, innovative, leverage, delve, utilize, "
    "comprehensive, navigate, realm, tapestry, testament, embark, elevate, empower, "
    "thrilled, instrumental, invaluable, align, holistic, dynamic"
)

NOTES_SYSTEM = (
    "Turn the text into terse notes for someone who will rewrite it. First line: what "
    "kind of text it is (email, blog post, cover letter, report...), who it is for, and "
    "its purpose, and its stance: does it propose, ask, decide, inform or apologise? "
    "Then bullet points with every fact, name, number, date, deadline, "
    "request and opinion in it, in order. Copy any [bracketed placeholders] and any "
    "subject line or greeting/sign-off names exactly. No full sentences, no commentary."
)

COMPOSE_SYSTEM = (
    "You are a real person writing this yourself from your own notes, not an AI "
    "assistant. Write it the way an ordinary, competent person types when they're a bit "
    "busy. Rules:\n"
    "- Plain everyday words and contractions. Be specific and concrete, not abstract.\n"
    "- Sentence length all over the place: some very short, the odd fragment, the odd "
    "longer sentence strung together with 'and' or 'but'. Paragraphs of uneven length.\n"
    "- No signposting (First, Second, Additionally, Furthermore, In conclusion), no "
    "summary at the end, no bullet lists, no headings, no bold.\n"
    "- No stock pleasantries ('I hope this finds you well', 'Thanks for considering', "
    "'I look forward to hearing from you'). A short natural greeting and sign-off is fine.\n"
    f"- Never use these words: {_BANNED_WORDS}.\n"
    "- Sound a little informal and uneven. State opinions directly. Don't be overly "
    "polite, balanced or enthusiastic.\n"
    "- Keep the same stance: a proposal stays a proposal, a request stays a request, a "
    "suggestion is not turned into a decision. Don't invent experiences, anecdotes, "
    "complaints or details that are not in the notes.\n"
    "- Keep every fact, number, name, date and request from the notes. Keep [bracketed "
    "placeholders] and the subject line's meaning exactly. Don't invent facts.\n"
    "- Match the text type and roughly the requested length.\n"
    "Output only the finished text."
)

TARGET_SYSTEM = (
    "You fix paragraphs that sound machine-written. You get one paragraph from a longer "
    "text plus the sentences in it that an AI detector flagged. Rephrase the flagged "
    "sentences completely: different structure, plainer and more specific wording, "
    "contractions; merge or split them if that sounds more natural. Leave unflagged "
    "sentences mostly alone. Keep every fact, number, name and [placeholder], keep the "
    "writer's stance (don't turn a proposal into a decision) and don't add new details. "
    f"Never use these words: {_BANNED_WORDS}. No em dashes or semicolons. "
    "Output only the rewritten paragraph."
)


class RecomposeFilter:
    """Rebuilds the text from notes. Runs in round 1, and in later rounds only when
    no detector says which sentences are the problem."""

    name = "recompose"
    uses_model = True
    uses_context = True

    def __init__(self, llm: LLM, temperature: float = 1.05, top_p: float = 0.95) -> None:
        self.llm = llm
        self.temperature = temperature
        self.top_p = top_p

    async def apply(self, text: str, ctx: RoundContext | None = None) -> str:
        if ctx is not None and ctx.round > 1 and ctx.flags_available:
            return text
        notes = await self.llm.complete(NOTES_SYSTEM, text, temperature=0.2)
        words = len(text.split())
        paras = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
        prompt = (
            f"Write it now. About {words} words, around {paras} paragraphs or so.\n\n"
            f"Notes:\n{notes}"
        )
        out = await self.llm.complete(
            COMPOSE_SYSTEM, prompt, temperature=self.temperature, top_p=self.top_p
        )
        return _strip_preamble(out)


class TargetedFilter:
    """Rewrites only paragraphs that contain detector-flagged sentences."""

    name = "targeted"
    uses_model = True
    uses_context = True

    def __init__(self, llm: LLM, temperature: float = 1.0, top_p: float = 0.95) -> None:
        self.llm = llm
        self.temperature = temperature
        self.top_p = top_p

    async def apply(self, text: str, ctx: RoundContext | None = None) -> str:
        if ctx is None or not ctx.flagged:
            return text
        flagged = [_norm(f) for f in ctx.flagged]
        paras = re.split(r"(\n\s*\n)", text)  # keep separators
        out = []
        for chunk in paras:
            if not chunk.strip() or re.fullmatch(r"\n\s*\n", chunk):
                out.append(chunk)
                continue
            hits = [s for s in split_sentences(chunk) if any(_overlaps(s, f) for f in flagged)]
            if not hits:
                out.append(chunk)
                continue
            prompt = "Paragraph:\n" + chunk + "\n\nFlagged sentences:\n" + "\n".join(
                f"- {h}" for h in hits
            )
            new = _strip_preamble(await self.llm.complete(
                TARGET_SYSTEM, prompt, temperature=self.temperature, top_p=self.top_p
            ))
            out.append(new or chunk)
        return "".join(out)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _overlaps(sentence: str, flagged: str) -> bool:
    a = _norm(sentence)
    return bool(a) and (a in flagged or flagged in a)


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
