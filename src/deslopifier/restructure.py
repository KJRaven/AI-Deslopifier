"""Restructuring: say less, the way a person would.

Every meaning-preserving rewrite we tested kept the draft's tidy point-by-point
case (intro, reason one, reason two, reason three, summary, offer to help), and
ZeroGPT kept scoring it 100% AI. Real human messages scored 0%: they lead with
the one thing that matters, mention a reason or two in passing and stop.

So this module trades completeness for a human shape:
- `extract_core` (no model): keeps the sentences that carry the ask and the
  concrete specifics (numbers, names, dates, requests), drops generic support,
  and folds what is left into one or two plain paragraphs.
- `RestructureFilter` (local model): writes short notes on the main point and
  the strongest specifics, then writes a fresh short message from those notes,
  anchored on real human examples, keeping the least predictable candidate.

Both drop weaker points on purpose. Use them only when saying less is fine.
"""

from __future__ import annotations

import random
import re

from .filters import RoundContext, _strip_preamble
from .paraphrase import _is_boilerplate, _is_structural, inline_lists
from .rules import strip_tells
from .text_stats import numbers, proper_nouns, split_sentences

# Signs a sentence carries the point: an ask, a decision, a deadline, a question.
_ASK = re.compile(
    r"\?|\b(?:can|could|would) you\b|\bplease\b|\bI(?:'d| would) like\b|\bI'm (?:proposing|asking|"
    r"writing)\b|\bpropos|\bsuggest|\bneed(?:s|ed)? to\b|\bwe(?:'ll| will)\b|\bby (?:Monday|Tuesday|"
    r"Wednesday|Thursday|Friday|the end)\b|\bdeadline\b|\bdelay|\blate\b|\bmov(?:e|ing)\b|"
    r"\bstart(?:ed|ing)?\b|\bjoin", re.IGNORECASE)
# Signs a sentence is generic support that readers skim past.
_GENERIC = re.compile(
    r"\b(?:important|crucial|essential|vital|valuable|significant(?:ly)?|overall|ultimately|"
    r"ensure|enhance|foster|landscape|journey|invaluable|seamless|leverage|robust|"
    r"in today's|(?:several|many|numerous) (?:benefits|advantages)|plays? a (?:key|crucial|vital) role|it is worth|not only|whether you're|"
    r"I believe|I am confident|I'm confident|excited|thrilled|grateful|appreciate|"
    r"look(?:ing)? forward|hope|in conclusion|to sum up|in summary|all in all)\b",
    re.IGNORECASE)
# Sentences that only announce what comes next ("This would bring several benefits.").
# Once the list behind them is cut they say nothing, so they always go.
_ANNOUNCE = re.compile(
    r"(?:\b(?:several|many|numerous|a few|some|key|clear) (?:benefits|advantages|reasons|"
    r"factors|ways|tips|steps)\b[^.]{0,30}[.:]$|:$|^(?:Here are|Here's why|Let's (?:take a look|"
    r"explore|dive)))", re.IGNORECASE)
_NUMBER_OR_DATE = re.compile(r"\d|\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
                             r"January|February|March|April|May|June|July|August|September|"
                             r"October|November|December|Q[1-4])\b")


def _score(sentence: str, names: set[str], index: int, total: int) -> float:
    s = 0.0
    if _ASK.search(sentence):
        s += 2.0
    if _NUMBER_OR_DATE.search(sentence):
        s += 1.5
    s += 0.7 * sum(1 for n in names if n in sentence)
    s -= 1.2 * len(_GENERIC.findall(sentence))
    if index == 0:
        s += 1.0  # openers usually state the purpose
    if index == total - 1 and total > 3:
        s -= 0.5  # closers usually summarise or offer help
    words = len(sentence.split())
    if words > 35:
        s -= 0.5
    return s


def extract_core(text: str, keep_ratio: float = 0.4, max_paragraphs: int = 2,
                 min_sentences: int = 2) -> str:
    """Keep the sentences that carry the point, fold them into short paragraphs.

    Structural lines (subject, greeting, sign-off, name) stay where they were.
    Headings and bullets are dropped or folded into prose.
    """
    text = strip_tells(inline_lists(text))
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    prose_idx = [i for i, l in enumerate(lines) if not _is_structural(l) and not _is_heading(l)]
    if not prose_idx:
        return text.strip()
    first, last = prose_idx[0], prose_idx[-1]
    # Subject and greeting from before the prose, sign-off and name from after it.
    # Structural lines in between are headings: dropped.
    head = [l for l in lines[:first] if _looks_like_header(l)]
    tail = [l for l in lines[last + 1:] if not l.startswith(("#", "-", "*", "•"))]
    body = [lines[i] for i in prose_idx]
    sentences = [s for s in split_sentences(" ".join(body))
                 if not _is_boilerplate(s) and not _ANNOUNCE.search(s)]
    if not sentences:
        return text.strip()
    names = proper_nouns(text)
    scored = [(_score(s, names, i, len(sentences)), i) for i, s in enumerate(sentences)]
    keep_n = max(min_sentences, round(len(sentences) * keep_ratio))
    keep = sorted(i for _, i in sorted(scored, key=lambda x: (-x[0], x[1]))[:keep_n])
    kept = [sentences[i] for i in keep]
    # Paragraphs: break once, roughly in the middle, if there is enough text.
    paras: list[str]
    if max_paragraphs >= 2 and len(kept) >= 4:
        mid = (len(kept) + 1) // 2
        paras = [" ".join(kept[:mid]), " ".join(kept[mid:])]
    else:
        paras = [" ".join(kept)]
    parts = ["\n\n".join(head)] if head else []
    parts += paras
    if tail:
        parts.append("\n".join(tail))
    return "\n\n".join(p for p in parts if p.strip())


def _is_heading(line: str) -> bool:
    """Title-like lines ("The Advantages of Remote Work") that would otherwise be run
    into the prose: short and with no sentence-ending punctuation."""
    s = line.strip().strip("*_")
    return len(s.split()) <= 14 and not s.endswith((".", "!", "?", '"', "'", ")", ","))


def _looks_like_header(line: str) -> bool:
    return bool(re.match(r"^(Subject|Re|To|From|Cc):", line, re.IGNORECASE)
                or re.match(r"^(Hi|Hello|Hey|Dear|Good (?:morning|afternoon))\b", line,
                            re.IGNORECASE)
                or line.endswith(","))


class ExtractFilter:
    """Rule-based restructure (no model). Runs once; later rounds leave it alone."""

    name = "extract"
    uses_model = True  # run the meaning check on the output
    uses_context = True

    def __init__(self, keep_ratio: float = 0.4) -> None:
        self.keep_ratio = keep_ratio

    async def apply(self, text: str, ctx: RoundContext | None = None) -> str:
        if ctx is not None and ctx.round > 1:
            return text
        return extract_core(text, self.keep_ratio)


NOTES_SYSTEM = (
    "You help someone cut a long draft down to what matters. Read the DRAFT and write "
    "short notes, one per line:\n"
    "TYPE: what it is and who it's for (e.g. email to the team, blog post, cover letter)\n"
    "POINT: the one thing the writer most wants the reader to know or do\n"
    "FACT: up to {k} lines, the most concrete specifics that back the point (keep names, "
    "numbers, dates, requests and [placeholders] exactly as written)\n"
    "OPEN: the greeting or subject line, if any, exactly as written\n"
    "CLOSE: the sign-off and name, if any, exactly as written\n"
    "Leave out generic reasons, benefits lists, pleasantries and summaries. Don't add "
    "anything that isn't in the draft. Output only the notes."
)

COMPOSE_SYSTEM = (
    "Below are real messages written by ordinary people. They get to the point at "
    "once, mention a reason in passing instead of building a case, use plain and "
    "sometimes clumsy wording, and just stop when they're done.\n\n{examples}\n\n"
    "Write the piece described by the user's NOTES the way one of these people would "
    "dash it off: about {words} words, at most {paras} short paragraphs. Lead with the "
    "POINT. Work in the FACTS loosely, not one after another. No lists, headings or "
    "bold; no 'first/second/finally'; no closing summary; no 'I hope', 'feel free' or "
    "'let me know if you have any questions'. Put OPEN at the top and CLOSE at the end "
    "if the notes have them. Keep names, numbers, dates and [placeholders] exactly. "
    "Don't invent details. Output only the text."
)


class RestructureFilter:
    """Model-based restructure: notes on the main point, then a short fresh message.

    Each round starts again from the text it was first given, with new samples, so
    later rounds are fresh attempts rather than rewrites of rewrites.
    """

    name = "restructure"
    uses_model = True
    uses_context = True

    def __init__(self, llm, examples: list[str] | None = None, candidates: int = 3,
                 facts: int = 3, ratio: float = 0.4, temperature: float = 1.1,
                 min_p: float = 0.08, shots: int = 3, seed: int = 0) -> None:
        self.llm = llm
        self.examples = examples or []
        self.candidates = max(1, candidates)
        self.facts = facts
        self.ratio = ratio
        self.temperature = temperature
        self.min_p = min_p
        self.shots = shots
        self.rng = random.Random(seed)
        self._source: str | None = None
        self._notes: str | None = None
        self.last_choice: dict | None = None

    def _compose_system(self, words: int, paras: int) -> str:
        if self.examples:
            picks = self.rng.sample(self.examples, min(self.shots, len(self.examples)))
            block = "\n\n".join(f"EXAMPLE {i + 1}:\n{e}" for i, e in enumerate(picks))
        else:
            block = "(no examples available)"
        return COMPOSE_SYSTEM.format(examples=block, words=words, paras=paras)

    async def _chat(self, system: str, prompt: str, temperature: float, logprobs: bool):
        chat = getattr(self.llm, "chat", None)
        if chat is not None:
            return await chat(system, prompt, temperature=temperature,
                              min_p=self.min_p if logprobs else None, logprobs=logprobs)
        return await self.llm.complete(system, prompt, temperature=temperature), None

    async def apply(self, text: str, ctx: RoundContext | None = None) -> str:
        if self._source is None:
            self._source = text
        source = self._source
        if self._notes is None:
            notes, _ = await self._chat(NOTES_SYSTEM.format(k=self.facts), "DRAFT:\n" + source,
                                        0.3, False)
            self._notes = _strip_preamble(notes)
        n = len(source.split())
        words = max(50, min(350, round(n * self.ratio / 10) * 10))
        paras = 2 if n < 500 else 4
        # Numbers the notes kept must survive into the message.
        want = numbers(self._notes)
        scored: list[tuple[float, str]] = []
        for _ in range(self.candidates):
            out, lp = await self._chat(self._compose_system(words, paras),
                                       "NOTES:\n" + self._notes, self.temperature, True)
            out = _strip_preamble(out)
            if not out or not want <= numbers(out):
                continue
            scored.append((lp if lp is not None else 0.0, out))
        if not scored:
            return text
        scored.sort(key=lambda x: x[0])
        self.last_choice = {"candidates": len(scored), "chosen_logprob": scored[0][0],
                            "notes": self._notes}
        return scored[0][1]
