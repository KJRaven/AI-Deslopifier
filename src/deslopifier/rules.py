"""A deterministic filter that strips common AI-writing tells.

No model involved: fast, predictable, and applied before and after the
model passes (models tend to put some of these right back).
"""

from __future__ import annotations

import re

# Phrases that add nothing. Removed outright (with a following comma, if any).
_FILLER = [
    r"it(?:'s| is) (?:important|worth|crucial|essential) (?:to note|noting|to remember|to mention) that",
    r"it should be noted that",
    r"in today's (?:fast-paced|ever-changing|digital|modern) (?:world|landscape|age|era)",
    r"in the (?:ever-evolving|ever-changing|rapidly evolving) (?:world|landscape|realm) of",
    r"at the end of the day",
    r"when it comes to",
    r"needless to say",
    r"without further ado",
    r"(?:let's|let us) dive in(?:to it)?",
]

# Word or phrase swaps: AI favourite -> plainer choice.
_SWAPS: list[tuple[str, str]] = [
    (r"delve(?:s|d)? into", "look at"),
    (r"delving into", "looking at"),
    (r"dive deep into", "look at"),
    (r"a testament to", "proof of"),
    (r"(?:a )?rich tapestry of", "a mix of"),
    (r"tapestry", "mix"),
    (r"navigate the complexities of", "deal with"),
    (r"navigat(?:e|ing) the (?:landscape|world|realm) of", "dealing with"),
    (r"in the realm of", "in"),
    (r"plays a (?:crucial|pivotal|vital|key|significant) role in", "matters for"),
    (r"(?:utilize|leverage)", "use"),
    (r"(?:utilizes|leverages)", "uses"),
    (r"(?:utilized|leveraged)", "used"),
    (r"(?:utilizing|leveraging)", "using"),
    (r"facilitate", "help"),
    (r"in order to", "to"),
    (r"a myriad of", "lots of"),
    (r"a plethora of", "plenty of"),
    (r"embark on", "start"),
    (r"foster", "build"),
    (r"(?:seamless|seamlessly)", "smooth"),
    (r"(?:robust)", "solid"),
    (r"(?:pivotal|paramount)", "key"),
    (r"(?:meticulous|meticulously)", "careful"),
    (r"(?:commendable)", "good"),
    (r"(?:showcase|showcases)", "show"),
    (r"(?:underscores?)", "shows"),
    (r"bustling", "busy"),
    (r"vibrant", "lively"),
    (r"game[- ]changer", "big deal"),
    (r"cutting[- ]edge", "new"),
    (r"i hope this (?:email|message) finds you well\.?", ""),
]


# Stock sentence openers. Only touched at the start of a sentence, since
# "however" or "overall" mid-sentence is often fine.
_STARTERS: list[tuple[str, str]] = [
    (r"in conclusion|in summary|to sum up|overall|ultimately|all in all", ""),
    (r"furthermore|moreover|additionally", "Also,"),
    (r"however|nevertheless|nonetheless", "But"),
    (r"consequently|thus|hence|therefore", "So"),
]
_STARTER_RES = [
    (re.compile(r"(^|[.!?][\"')]*\s+|\n\s*)(?:" + pat + r"),\s*", re.IGNORECASE), repl)
    for pat, repl in _STARTERS
]


def _match_case(src: str, repl: str) -> str:
    if not repl:
        return repl
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


_FILLER_RE = re.compile(r"\b(?:" + "|".join(_FILLER) + r")\b,?\s*", re.IGNORECASE)
_SWAP_RES = [(re.compile(r"\b" + pat + r"(?!\w)", re.IGNORECASE), repl) for pat, repl in _SWAPS]


def _fix_sentence_starts(text: str) -> str:
    # After removing a lead-in phrase, re-capitalize the sentence start.
    def cap(m: re.Match) -> str:
        return m.group(1) + m.group(2).upper()

    text = re.sub(r"(^|[.!?]\s+|\n\s*)([a-z])", cap, text)
    return text


def strip_tells(text: str) -> str:
    out = text
    # Em and en dashes used as punctuation are the best-known tell. Spaced or
    # unspaced between words -> comma. Number ranges (3–5) -> hyphen.
    out = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1-\2", out)
    out = re.sub(r"\s*[—–]\s*", ", ", out)
    out = re.sub(r"\s+--\s+", ", ", out)
    # Curly quotes and ellipsis characters -> plain ASCII, like a keyboard types.
    out = out.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "…": "..."}))
    out = _FILLER_RE.sub("", out)
    for rx, repl in _STARTER_RES:
        out = rx.sub(lambda m, r=repl: m.group(1) + (r + " " if r else ""), out)
    for rx, repl in _SWAP_RES:
        out = rx.sub(lambda m, r=repl: _match_case(m.group(0), r), out)
    # Markdown emphasis and headings rarely appear in a human email.
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"(?m)^#{1,6}\s+", "", out)
    # Tidy up spacing and punctuation left behind by removals.
    out = re.sub(r"[ \t]+([,.;:!?])", r"\1", out)
    out = re.sub(r",\s*,", ",", out)
    out = re.sub(r",([.!?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"(?m)^[ \t]+|[ \t]+$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = _fix_sentence_starts(out)
    return out.strip()


class RulesFilter:
    name = "rules"
    uses_model = False

    async def apply(self, text: str) -> str:
        return strip_tells(text)
