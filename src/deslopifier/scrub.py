"""Non-AI rewriting: deterministic, rule-based changes that make text read more
like quick human typing. No model involved, so it leaves no model fingerprint
of its own; it is meant to run after a model rewrite (or on its own).

Each transform is seeded, so the same input and seed give the same output.
"""

from __future__ import annotations

import random
import re

from .text_stats import split_sentences

_CONTRACTIONS = [
    ("do not", "don't"), ("does not", "doesn't"), ("did not", "didn't"),
    ("is not", "isn't"), ("are not", "aren't"), ("was not", "wasn't"),
    ("were not", "weren't"), ("have not", "haven't"), ("has not", "hasn't"),
    ("had not", "hadn't"), ("will not", "won't"), ("would not", "wouldn't"),
    ("should not", "shouldn't"), ("could not", "couldn't"), ("cannot", "can't"),
    ("can not", "can't"), ("I am", "I'm"), ("I have", "I've"), ("I will", "I'll"),
    ("I would", "I'd"), ("you are", "you're"), ("you will", "you'll"),
    ("you have", "you've"), ("we are", "we're"), ("we will", "we'll"),
    ("we have", "we've"), ("they are", "they're"), ("they will", "they'll"),
    ("it is", "it's"), ("that is", "that's"), ("there is", "there's"),
    ("what is", "what's"), ("let us", "let's"), ("it will", "it'll"),
]

# Formal word -> what people usually type. Kept to swaps that don't change meaning.
_CASUAL = [
    ("approximately", "about"), ("assist", "help"), ("assistance", "help"),
    ("purchase", "buy"), ("purchased", "bought"), ("require", "need"),
    ("requires", "needs"), ("required", "needed"), ("obtain", "get"),
    ("commence", "start"), ("regarding", "about"), ("additional", "more"),
    ("numerous", "lots of"), ("individuals", "people"), ("demonstrate", "show"),
    ("demonstrates", "shows"), ("sufficient", "enough"), ("prior to", "before"),
    ("particularly", "especially"), ("currently", "right now"),
    ("subsequently", "later"), ("in addition", "also"), ("therefore", "so"),
    ("however", "though"), ("nevertheless", "still"), ("receive", "get"),
    ("received", "got"), ("inquire", "ask"), ("inform", "tell"),
    ("informed", "told"), ("attempt", "try"), ("sufficiently", "enough"),
    ("frequently", "often"), ("immediately", "right away"), ("indicate", "show"),
    ("perhaps", "maybe"), ("provide", "give"), ("provided", "gave"),
    ("modify", "change"), ("possess", "have"), ("reside", "live"),
    ("beneficial", "useful"), ("ensure", "make sure"), ("opportunity", "chance"),
    ("a significant", "a big"), ("significantly", "a lot"),
]

_OXFORD = re.compile(r"(\b[\w'-]+(?: [\w'-]+){0,3}), ([\w'-]+(?: [\w'-]+){0,3}), (and|or) ")

_TYPO_KEYS = {
    "a": "s", "s": "a", "e": "r", "r": "e", "i": "o", "o": "i", "n": "m", "m": "n",
    "t": "y", "h": "g", "l": "k", "d": "s", "u": "y", "c": "v",
}


def _sub_words(
    text: str, pairs: list[tuple[str, str]], rng: random.Random, p: float, tail: str = ""
) -> str:
    for src, dst in pairs:
        rx = re.compile(r"\b" + re.escape(src) + r"\b" + tail, re.IGNORECASE)

        def swap(m: re.Match, dst=dst) -> str:
            if rng.random() > p:
                return m.group(0)
            out = dst
            if m.group(0)[0].isupper():
                out = out[0].upper() + out[1:]
            return out

        text = rx.sub(swap, text)
    return text


def contract(text: str, rng: random.Random, p: float = 0.9) -> str:
    # "(?! not)": never turn "we will not" into "we'll not".
    return _sub_words(text, _CONTRACTIONS, rng, p, tail=r"(?!\s+not\b)")


def casualize(text: str, rng: random.Random, p: float = 0.8) -> str:
    return _sub_words(text, _CASUAL, rng, p)


def drop_oxford_commas(text: str, rng: random.Random, p: float = 0.7) -> str:
    return _OXFORD.sub(lambda m: f"{m.group(1)}, {m.group(2)} {m.group(3)} "
                       if rng.random() < p else m.group(0), text)


def join_short_sentences(text: str, rng: random.Random, p: float = 0.3) -> str:
    """Merge some pairs of short neighbouring sentences with 'and' / 'but' / 'so'."""
    paras = re.split(r"(\n\s*\n)", text)
    out = []
    for para in paras:
        if not para.strip() or "\n" in para.strip():
            out.append(para)
            continue
        sents = split_sentences(para)
        merged: list[str] = []
        i = 0
        while i < len(sents):
            a = sents[i]
            if (i + 1 < len(sents) and a.endswith(".") and len(a.split()) < 14
                    and len(sents[i + 1].split()) < 14 and rng.random() < p):
                b = sents[i + 1]
                if b[:1].isupper() and not b.startswith("I ") and not b.startswith("I'"):
                    b = b[0].lower() + b[1:]
                merged.append(f"{a[:-1]}, and {b}" if not b.lower().startswith(("but", "so", "and"))
                              else f"{a[:-1]}, {b}")
                i += 2
            else:
                merged.append(a)
                i += 1
        out.append(" ".join(merged))
    return "".join(out)


def typos(text: str, rng: random.Random, rate: float = 0.004) -> str:
    """A few realistic slips: neighbouring-key swaps and transposed letters.

    Off by default in the pipeline. Typos in a work email can cost more than they
    gain; this exists so the benchmark can measure the effect.
    """
    chars = list(text)
    for i in range(1, len(chars) - 2):
        c = chars[i]
        if not c.isalpha() or not chars[i - 1].isalpha() or not chars[i + 1].isalpha():
            continue
        if rng.random() < rate:
            if rng.random() < 0.5 and c.lower() in _TYPO_KEYS:
                chars[i] = _TYPO_KEYS[c.lower()]
            else:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def scrub(text: str, seed: int = 0, with_typos: bool = False) -> str:
    rng = random.Random(seed)
    out = contract(text, rng)
    out = casualize(out, rng)
    out = drop_oxford_commas(out, rng)
    out = join_short_sentences(out, rng)
    if with_typos:
        out = typos(out, rng)
    return out


class ScrubFilter:
    name = "scrub"
    uses_model = False

    def __init__(self, seed: int = 0, with_typos: bool = False) -> None:
        self.seed = seed
        self.with_typos = with_typos
        self._calls = 0

    async def apply(self, text: str) -> str:
        self._calls += 1
        return scrub(text, seed=self.seed + self._calls, with_typos=self.with_typos)
