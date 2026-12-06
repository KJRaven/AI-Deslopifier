"""Rule-based paraphraser: rewrites text without any language model.

Layers, applied per sentence with a seeded random generator:
1. Boilerplate removal: stock email and post sentences are dropped.
2. Phrase and word table (lexicon.py): formal or AI-favoured wording swapped for
   plain alternatives, picked at random.
3. Restructuring (syntax.py): clause order flips, passive to active, long
   sentences split, short neighbours merged.
4. Register: contractions, dropped Oxford commas, casual sentence openers.
5. Rhythm: more splits/merges until sentence length varies like human writing.

`intensity` (0 to 1) scales how often optional changes fire. Sentences an AI
detector flagged get intensity 1.0, so feedback from a detector drives where
the next round works hardest.
"""

from __future__ import annotations

import random
import re

from ..rules import strip_tells
from ..scrub import contract, drop_oxford_commas
from ..text_stats import burstiness, split_sentences
from . import syntax
from .lexicon import BOILERPLATE_SENTENCES, PHRASES, WORDS

_BOILER = [re.compile(p, re.IGNORECASE) for p in BOILERPLATE_SENTENCES]
_KEYS = sorted({**PHRASES, **WORDS}.items(), key=lambda kv: -len(kv[0]))
_KEY_RES = [(re.compile(r"\b" + re.escape(k) + r"\b", re.IGNORECASE), v) for k, v in _KEYS]
_LIST_BLOCK = re.compile(r"(?:^|\n)((?:[ \t]*[-*•][ \t]+[^\n]+\n?){2,6})")
_OPENER_SWAPS = [
    (re.compile(r"^This means that "), ["So ", "Which means "]),
    (re.compile(r"^This means "), ["So ", "Which means "]),
    (re.compile(r"^As a result, "), ["So ", "Because of that, "]),
    (re.compile(r"^In addition, "), ["Also, ", "Plus, "]),
    (re.compile(r"^On top of that, "), ["Plus, ", "Also, "]),
    (re.compile(r"^For example, "), ["Like, ", "Say ", "For instance, "]),
    # Ordinal signposting is a strong AI tell in prose.
    (re.compile(r"^(?:First|Firstly|First of all), "), ["", "For one, ", "Mainly, "]),
    (re.compile(r"^(?:Second|Secondly|Third|Thirdly), "), ["", "Also, ", "And "]),
    (re.compile(r"^(?:Finally|Lastly), "), ["", "And ", "Last thing, "]),
]

# Short spoken asides people put at the start of a sentence. Only added to
# sentences that start with a pronoun, and only at high intensity.
# Off by default: in tests they broke sentences ("Personally, we can...") and did
# not lower ZeroGPT scores.
_ASIDES = ["Honestly, ", "To be fair, ", "Frankly, ", "Truth is, ", "In my experience, ",
           "Personally, "]
_SMALL_BUT = re.compile(r"\b(small|simple|quick|minor) but (?:meaningful|important|significant|"
                        r"powerful|effective)\b", re.IGNORECASE)
_BENEFITS_LINE = re.compile(r"^(.{3,80}?) would (?:offer|bring|have) (?:several|a few|some|many) "
                            r"(?:benefits|advantages)[:.]$")


def _match_case(src: str, repl: str) -> str:
    if not repl:
        return repl
    if src[:1].isupper() and not repl[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def swap_words(sentence: str, rng: random.Random, p: float) -> str:
    out = _SMALL_BUT.sub(lambda m: m.group(1), sentence)
    for rx, alts in _KEY_RES:
        out = rx.sub(lambda m, alts=alts: (_match_case(m.group(0), rng.choice(alts))
                                           if rng.random() < p else m.group(0)), out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,;]\s*", "", out)
    # A swapped-in question ("what do you think") followed by more of the sentence.
    out = re.sub(r"\b(what do you think|any thoughts)\s*[,.]\s*(\w)",
                 lambda m: m.group(1) + "? " + m.group(2).upper(), out, flags=re.IGNORECASE)
    if re.fullmatch(r"(?i)(?:let me know )?what do you think[.!]?", out):
        out = re.sub(r"[.!]?$", "?", out)
    return out[:1].upper() + out[1:] if out else out


def _is_boilerplate(sentence: str) -> bool:
    return any(rx.fullmatch(sentence.strip()) for rx in _BOILER)


def inline_lists(text: str) -> str:
    """Short bullet lists in prose -> one sentence. AI loves bullets; emails rarely need them."""
    def repl(m: re.Match) -> str:
        items = [re.sub(r"^[ \t]*[-*•][ \t]+", "", l).strip().rstrip(".;,")
                 for l in m.group(1).strip("\n").splitlines()]
        if any(len(i.split()) > 12 for i in items):
            return m.group(0)
        items = [i[:1].lower() + i[1:] if i[:2] != "I " else i for i in items]
        joined = ", ".join(items[:-1]) + " and " + items[-1]
        return "\n" + joined[:1].upper() + joined[1:] + ".\n"
    return _LIST_BLOCK.sub(repl, text)


def _is_structural(line: str) -> bool:
    """Lines to leave alone: subject lines, greetings, sign-offs, headings, hashtags."""
    s = line.strip()
    if not s:
        return True
    if re.match(r"^(Subject|Re|To|From|Cc):", s, re.IGNORECASE):
        return True
    if s.startswith(("#", "[", "-", "*", "•")) or s.endswith((",", ":")) and len(s.split()) <= 4:
        return True
    if len(s.split()) <= 4 and not s.endswith((".", "!", "?")):
        return True  # "Best,", "[Your Name]", "Hi team", short headings
    return False


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def _flagged(sentence: str, flagged: list[str]) -> bool:
    """Fuzzy match, since earlier clean-up may have changed a word or two since the
    detector saw the sentence."""
    a = _tokens(sentence)
    if not a:
        return False
    for f in flagged:
        b = _tokens(f)
        if b and len(a & b) / min(len(a), len(b)) >= 0.6:
            return True
    return False


class Paraphraser:
    def __init__(self, seed: int = 0, intensity: float = 0.6, target_burstiness: float = 0.55,
                 asides: bool = False):
        self.asides = asides
        self.seed = seed
        self.intensity = intensity
        self.target = target_burstiness

    def rewrite(self, text: str, flagged: list[str] | None = None) -> str:
        rng = random.Random(self.seed)
        flagged_norm = [re.sub(r"\s+", " ", f).strip().lower() for f in (flagged or [])]
        text = strip_tells(inline_lists(text))
        syntax.LOWER_WORDS.set(frozenset(re.findall(r"\b[a-z][a-z'-]+\b", text)))
        paragraphs = re.split(r"\n\s*\n", text)
        total_sentences = sum(len(split_sentences(p)) for p in paragraphs)
        out_paras = []
        for para in paragraphs:
            lines = para.split("\n")
            if all(_is_structural(l) for l in lines):
                out_paras.append(para)
                continue
            # Keep structural lines (greeting, sign-off) as they are; rewrite the prose.
            prose = " ".join(l.strip() for l in lines if not _is_structural(l))
            head = [l for l in lines if _is_structural(l) and lines.index(l) == 0]
            tail = [l for l in lines if _is_structural(l) and lines.index(l) > 0]
            new = self._rewrite_prose(prose, rng, flagged_norm, total_sentences)
            if new:
                out_paras.append("\n".join(head + [new] + tail))
            elif head or tail:
                out_paras.append("\n".join(head + tail))
        result = "\n\n".join(out_paras)
        result = contract(result, rng, p=0.95)
        result = drop_oxford_commas(result, rng, p=0.8)
        return self._fix_rhythm(result, rng)

    def _rewrite_prose(self, prose: str, rng: random.Random, flagged: list[str],
                       total: int) -> str:
        sentences = split_sentences(prose)
        out: list[str] = []
        for s in sentences:
            hot = bool(flagged) and _flagged(s, flagged)
            p = 1.0 if hot else self.intensity
            if total > 2 and _is_boilerplate(s):
                continue
            s = swap_words(s, rng, p=min(1.0, p + 0.2))
            if not s:
                continue
            for rx, alts in _OPENER_SWAPS:
                if rx.match(s) and rng.random() < p:
                    s = rx.sub(rng.choice(alts), s, count=1)
                    s = s[:1].upper() + s[1:]
            m = _BENEFITS_LINE.match(s)
            if m and rng.random() < p:
                s = rng.choice(["Why {x}? A few reasons.", "Here's why {x} makes sense.",
                                "{X} would help in a few ways."]).format(
                    x=m.group(1)[0].lower() + m.group(1)[1:], X=m.group(1))
            if (self.asides and p >= 0.9 and syntax._PRONOUN_START.match(s)
                    and rng.random() < 0.15):
                s = rng.choice(_ASIDES) + s[0].lower() + s[1:] if not s.startswith("I ") \
                    and not s.startswith("I'") else rng.choice(_ASIDES) + s
            pieces = [s]
            transforms = syntax.SENTENCE_TRANSFORMS[:]
            rng.shuffle(transforms)
            for t in transforms:
                if rng.random() < p:
                    nxt = []
                    for piece in pieces:
                        nxt.extend(t(piece))
                    pieces = nxt
            out.extend(pieces)
        # Merge some short neighbours.
        merged: list[str] = []
        i = 0
        while i < len(out):
            a = out[i]
            if (i + 1 < len(out) and len(a.split()) < 10 and len(out[i + 1].split()) < 10
                    and a.endswith(".") and rng.random() < self.intensity * 0.6):
                merged.append(syntax.merge(a, out[i + 1], rng))
                i += 2
            else:
                merged.append(a)
                i += 1
        return " ".join(merged)

    def _fix_rhythm(self, text: str, rng: random.Random) -> str:
        """If sentence lengths are still too even, split the longest sentences."""
        for _ in range(3):
            if burstiness(text) >= self.target:
                break
            longest = max(split_sentences(text), key=lambda s: len(s.split()), default="")
            parts = syntax.split_long(longest, min_words=16)
            if len(parts) == 1:
                break
            text = text.replace(longest, " ".join(parts), 1)
        return text


class ParaphraseFilter:
    """Pipeline filter wrapping the Paraphraser. No model involved, but its output
    still goes through the meaning check."""

    name = "paraphrase"
    uses_model = True  # i.e. "run the meaning check on my output"
    uses_context = True

    def __init__(self, seed: int = 0, intensity: float = 0.6, asides: bool = False,
                 fresh: bool = False) -> None:
        self.seed = seed
        self.intensity = intensity
        self.asides = asides
        # fresh=True: every round rewrites the text this filter first saw, with a new
        # seed, instead of rewriting the last round's output. With a detector loop this
        # turns rounds into independent tries, which suits ZeroGPT's all-or-nothing
        # verdicts on long texts better than piling changes on top of each other.
        self.fresh = fresh
        self._source: str | None = None

    async def apply(self, text: str, ctx=None) -> str:
        if self.fresh:
            if self._source is None:
                self._source = text
            text = self._source
        r = ctx.round if ctx is not None else 1
        flagged = ctx.flagged if ctx is not None else []
        # New seed every round and every retry, so retries try different wording.
        self.seed += 1
        para = Paraphraser(seed=self.seed * 7919 + r,
                           intensity=(self.intensity if self.fresh
                                      else min(1.0, self.intensity + 0.1 * (r - 1))),
                           asides=self.asides)
        return para.rewrite(text, flagged)
