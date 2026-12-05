"""Small text measurements used by filters, the meaning check and reports."""

from __future__ import annotations

import re
import statistics

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        sentences.extend(s.strip() for s in _SENTENCE_END.split(para) if s.strip())
    return sentences


def sentence_lengths(text: str) -> list[int]:
    return [len(s.split()) for s in split_sentences(text)]


def burstiness(text: str) -> float:
    """Coefficient of variation of sentence length (stdev / mean).

    AI text tends to have evenly sized sentences (low value). Human writing mixes
    short and long sentences, typically landing around 0.5 or higher.
    """
    lengths = sentence_lengths(text)
    if len(lengths) < 2:
        return 0.0
    mean = statistics.mean(lengths)
    return statistics.pstdev(lengths) / mean if mean else 0.0


_NUMBER = re.compile(r"\d[\d,.:%/$-]*\d|\d")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


def numbers(text: str) -> set[str]:
    return {n.rstrip(".,").replace(",", "") for n in _NUMBER.findall(text)}


def proper_nouns(text: str) -> set[str]:
    """Capitalized words that do not start a sentence: a rough stand-in for names."""
    found: set[str] = set()
    for sentence in split_sentences(text):
        words = _WORD.findall(sentence)
        for w in words[1:]:
            if w[0].isupper() and not w.isupper() or (w.isupper() and len(w) > 1):
                found.add(w)
    return found
