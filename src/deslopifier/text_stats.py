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
_PLACEHOLDER = re.compile(r"\[[^\]\n]{1,80}\]")
_HASHTAG = re.compile(r"#\w+")
_LINE_START_WORD = re.compile(r"(?m)^\W*([A-Za-z][A-Za-z'-]*)")


def _strip_noise(text: str) -> str:
    """Remove [placeholders] and #hashtags, which are not facts to preserve."""
    return _HASHTAG.sub(" ", _PLACEHOLDER.sub(" ", text))


def numbers(text: str) -> set[str]:
    return {n.rstrip(".,").replace(",", "") for n in _NUMBER.findall(_strip_noise(text))}


def _is_heading(line: str) -> bool:
    words = _WORD.findall(line)
    if not words or len(words) > 12 or line.rstrip().endswith((".", "!", "?", ",", ";")):
        return False
    caps = sum(1 for w in words if w[0].isupper())
    return caps >= max(1, len(words) - 2) or line.lstrip().startswith("#")


def proper_nouns(text: str) -> set[str]:
    """Words that look like names: capitalized mid-sentence and never written in
    lowercase elsewhere. Skips headings, hashtags, [placeholders], line starts and
    words that start a sentence, all of which are capitalized for other reasons.
    """
    clean = _strip_noise(text)
    body = "\n".join(l for l in clean.splitlines() if not _is_heading(l))
    lowercase_seen = {w.lower() for w in _WORD.findall(clean) if w[0].islower()}
    line_starts = {m.group(1) for m in _LINE_START_WORD.finditer(body)}
    found: set[str] = set()
    for sentence in split_sentences(body):
        words = _WORD.findall(sentence)
        for w in words[1:]:
            if re.search(r"'(?:ve|re|ll|d|m|t)$", w, re.IGNORECASE):
                continue  # contractions like "I've" are not names
            w = re.sub(r"'s$", "", w)  # "Monday's" -> "Monday"
            if w in line_starts and sentence.find(w) == sentence.find(words[0]):
                continue
            is_name = (w[0].isupper() and not w.isupper()) or (w.isupper() and len(w) > 1)
            if is_name and w != "I" and w.lower() not in lowercase_seen:
                found.add(w)
    return found
