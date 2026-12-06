"""Sentence-level restructuring with regular expressions (no parser, no model).

Every transform takes one sentence and returns a list of one or more sentences,
or the input unchanged when its pattern doesn't apply. Patterns are narrow on
purpose: a transform that only fires on clean matches can't mangle a sentence.
"""

from __future__ import annotations

import contextvars
import random
import re

_SUBORD = r"(?:When|If|Because|Since|Although|Though|While|After|Before|Once|Unless|As soon as)"
_FRONTED = re.compile(rf"^({_SUBORD}) ([^,;:]{{3,120}}), ([^,;:]{{3,160}}?)([.!?])$")
_TRAILING = re.compile(
    r"^([A-Z][^,;:]{3,160}?) (when|if|because|since|although|while|after|before|once|unless) "
    r"([^,;:]{3,120}?)([.!?])$"
)
_PASSIVE = re.compile(
    r"^(The|This|That|Our|Your|Their|My|His|Her|Its) ([\w' -]{1,40}?) (was|were) "
    r"(\w+ed) by (the|our|your|their|my|his|her|its|a|an) ([\w' -]{1,40}?)([.!?])$"
)
_THERE_IS = re.compile(r"^There (?:are|is) (many|several|a lot of|lots of|some) (\w+) (?:that|who) (.+)$")
_SPLIT_POINTS = [", and ", ", but ", ", so ", "; ", ", which means ", ", which "]
_PRONOUN_START = re.compile(r"^(I|We|You|They|He|She|It)\b")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


# Words seen in lowercase somewhere in the text being rewritten (set by the
# Paraphraser). A capitalised word that also appears in lowercase is not a name.
LOWER_WORDS: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "LOWER_WORDS", default=frozenset())


def _decap(s: str) -> str:
    # Keep "I", acronyms and names (heuristic: a second capital or a single-letter word).
    first = s.split(" ", 1)[0]
    if first == "I" or first.startswith("I'") or (len(first) > 1 and first[1:2].isupper()):
        return s
    if first in {"The", "This", "That", "These", "Those", "A", "An", "It", "We", "You",
                 "They", "He", "She", "Our", "Your", "Their", "My", "Its", "There", "Most",
                 "Some", "Many", "All", "Every", "Each", "Everyone", "Nobody", "People"}:
        return s[:1].lower() + s[1:]
    if first.lower() in LOWER_WORDS.get():
        return s[:1].lower() + s[1:]
    return s  # might be a name: leave it


def unfront_clause(s: str) -> list[str]:
    """'When X, Y.' -> 'Y when X.'"""
    m = _FRONTED.match(s)
    if not m:
        return [s]
    conj, sub, main, end = m.groups()
    return [f"{_cap(main)} {conj.lower()} {_decap(sub)}{end}"]


def front_clause(s: str) -> list[str]:
    """'Y because X.' -> 'Because X, Y.'"""
    m = _TRAILING.match(s)
    if not m:
        return [s]
    main, conj, sub, end = m.groups()
    if len(main.split()) < 3 or len(sub.split()) < 2:
        return [s]
    return [f"{_cap(conj)} {sub}, {_decap(main)}{end}"]


def passive_to_active(s: str) -> list[str]:
    """'The report was written by the team.' -> 'The team wrote the report.'

    Only for regular -ed verbs, where the past tense equals the participle.
    """
    m = _PASSIVE.match(s)
    if not m:
        return [s]
    det, obj, _aux, verb, agent_det, agent, end = m.groups()
    return [f"{_cap(agent_det)} {agent} {verb} {det.lower()} {obj}{end}"]


def there_is(s: str) -> list[str]:
    """'There are many people who think X.' -> 'Lots of people think X.'"""
    m = _THERE_IS.match(s)
    if not m:
        return [s]
    qty, noun, rest = m.groups()
    qty = {"many": "Lots of", "several": "A few", "a lot of": "Lots of",
           "lots of": "Lots of", "some": "Some"}[qty.lower()]
    return [f"{qty} {noun} {rest}"]


def split_long(s: str, min_words: int = 22) -> list[str]:
    """Break a long sentence at its first safe joint."""
    if len(s.split()) < min_words:
        return [s]
    for point in _SPLIT_POINTS:
        i = s.find(point)
        if i == -1:
            continue
        left, right = s[:i], s[i + len(point):]
        if len(left.split()) < 6 or len(right.split()) < 5:
            continue
        if point == ", which means ":
            right = "That means " + right
        elif point == ", which ":
            right = "That " + right
        elif point in (", and ", ", but ", ", so "):
            lead = point.strip(", ").strip()
            # Start the new sentence with the conjunction about half the time: humans do.
            right = (_cap(lead) + " " + right) if lead != "and" else _cap(right)
        else:
            right = _cap(right)
        return [left + ".", right]
    return [s]


def merge(a: str, b: str, rng: random.Random) -> str:
    """Join two short sentences into one."""
    joiner = rng.choice([", and ", " and ", ", so ", "; "]) if b[:1] else ", and "
    if joiner == "; ":
        joiner = ", and "  # semicolons read as AI; keep the option list honest
    if b.lower().startswith(("but ", "so ", "and ", "also ")):
        joiner = ", "
    return a.rstrip(".!") + joiner + _decap(b)


SENTENCE_TRANSFORMS = [unfront_clause, front_clause, passive_to_active, there_is, split_long]
