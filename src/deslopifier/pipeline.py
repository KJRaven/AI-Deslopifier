"""Runs text through a chain of filters, for a number of rounds.

Output from model-based filters goes through the meaning check. A rejected
rewrite is retried, and if it still fails the pipeline keeps the last good
text. The detector loop (stop once the text scores as human) arrives in step 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .detectors import Detector, DetectorScore, score_all
from .filters import Filter, RoundContext
from .meaning import MeaningCheck
from .text_stats import burstiness


@dataclass
class PassRecord:
    round: int
    filter: str
    accepted: bool
    attempts: int
    words_out: int
    note: str = ""
    similarity: float | None = None


@dataclass
class PipelineResult:
    text: str
    rounds: int
    burstiness_before: float = 0.0
    burstiness_after: float = 0.0
    passes: list[PassRecord] = field(default_factory=list)
    scores: list[list[DetectorScore]] = field(default_factory=list)
    passed: bool | None = None
    history: list[str] = field(default_factory=list)  # text after each round

    def to_dict(self, include_history: bool = False) -> dict:
        d = {
            "text": self.text,
            "rounds": self.rounds,
            "passed": self.passed,
            "scores": [[_score_dict(s) for s in rnd] for rnd in self.scores],
            "burstiness_before": round(self.burstiness_before, 3),
            "burstiness_after": round(self.burstiness_after, 3),
            "passes": [p.__dict__ for p in self.passes],
        }
        if include_history:
            d["history"] = self.history
        return d


class Pipeline:
    def __init__(
        self,
        filters: list[Filter],
        rounds: int = 1,
        meaning_check: MeaningCheck | None = None,
        retries: int = 1,
        detectors: list[Detector] | None = None,
        threshold: float = 0.5,
    ) -> None:
        if not filters:
            raise ValueError("Pipeline needs at least one filter")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.filters = filters
        self.rounds = rounds
        self.meaning_check = meaning_check
        self.retries = max(0, retries)
        self.detectors = detectors or []
        self.threshold = threshold

    async def run(self, text: str) -> PipelineResult:
        if not text.strip():
            raise ValueError("Input text is empty")
        original = text.strip()
        result = PipelineResult(text=original, rounds=0, burstiness_before=burstiness(original))
        current = original
        if self.detectors:
            # Round 0: score the input as-is, so a text that already passes is untouched.
            first = await score_all(self.detectors, current)
            result.scores.append(first)
            if self._passes(first):
                result.passed = True
                result.burstiness_after = result.burstiness_before
                return result
        best, best_worst = current, (max(s.ai_probability for s in result.scores[0])
                                     if result.scores else 1.0)
        last_scores = result.scores[0] if result.scores else []
        for r in range(1, self.rounds + 1):
            ctx = _context(r, last_scores)
            for f in self.filters:
                current = await self._run_filter(f, r, original, current, result, ctx)
            result.rounds = r
            result.history.append(current)
            if self.detectors:
                scores = await score_all(self.detectors, current)
                last_scores = scores
                result.scores.append(scores)
                worst = max(s.ai_probability for s in scores)
                if worst < best_worst:
                    best, best_worst = current, worst
                if self._passes(scores):
                    result.passed = True
                    break
        if self.detectors:
            # Hand back the version detectors liked best, which may be an earlier round.
            result.passed = bool(result.passed)
            current = best
        result.text = current
        result.burstiness_after = burstiness(current)
        return result

    def _passes(self, scores: list[DetectorScore]) -> bool:
        return all(s.ai_probability < self.threshold for s in scores)

    async def _run_filter(
        self, f: Filter, r: int, original: str, current: str, result: PipelineResult,
        ctx: RoundContext | None = None,
    ) -> str:
        guarded = getattr(f, "uses_model", False) and self.meaning_check is not None
        attempts = 1 + (self.retries if guarded else 0)
        note = ""
        for attempt in range(1, attempts + 1):
            if getattr(f, "uses_context", False):
                candidate = (await f.apply(current, ctx or RoundContext(r))).strip()
            else:
                candidate = (await f.apply(current)).strip()
            if candidate == current.strip():
                # Filter chose to do nothing this round (e.g. no flagged sentences).
                result.passes.append(PassRecord(r, f.name, True, attempt, len(current.split()),
                                                "skipped"))
                return current
            if not candidate:
                note = "empty output"
                continue
            if not guarded:
                result.passes.append(PassRecord(r, f.name, True, attempt, len(candidate.split())))
                return candidate
            check = await self.meaning_check.check(original, candidate)
            if check.ok:
                result.passes.append(
                    PassRecord(r, f.name, True, attempt, len(candidate.split()), "", check.similarity)
                )
                return candidate
            note = check.reason
        # Every attempt failed: keep the last good text.
        result.passes.append(PassRecord(r, f.name, False, attempts, len(current.split()), note))
        return current


def _context(r: int, scores: list[DetectorScore]) -> RoundContext:
    flagged: list[str] = []
    available = False
    for s in scores:
        if s.detail and "flagged" in s.detail:
            available = True
            flagged.extend(s.detail["flagged"])
    return RoundContext(round=r, flagged=flagged, flags_available=available)


def _score_dict(s: DetectorScore) -> dict:
    d = dict(s.__dict__)
    if d.get("detail") and "flagged" in d["detail"]:
        # Keep the report short: a count instead of every flagged sentence.
        d["detail"] = {**d["detail"], "flagged": len(d["detail"]["flagged"])}
    return d
