"""Runs text through a chain of filters, for a number of rounds.

Output from model-based filters goes through the meaning check. A rejected
rewrite is retried, and if it still fails the pipeline keeps the last good
text. The detector loop (stop once the text scores as human) arrives in step 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .filters import Filter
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

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "rounds": self.rounds,
            "burstiness_before": round(self.burstiness_before, 3),
            "burstiness_after": round(self.burstiness_after, 3),
            "passes": [p.__dict__ for p in self.passes],
        }


class Pipeline:
    def __init__(
        self,
        filters: list[Filter],
        rounds: int = 1,
        meaning_check: MeaningCheck | None = None,
        retries: int = 1,
    ) -> None:
        if not filters:
            raise ValueError("Pipeline needs at least one filter")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.filters = filters
        self.rounds = rounds
        self.meaning_check = meaning_check
        self.retries = max(0, retries)

    async def run(self, text: str) -> PipelineResult:
        if not text.strip():
            raise ValueError("Input text is empty")
        original = text.strip()
        result = PipelineResult(text=original, rounds=0, burstiness_before=burstiness(original))
        current = original
        for r in range(1, self.rounds + 1):
            for f in self.filters:
                current = await self._run_filter(f, r, original, current, result)
            result.rounds = r
        result.text = current
        result.burstiness_after = burstiness(current)
        return result

    async def _run_filter(
        self, f: Filter, r: int, original: str, current: str, result: PipelineResult
    ) -> str:
        guarded = getattr(f, "uses_model", False) and self.meaning_check is not None
        attempts = 1 + (self.retries if guarded else 0)
        note = ""
        for attempt in range(1, attempts + 1):
            candidate = (await f.apply(current)).strip()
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
