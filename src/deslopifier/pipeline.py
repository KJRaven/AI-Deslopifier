"""Runs text through a chain of filters, for a number of rounds.

The detector loop (stop once the text scores as human) arrives in step 3.
For now the pipeline runs a fixed number of rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .filters import Filter


@dataclass
class PassRecord:
    round: int
    filter: str
    chars_in: int
    chars_out: int


@dataclass
class PipelineResult:
    text: str
    rounds: int
    passes: list[PassRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "rounds": self.rounds,
            "passes": [p.__dict__ for p in self.passes],
        }


class Pipeline:
    def __init__(self, filters: list[Filter], rounds: int = 1) -> None:
        if not filters:
            raise ValueError("Pipeline needs at least one filter")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.filters = filters
        self.rounds = rounds

    async def run(self, text: str) -> PipelineResult:
        if not text.strip():
            raise ValueError("Input text is empty")
        result = PipelineResult(text=text, rounds=0)
        current = text
        for r in range(1, self.rounds + 1):
            for f in self.filters:
                new = await f.apply(current)
                if not new.strip():
                    # Never hand back an empty answer; keep the last good text.
                    new = current
                result.passes.append(PassRecord(r, f.name, len(current), len(new)))
                current = new
            result.rounds = r
        result.text = current
        return result
