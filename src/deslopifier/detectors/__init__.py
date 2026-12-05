"""AI-detector interface used by the pipeline's stop-when-human loop.

Each detector returns the probability (0 to 1) that the text is AI-written.
Concrete detectors (ZeroGPT, GPTZero, a local model) plug in behind this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class DetectorScore:
    detector: str
    ai_probability: float
    detail: dict | None = None


class Detector(Protocol):
    name: str

    async def score(self, text: str) -> DetectorScore: ...


async def score_all(detectors: list[Detector], text: str) -> list[DetectorScore]:
    return [await d.score(text) for d in detectors]
