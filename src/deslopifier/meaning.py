"""Meaning check: reject rewrites that drift from the original.

Two checks, both against the ORIGINAL input (not the previous pass), so drift
cannot pile up over many rounds:
1. Facts: every number in the original must still appear, and most names.
2. Similarity: cosine similarity of embeddings from a local embedding model
   must stay above a threshold. Skipped if no embedder is configured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .llm import Embedder
from .text_stats import numbers, proper_nouns


@dataclass
class CheckResult:
    ok: bool
    reason: str = ""
    similarity: float | None = None


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MeaningCheck:
    def __init__(
        self,
        embedder: Embedder | None = None,
        min_similarity: float = 0.85,
        min_name_recall: float = 0.8,
        max_length_change: float | None = 0.4,
        min_number_recall: float = 1.0,
    ) -> None:
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.min_name_recall = min_name_recall
        self.max_length_change = max_length_change
        self.min_number_recall = min_number_recall
        self._original_vec: tuple[str, list[float]] | None = None

    async def check(self, original: str, candidate: str) -> CheckResult:
        if not candidate.strip():
            return CheckResult(False, "empty output")

        ow, cw = len(original.split()), len(candidate.split())
        if ow and self.max_length_change is not None and abs(cw - ow) / ow > self.max_length_change:
            return CheckResult(False, f"length changed too much ({ow} -> {cw} words)")

        want = numbers(original)
        missing_nums = want - numbers(candidate)
        if want and len(want - missing_nums) / len(want) < self.min_number_recall:
            return CheckResult(False, f"numbers dropped: {', '.join(sorted(missing_nums))}")

        names = proper_nouns(original)
        if names:
            cand_lower = candidate.lower()
            # Substring match, so "Monday" is kept by "Monday's" and vice versa.
            kept = {n for n in names if n.lower() in cand_lower}
            if len(kept) / len(names) < self.min_name_recall:
                lost = ", ".join(sorted(names - kept)[:5])
                return CheckResult(False, f"names dropped: {lost}")

        if self.embedder is None:
            return CheckResult(True)

        try:
            if self._original_vec is None or self._original_vec[0] != original:
                (vec,) = await self.embedder.embed([original])
                self._original_vec = (original, vec)
            (cand_vec,) = await self.embedder.embed([candidate])
        except Exception as exc:  # embedding server unavailable: fall back to fact checks
            self.embedder = None
            return CheckResult(True, f"similarity skipped ({type(exc).__name__})")
        sim = cosine(self._original_vec[1], cand_vec)
        if sim < self.min_similarity:
            return CheckResult(False, f"meaning drifted (similarity {sim:.2f})", sim)
        return CheckResult(True, similarity=sim)
