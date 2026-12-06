"""Style-matched rewriting, chosen for unpredictability.

Research summary behind this filter:
- Detectors such as ZeroGPT lean on how predictable text is to a language model
  (perplexity) and on classifiers trained on AI vs human style. Rewrites that ask a
  model for "human-sounding" text still come out predictable, because the model
  samples its most likely wording.
- Real human emails (control test: 15 Enron emails, all 0% AI on ZeroGPT) are lumpy:
  specific, uneven, no warm-up, shorthand. So the rewrite is anchored on real human
  examples instead of a description of human writing.
- Among several candidates sampled at high temperature with min_p (diverse but still
  coherent), the one the model itself found LEAST predictable (lowest mean token
  log-probability, from Ollama's logprobs) is kept, as long as its facts survive.
"""

from __future__ import annotations

import random
from pathlib import Path

from .filters import RoundContext, _strip_preamble
from .text_stats import numbers

DEFAULT_EXAMPLES_DIR = Path.home() / ".deslopifier" / "style-examples"

STYLE_SYSTEM = (
    "Below are real messages written by ordinary people at work. Notice their texture: "
    "they get straight to the point with no warm-up, sentence lengths jump around, some "
    "sentences run on and some are fragments, they use everyday and sometimes clumsy "
    "wording, shorthand, and concrete specifics instead of general claims. They do not "
    "signpost (no 'First... Second...'), do not summarise at the end, and are not "
    "polished.\n\n{examples}\n\n"
    "Now rewrite the DRAFT the user gives you so it reads like the same kind of person "
    "wrote it. Rules: keep every fact, name, number, date, request and [placeholder] "
    "exactly; keep the writer's stance (a proposal stays a proposal); don't invent "
    "events, people or details; drop generic filler and pleasantries; it may end up "
    "shorter, never pad it. Keep a subject line and sign-off if the draft has them. "
    "Output only the rewritten text."
)


def load_examples(directory: Path | str | None) -> list[str]:
    d = Path(directory) if directory else DEFAULT_EXAMPLES_DIR
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace").strip()
        if 40 <= len(t.split()) <= 500:
            out.append(t)
    return out


class StyleFilter:
    name = "style"
    uses_model = True
    uses_context = True

    def __init__(self, llm, examples: list[str] | None = None, candidates: int = 4,
                 temperature: float = 1.15, min_p: float = 0.08, shots: int = 3,
                 seed: int = 0) -> None:
        self.llm = llm
        self.examples = examples or []
        self.candidates = max(1, candidates)
        self.temperature = temperature
        self.min_p = min_p
        self.shots = shots
        self.rng = random.Random(seed)
        self.last_choice: dict | None = None  # for reports: what was picked and why

    def _system(self) -> str:
        if self.examples:
            picks = self.rng.sample(self.examples, min(self.shots, len(self.examples)))
            block = "\n\n".join(f"EXAMPLE {i + 1}:\n{e}" for i, e in enumerate(picks))
        else:
            block = "(no examples available)"
        return STYLE_SYSTEM.format(examples=block)

    async def apply(self, text: str, ctx: RoundContext | None = None) -> str:
        want = numbers(text)
        scored: list[tuple[float, str]] = []
        for _ in range(self.candidates):
            chat = getattr(self.llm, "chat", None)
            if chat is not None:
                out, lp = await chat(self._system(), "DRAFT:\n" + text,
                                     temperature=self.temperature, min_p=self.min_p,
                                     logprobs=True)
            else:  # plain LLM without logprobs (tests, other backends)
                out, lp = await self.llm.complete(self._system(), "DRAFT:\n" + text,
                                                  temperature=self.temperature), None
            out = _strip_preamble(out)
            if not out or not want <= numbers(out):
                continue
            # Lower mean log-prob = less predictable. Unknown counts as worst.
            scored.append((lp if lp is not None else 0.0, out))
        if not scored:
            return text
        scored.sort(key=lambda x: x[0])
        self.last_choice = {"candidates": len(scored), "chosen_logprob": scored[0][0],
                            "worst_logprob": scored[-1][0]}
        return scored[0][1]
