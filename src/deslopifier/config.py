"""Settings, read from environment variables so the model is easy to swap."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_EMBED_MODEL = "qwen3-embedding:4b"
DEFAULT_MAX_ROUNDS = 5
DEFAULT_DETECTORS = "zerogpt,gptzero"
DEFAULT_THRESHOLD = 0.2
DEFAULT_MIN_SIMILARITY = 0.85
DEFAULT_TIMEOUT_S = 300.0


def _tri(value: str) -> bool | None:
    v = value.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("", "auto", "default", "none"):
        return None
    return False


@dataclass(frozen=True)
class Settings:
    ollama_host: str = DEFAULT_OLLAMA_HOST
    model: str = DEFAULT_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL  # "" turns the similarity check off
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    max_rounds: int = DEFAULT_MAX_ROUNDS
    detectors: tuple[str, ...] = tuple(DEFAULT_DETECTORS.split(","))  # () turns the loop off
    threshold: float = DEFAULT_THRESHOLD  # pass when every detector's AI score is below this
    headless: bool = False
    browser_path: str | None = None  # use an installed Chrome/Edge instead of Playwright's
    browser_channel: str | None = None  # or a Playwright channel such as "chrome" or "msedge"
    think: bool | None = False
    engine: str = "rules"  # rules, extract, restructure, style, llm or hybrid (see README)
    intensity: float = 0.7
    style_examples: str | None = None  # folder of real human texts for the style engine
    candidates: int = 4
    timeout_s: float = DEFAULT_TIMEOUT_S

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ollama_host=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/"),
            model=os.environ.get("DESLOPIFY_MODEL", DEFAULT_MODEL),
            embed_model=os.environ.get("DESLOPIFY_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            min_similarity=float(os.environ.get("DESLOPIFY_MIN_SIMILARITY", DEFAULT_MIN_SIMILARITY)),
            max_rounds=int(os.environ.get("DESLOPIFY_MAX_ROUNDS", DEFAULT_MAX_ROUNDS)),
            detectors=tuple(
                d.strip().lower()
                for d in os.environ.get("DESLOPIFY_DETECTORS", DEFAULT_DETECTORS).split(",")
                if d.strip()
            ),
            threshold=float(os.environ.get("DESLOPIFY_THRESHOLD", DEFAULT_THRESHOLD)),
            headless=os.environ.get("DESLOPIFY_HEADLESS", "").lower() in ("1", "true", "yes"),
            browser_path=os.environ.get("DESLOPIFY_BROWSER_PATH") or None,
            browser_channel=os.environ.get("DESLOPIFY_BROWSER_CHANNEL") or None,
            think=_tri(os.environ.get("DESLOPIFY_THINK", "false")),
            engine=os.environ.get("DESLOPIFY_ENGINE", "rules").strip().lower() or "rules",
            intensity=float(os.environ.get("DESLOPIFY_INTENSITY", 0.7)),
            style_examples=os.environ.get("DESLOPIFY_STYLE_EXAMPLES") or None,
            candidates=int(os.environ.get("DESLOPIFY_CANDIDATES", 4)),
            timeout_s=float(os.environ.get("DESLOPIFY_TIMEOUT_S", DEFAULT_TIMEOUT_S)),
        )
