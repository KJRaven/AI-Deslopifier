"""Diagnostic: what makes ZeroGPT call a short email AI?

    python bench/ablate.py

Part A, our short emails (3 originals plus the 3 model restructures from
bench/restructure/), each scored as:
  full        as is
  body        subject, greeting, sign-off and [placeholders] removed
  body-messy  body, lowercased with a few typos and no apostrophes
  body-2      only the first two sentences of the body
Part B, known-human emails (first 5 of bench/control/), scored as:
  human           as is
  human+polish    dyna-supreme fixes grammar and polishes it
  human+reword    dyna-supreme rewrites it in its own words
If polished human emails jump to 100%, ZeroGPT is catching the model's wording,
and no model-touched text can pass. If they stay low, it is the AI draft's content
and shape that gets caught. Results: bench/ablate/results.json.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.llm import OllamaClient  # noqa: E402
from deslopifier.paraphrase import _is_structural  # noqa: E402
from deslopifier.scrub import typos  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402
from deslopifier.text_stats import split_sentences  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "ablate"
EMAILS = ["email-meeting-move", "email-client-delay", "email-reference"]


def body(text: str) -> str:
    lines = [l for l in text.splitlines() if l.strip() and not _is_structural(l)]
    return re.sub(r"\[[^\]]+\]", "", "\n\n".join(lines)).strip()


def messy(text: str) -> str:
    t = typos(text.lower(), random.Random(3), rate=0.02)
    return t.replace("'", "").replace("’", "")


def first_two(text: str) -> str:
    return " ".join(split_sentences(body(text).replace("\n\n", " "))[:2])


async def main() -> int:
    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    results: dict = {}

    async def record(name, variant, text):
        (OUT / f"{name.replace('/', '__')}__{variant}.txt").write_text(text, encoding="utf-8")
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:
            score = None
            print(f"  ! {name}/{variant}: {exc}")
        results.setdefault(name, {})[variant] = {"zerogpt": score, "words": len(text.split())}
        print(f"  {name:<34} {variant:<14} zerogpt={'-' if score is None else f'{score:.0%}':>5}"
              f"  words {len(text.split())}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    texts = {}
    for e in EMAILS:
        texts[e] = (HERE / "out" / f"{e}.original.txt").read_text(encoding="utf-8")
        r = HERE / "restructure" / f"{e}__dyna-supreme_restructure.txt"
        if r.exists():
            texts[e + "/restructured"] = r.read_text(encoding="utf-8")
    llm = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s, think=False)
    try:
        for name, t in texts.items():
            await record(name, "full", t)
            await record(name, "body", body(t))
            await record(name, "body-messy", messy(body(t)))
            await record(name, "body-2", first_two(t))
        for f in sorted((HERE / "control").glob("*.txt"))[:5]:
            h = f.read_text(encoding="utf-8").strip()
            name = "human/" + f.stem
            await record(name, "human", h)
            polish = await llm.complete(
                "You are an editor. Fix grammar and spelling and polish the wording of the "
                "email the user gives you. Keep its content, length and tone. Output only "
                "the email.", h, temperature=0.7)
            await record(name, "human+polish", polish.strip())
            reword = await llm.complete(
                "Rewrite the email the user gives you in your own words. Keep every fact. "
                "Output only the email.", h, temperature=0.7)
            await record(name, "human+reword", reword.strip())
    finally:
        await llm.aclose()
        await get_browser(settings).aclose()
    print("\nname                               " + "".join(
        f"{v:>14}" for v in ["full", "body", "body-messy", "body-2", "human", "human+polish",
                             "human+reword"]))
    for name, r in results.items():
        print(f"{name:<35}" + "".join(
            f"{('-' if r.get(v, {}).get('zerogpt') is None else format(r[v]['zerogpt'], '.0%')) if v in r else '':>14}"
            for v in ["full", "body", "body-messy", "body-2", "human", "human+polish",
                      "human+reword"]))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
