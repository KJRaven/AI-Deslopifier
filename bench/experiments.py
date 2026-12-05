"""Compare rewriting strategies side by side on ZeroGPT.

    python bench/experiments.py                       # default samples and models
    python bench/experiments.py --only cover-letter --models dyna-supreme

Uses the samples bench/run_bench.py generated (bench/out/<id>.original.txt).
For every sample it scores, once each:
  - original, scrub (rule-based, no model), scrub+typos
  - for each model: recompose, recompose_hot (higher temperature), backtranslate
    (English -> German -> English), and scrub applied after recompose
Model-based variants run model by model, so each model loads once.
  - paraphrase variants: the rule-based paraphraser (no model) at several strengths,
    with typos, and a second pass guided by ZeroGPT's flagged sentences
Writes bench/exp/<sample>__<variant>.txt and bench/exp/results.json, and prints
a table of ZeroGPT AI scores (lower is better) with meaning similarity.
At the end it sends dyna-supreme a one-word request so it is loaded again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.filters import RecomposeFilter, RoundContext  # noqa: E402
from deslopifier.llm import OllamaClient, OllamaError  # noqa: E402
from deslopifier.meaning import cosine  # noqa: E402
from deslopifier.rules import strip_tells  # noqa: E402
from deslopifier.paraphrase import Paraphraser  # noqa: E402
from deslopifier.scrub import scrub, typos  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402

HERE = Path(__file__).parent
SAMPLES = HERE / "out"
OUT = HERE / "exp"
DEFAULT_SAMPLES = ["email-meeting-move", "cover-letter", "blog-remote-work"]
DEFAULT_MODELS = [
    "dyna-supreme",
    "mistral-small3.2",
    "huihui_ai/Qwen3.8-abliterated",
    "milkey/Seed-OSS-36B-Instruct:q4_K_M",
    "llama3:8b-instruct-q5_K_M",
]

TO_DE = "Translate the text into natural, everyday German. Keep [placeholders] unchanged. Output only the translation."
TO_EN = ("Translate the text into English the way a native speaker would casually write it. "
         "Keep [placeholders] unchanged. Output only the translation.")


async def backtranslate(llm: OllamaClient, text: str) -> str:
    de = await llm.complete(TO_DE, text, temperature=0.3)
    return await llm.complete(TO_EN, de, temperature=0.8)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=DEFAULT_SAMPLES)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS,
                    help="pass --models with nothing after it to skip model variants")
    args = ap.parse_args()
    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    det = [d for d in build_detectors(settings) if d.name == "zerogpt"]
    if not det:
        print("Set DESLOPIFY_DETECTORS to include zerogpt")
        return 1
    zerogpt = det[0]
    embedder = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                            embed_model=settings.embed_model)
    samples = {s: (SAMPLES / f"{s}.original.txt").read_text(encoding="utf-8") for s in args.only}
    results: dict[str, dict[str, dict]] = {s: {} for s in samples}
    results_path = OUT / "results.json"

    async def record(sample: str, variant: str, text: str) -> None:
        (OUT / f"{sample}__{re.sub(r'[^A-Za-z0-9._+@-]+', '_', variant)}.txt").write_text(
            text, encoding="utf-8")
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:  # keep going; note the failure
            score = None
            print(f"  ! zerogpt failed on {sample}/{variant}: {exc}")
        try:
            a, b = await embedder.embed([samples[sample], text])
            sim = round(cosine(a, b), 3)
        except Exception:
            sim = None
        results[sample][variant] = {"zerogpt": score, "similarity": sim,
                                    "words": len(text.split())}
        print(f"  {sample:<20} {variant:<55} zerogpt={fmt(score)} sim={sim}", flush=True)
        results_path.write_text(json.dumps(results, indent=2))

    try:
        for s, text in samples.items():
            await record(s, "original", text)
            await record(s, "scrub", scrub(strip_tells(text), seed=1))
            await record(s, "scrub+typos", scrub(strip_tells(text), seed=1, with_typos=True))
            # Rule-based paraphraser (no model) at several strengths.
            for inten in (0.6, 1.0):
                await record(s, f"paraphrase@{inten}",
                             Paraphraser(seed=11, intensity=inten).rewrite(text))
            await record(s, "paraphrase@1.0-noasides",
                         Paraphraser(seed=11, intensity=1.0, asides=False).rewrite(text))
            await record(s, "paraphrase@1.0+typos",
                         typos(Paraphraser(seed=11, intensity=1.0).rewrite(text), random.Random(5)))
            # Two passes, the second guided by what ZeroGPT flagged on the first.
            first = Paraphraser(seed=12, intensity=1.0).rewrite(text)
            try:
                flagged = (await zerogpt.score(first)).detail.get("flagged", [])
            except Exception:
                flagged = []
            await record(s, "paraphrase@1.0x2-flagged",
                         Paraphraser(seed=13, intensity=0.8).rewrite(first, flagged))
        for model in args.models:
            print(f"model {model}", flush=True)
            llm = OllamaClient(model, settings.ollama_host, settings.timeout_s, think=False)
            try:
                for s, text in samples.items():
                    try:
                        rec = await RecomposeFilter(llm).apply(text, RoundContext(1))
                        await record(s, f"{model}|recompose", rec)
                        await record(s, f"{model}|recompose+scrub", scrub(strip_tells(rec), seed=2))
                        hot = await RecomposeFilter(llm, temperature=1.35, top_p=0.98).apply(
                            text, RoundContext(1))
                        await record(s, f"{model}|recompose_hot", hot)
                        await record(s, f"{model}|backtranslate", await backtranslate(llm, text))
                    except OllamaError as exc:
                        print(f"  ! {model} failed on {s}: {exc}")
            finally:
                await llm.aclose()
    finally:
        if args.models:
            # Put the server back the way it was: dyna-supreme loaded.
            back = OllamaClient("dyna-supreme", settings.ollama_host, settings.timeout_s,
                                think=False)
            try:
                await back.complete("Reply with OK.", "ping", temperature=0)
            except Exception as exc:
                print(f"! could not reload dyna-supreme: {exc}")
            await back.aclose()
        await embedder.aclose()
        await get_browser(settings).aclose()

    print("\nZeroGPT AI score (lower is better), per variant and sample:")
    variants = sorted({v for r in results.values() for v in r})
    print(f"{'variant':<55} " + " ".join(f"{s[:14]:>14}" for s in samples))
    for v in variants:
        print(f"{v:<55} " + " ".join(f"{fmt(results[s].get(v, {}).get('zerogpt')):>14}"
                                      for s in samples))
    return 0


def fmt(x) -> str:
    return "-" if x is None else f"{x:.0%}"


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
