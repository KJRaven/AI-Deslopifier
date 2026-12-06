"""Test the restructuring engines on ZeroGPT.

    python bench/restructure_exp.py --examples bench/control [--models dyna-supreme]

For each sample in bench/out/*.original.txt:
  extract              rule-based: keep the sentences that carry the point (no model)
  extract+rules        the same, then the rule-based paraphraser
  <model>|restructure        notes on the main point, short fresh message, least
                             predictable of 3 kept
  <model>|restructure+rules  the same, then a light rule-based paraphrase
Each line also shows word count and embedding similarity to the original, so the
cost in meaning is visible next to the score. Results: bench/restructure/results.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.llm import OllamaClient  # noqa: E402
from deslopifier.meaning import MeaningCheck  # noqa: E402
from deslopifier.paraphrase import Paraphraser  # noqa: E402
from deslopifier.restructure import RestructureFilter, extract_core  # noqa: E402
from deslopifier.rules import strip_tells  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402
from deslopifier.style import load_examples  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "restructure"


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=str(HERE / "control"))
    ap.add_argument("--models", nargs="*", default=["dyna-supreme"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-rules-only", action="store_true")
    args = ap.parse_args()
    settings = Settings.from_env()
    examples = load_examples(args.examples)
    print(f"{len(examples)} style examples from {args.examples}")
    OUT.mkdir(exist_ok=True)
    samples = {p.name.split(".")[0]: p.read_text(encoding="utf-8")
               for p in sorted((HERE / "out").glob("*.original.txt"))}
    if args.only:
        samples = {k: v for k, v in samples.items() if k in args.only}
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    embedder = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                            embed_model=settings.embed_model, think=False)
    results: dict = {}

    async def record(sample, variant, original, text, extra=None):
        safe = re.sub(r"[^A-Za-z0-9._+@-]+", "_", variant)
        (OUT / f"{sample}__{safe}.txt").write_text(text, encoding="utf-8")
        check = await MeaningCheck(embedder, min_similarity=0.0, min_name_recall=0.0,
                                   min_number_recall=0.0, max_length_change=None
                                   ).check(original, text)
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:
            score = None
            print(f"  ! {sample}/{variant}: {exc}")
        row = {"zerogpt": score, "words": len(text.split()),
               "words_before": len(original.split()), "similarity": check.similarity,
               **(extra or {})}
        results.setdefault(sample, {})[variant] = row
        sim = "-" if check.similarity is None else f"{check.similarity:.2f}"
        print(f"  {sample:<20} {variant:<34} zerogpt={'-' if score is None else f'{score:.0%}':>5}"
              f"  words {row['words_before']}->{row['words']}  sim {sim}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    try:
        if not args.no_rules_only:
            for s, text in samples.items():
                core = extract_core(text)
                await record(s, "extract", text, core)
                await record(s, "extract+rules", text,
                             Paraphraser(seed=5, intensity=0.7).rewrite(core))
        for model in args.models:
            llm = OllamaClient(model, settings.ollama_host, settings.timeout_s, think=False)
            try:
                for s, text in samples.items():
                    f = RestructureFilter(llm, examples, candidates=3, seed=4)
                    out = await f.apply(strip_tells(text))
                    choice = dict(f.last_choice or {})
                    choice.pop("notes", None)
                    await record(s, f"{model}|restructure", text, out, choice)
                    await record(s, f"{model}|restructure+rules", text,
                                 Paraphraser(seed=6, intensity=0.5).rewrite(out))
            finally:
                await llm.aclose()
    finally:
        if any(m != "dyna-supreme" for m in args.models):
            back = OllamaClient("dyna-supreme", settings.ollama_host, settings.timeout_s,
                                think=False)
            try:
                await back.complete("Reply with OK.", "ping", temperature=0)
            except Exception as exc:
                print(f"! could not reload dyna-supreme: {exc}")
            await back.aclose()
        await embedder.aclose()
        await get_browser(settings).aclose()

    variants = sorted({v for r in results.values() for v in r})
    print("\nZeroGPT AI score (lower is better):")
    print(f"{'variant':<36}" + "".join(f"{k[:10]:>11}" for k in samples) + "     avg   passed")
    for v in variants:
        vals = [results[k].get(v, {}).get("zerogpt") for k in samples]
        got = [x for x in vals if x is not None]
        avg = sum(got) / len(got) if got else None
        passed = sum(1 for x in got if x < settings.threshold)
        print(f"{v:<36}" + "".join(f"{'-' if x is None else f'{x:.0%}':>11}" for x in vals)
              + f"  {'-' if avg is None else f'{avg:.0%}':>6}   {passed}/{len(got)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
