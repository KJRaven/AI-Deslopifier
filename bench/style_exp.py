"""Test the style engine variants on ZeroGPT.

    python bench/style_exp.py --examples bench/control [--models dyna-supreme mistral-small3.2]

For each sample in bench/out/*.original.txt and each model:
  style@1x0.8      one candidate at temperature 0.8 (ablation: examples only)
  style@4          best of 4 at temperature 1.15, min_p 0.08, least predictable kept
  style@4+rules    the same, then a light rule-based paraphrase
It also scores each candidate's mean log-prob, to check whether "less predictable to
our model" lines up with "less AI to ZeroGPT". Results: bench/style/results.json.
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
from deslopifier.paraphrase import Paraphraser  # noqa: E402
from deslopifier.rules import strip_tells  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402
from deslopifier.style import StyleFilter, load_examples  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "style"


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=str(HERE / "control"))
    ap.add_argument("--models", nargs="*", default=["dyna-supreme"])
    ap.add_argument("--only", nargs="*")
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
    results: dict = {}

    async def record(sample, variant, text, extra=None):
        safe = re.sub(r"[^A-Za-z0-9._+@-]+", "_", variant)
        (OUT / f"{sample}__{safe}.txt").write_text(text, encoding="utf-8")
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:
            score = None
            print(f"  ! {sample}/{variant}: {exc}")
        results.setdefault(sample, {})[variant] = {"zerogpt": score, "words": len(text.split()),
                                                   **(extra or {})}
        print(f"  {sample:<20} {variant:<40} zerogpt={'-' if score is None else f'{score:.0%}'}"
              f" {extra or ''}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    try:
        for model in args.models:
            llm = OllamaClient(model, settings.ollama_host, settings.timeout_s, think=False)
            try:
                for s, text in samples.items():
                    base = strip_tells(text)
                    one = StyleFilter(llm, examples, candidates=1, temperature=0.8, min_p=None,
                                      seed=1)
                    await record(s, f"{model}|style@1x0.8", await one.apply(base))
                    best = StyleFilter(llm, examples, candidates=4, seed=2)
                    out = await best.apply(base)
                    await record(s, f"{model}|style@4", out, best.last_choice)
                    await record(s, f"{model}|style@4+rules",
                                 Paraphraser(seed=3, intensity=0.5).rewrite(out))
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
        await get_browser(settings).aclose()

    variants = sorted({v for r in results.values() for v in r})
    print("\nZeroGPT AI score (lower is better):")
    print(f"{'variant':<42}" + "".join(f"{k[:10]:>11}" for k in samples) + "     avg   passed")
    for v in variants:
        vals = [results[k].get(v, {}).get("zerogpt") for k in samples]
        got = [x for x in vals if x is not None]
        avg = sum(got) / len(got) if got else None
        passed = sum(1 for x in got if x < settings.threshold)
        print(f"{v:<42}" + "".join(f"{'-' if x is None else f'{x:.0%}':>11}" for x in vals)
              + f"  {'-' if avg is None else f'{avg:.0%}':>6}   {passed}/{len(got)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
