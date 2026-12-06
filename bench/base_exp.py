"""Base-model test: write from notes by document continuation, not chat.

    python bench/base_exp.py [--models llama3.1:8b-text-q8_0] [--tries 3]

Chat models' wording is what ZeroGPT flags (even on human emails they reword). A
base (pretrained, non-chat) model has never been tuned to answer like an
assistant; it just continues documents. So the prompt is a document: a few real
human emails, each preceded by short notes on what it says, and then the notes
for our AI text with the email left for the model to continue.

1. dyna-supreme (chat) writes notes for 4 human control emails and for each AI
   sample (main point and the strongest specifics, as in the restructure engine).
2. The base model continues the document through /api/generate with raw=true
   (no chat template), at temperature 0.9. Up to --tries continuations per sample;
   each is scored on ZeroGPT and the loop stops at the first pass.
Results: bench/base/results.json and one .txt per try.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.filters import _strip_preamble  # noqa: E402
from deslopifier.llm import OllamaClient  # noqa: E402
from deslopifier.meaning import MeaningCheck  # noqa: E402
from deslopifier.restructure import NOTES_SYSTEM  # noqa: E402
from deslopifier.rules import strip_tells  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "base"
SEP = "\n\n=====\n\n"


async def generate_raw(host: str, model: str, prompt: str, temperature: float,
                       num_predict: int, timeout: float) -> str:
    async with httpx.AsyncClient(timeout=timeout) as http:
        r = await http.post(host.rstrip("/") + "/api/generate", json={
            "model": model, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": temperature, "top_p": 0.95,
                        "num_predict": num_predict, "stop": ["=====", "NOTES:"]},
        })
        r.raise_for_status()
        return r.json().get("response", "")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["llama3.1:8b-text-q8_0"])
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--shots", type=int, default=4)
    args = ap.parse_args()
    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    chat = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                        embed_model=settings.embed_model, think=False)

    async def notes(text: str) -> str:
        n, _ = await chat.chat(NOTES_SYSTEM.format(k=3), "DRAFT:\n" + text, temperature=0.3)
        return _strip_preamble(n)

    humans = [p.read_text(encoding="utf-8").strip()
              for p in sorted((HERE / "control").glob("*.txt"))[: args.shots]]
    samples = {p.name.split(".")[0]: p.read_text(encoding="utf-8")
               for p in sorted((HERE / "out").glob("*.original.txt"))}
    if args.only:
        samples = {k: v for k, v in samples.items() if k in args.only}
    cache = OUT / "notes.json"
    note_cache = json.loads(cache.read_text()) if cache.exists() else {}
    for i, h in enumerate(humans):
        if f"human{i}" not in note_cache:
            note_cache[f"human{i}"] = await notes(h)
    for name, text in samples.items():
        if name not in note_cache:
            note_cache[name] = await notes(strip_tells(text))
    cache.write_text(json.dumps(note_cache, indent=2))
    shots = SEP.join(f"NOTES:\n{note_cache[f'human{i}']}\n\nEMAIL AS SENT:\n{h}"
                     for i, h in enumerate(humans))
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    results: dict = {}
    try:
        for model in args.models:
            for name, text in samples.items():
                prompt = f"{shots}{SEP}NOTES:\n{note_cache[name]}\n\nEMAIL AS SENT:\n"
                budget = min(700, int(len(text.split()) * 0.8) + 80)
                for t in range(args.tries):
                    try:
                        out = (await generate_raw(settings.ollama_host, model, prompt, 0.9,
                                                  budget, settings.timeout_s)).strip()
                    except Exception as exc:
                        print(f"  ! {model}/{name}: {exc}")
                        break
                    safe = re.sub(r"[^A-Za-z0-9._+@-]+", "_", f"{model}__{name}__{t}")
                    (OUT / f"{safe}.txt").write_text(out, encoding="utf-8")
                    if not out:
                        continue
                    check = await MeaningCheck(chat, min_similarity=0.0, min_name_recall=0.0,
                                               min_number_recall=0.0, max_length_change=None
                                               ).check(text, out)
                    try:
                        score = (await zerogpt.score(out)).ai_probability
                    except Exception as exc:
                        print(f"  ! zerogpt {name}: {exc}")
                        continue
                    results.setdefault(model, {}).setdefault(name, []).append(
                        {"zerogpt": score, "words": len(out.split()),
                         "similarity": check.similarity})
                    sim = "-" if check.similarity is None else f"{check.similarity:.2f}"
                    print(f"  {model[:28]:<28} {name:<20} try {t + 1} zerogpt={score:.0%}"
                          f"  words {len(text.split())}->{len(out.split())}  sim {sim}",
                          flush=True)
                    (OUT / "results.json").write_text(json.dumps(results, indent=2))
                    if score < settings.threshold:
                        break
    finally:
        back = OllamaClient("dyna-supreme", settings.ollama_host, settings.timeout_s, think=False)
        try:
            await back.complete("Reply with OK.", "ping", temperature=0)
        except Exception as exc:
            print(f"! could not reload dyna-supreme: {exc}")
        await back.aclose()
        await chat.aclose()
        await get_browser(settings).aclose()
    print("\nmodel / sample: best ZeroGPT score over tries")
    for model, r in results.items():
        passed = sum(1 for v in r.values() if min(x["zerogpt"] for x in v) < settings.threshold)
        print(f"{model}: passed {passed}/{len(r)}")
        for name, v in r.items():
            print(f"  {name:<22} best {min(x['zerogpt'] for x in v):.0%}  tries {len(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
