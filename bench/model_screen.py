"""Screen installed models: whose wording does ZeroGPT miss?

    python bench/model_screen.py [--models m1 m2 ...]

The ablation showed dyna-supreme's wording is flagged even on human emails. Other
model families may leave a weaker fingerprint. For each model:
  human/<email>+reword        reword 3 known-human emails (all 0% as-is)
  <ai email>+restructure      restructure 2 AI emails (notes -> short message)
A model whose rewords stay near 0% is worth building on. Reloads dyna-supreme at
the end. Results: bench/screen/results.json.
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
from deslopifier.restructure import RestructureFilter  # noqa: E402
from deslopifier.rules import strip_tells  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402
from deslopifier.style import load_examples  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "screen"
DEFAULT_MODELS = [
    "llama3:8b-instruct-q5_K_M",
    "mistral-small3.2:latest",
    "milkey/Seed-OSS-36B-Instruct:q4_K_M",
    "huihui_ai/Qwen3.8-abliterated:latest",
    "hf.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-MTP-GGUF:Q6_K",
    "dyna-code:latest",
    "dyna-test:latest",
    "deepseek-r1:70b-llama-distill-q4_K_M",
]
REWORD = ("Rewrite the email the user gives you in your own words. Keep every fact. "
          "Output only the email.")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    args = ap.parse_args()
    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    humans = sorted((HERE / "control").glob("*.txt"))[:3]
    ais = ["email-meeting-move", "email-client-delay"]
    examples = load_examples(HERE / "control")
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    results: dict = {}

    async def record(model, item, text):
        safe = re.sub(r"[^A-Za-z0-9._+@-]+", "_", f"{model}__{item}")
        (OUT / f"{safe}.txt").write_text(text, encoding="utf-8")
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:
            score = None
            print(f"  ! {model}/{item}: {exc}")
        results.setdefault(model, {})[item] = {"zerogpt": score, "words": len(text.split())}
        print(f"  {model[:48]:<48} {item:<28} zerogpt={'-' if score is None else f'{score:.0%}':>5}"
              f"  words {len(text.split())}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    try:
        for model in args.models:
            llm = OllamaClient(model, settings.ollama_host, settings.timeout_s, think=False)
            try:
                for h in humans:
                    out = await llm.complete(REWORD, h.read_text(encoding="utf-8").strip(),
                                             temperature=0.7)
                    await record(model, f"human/{h.stem}+reword", out.strip())
                for a in ais:
                    text = (HERE / "out" / f"{a}.original.txt").read_text(encoding="utf-8")
                    f = RestructureFilter(llm, examples, candidates=1, seed=4)
                    await record(model, f"{a}+restructure", await f.apply(strip_tells(text)))
            except Exception as exc:
                print(f"  ! {model}: {exc}")
            finally:
                await llm.aclose()
    finally:
        back = OllamaClient("dyna-supreme", settings.ollama_host, settings.timeout_s, think=False)
        try:
            await back.complete("Reply with OK.", "ping", temperature=0)
        except Exception as exc:
            print(f"! could not reload dyna-supreme: {exc}")
        await back.aclose()
        await get_browser(settings).aclose()

    items = sorted({i for r in results.values() for i in r})
    print("\nmodel" + " " * 44 + "".join(f"{i[:14]:>16}" for i in items) + "   avg")
    for m, r in results.items():
        vals = [r.get(i, {}).get("zerogpt") for i in items]
        got = [v for v in vals if v is not None]
        avg = sum(got) / len(got) if got else None
        print(f"{m[:48]:<49}" + "".join(f"{'-' if v is None else f'{v:.0%}':>16}" for v in vals)
              + f"  {'-' if avg is None else f'{avg:.0%}':>5}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
