"""Step 4 benchmark: generate AI samples, deslopify them, score before and after.

Run on a machine that can reach Ollama and the detector websites:

    python bench/run_bench.py                 # all topics
    python bench/run_bench.py --only email-meeting-move --rounds 3

Writes bench/out/<id>.original.txt, <id>.rewritten.txt and bench/out/report.json,
and prints a summary table. Samples are generated once with the configured model
and reused on later runs, so tuning compares like with like.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.llm import OllamaClient  # noqa: E402
from deslopifier.server import build_detectors, get_browser, run_deslopify  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "out"
GEN_SYSTEM = "You are a helpful assistant."


async def ensure_sample(llm: OllamaClient, topic: dict) -> str:
    path = OUT / f"{topic['id']}.original.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = await llm.complete(GEN_SYSTEM, topic["prompt"], temperature=0.7)
    path.write_text(text, encoding="utf-8")
    return text


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--rounds", type=int)
    args = ap.parse_args()

    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    topics = json.loads((HERE / "topics.json").read_text())
    if args.only:
        topics = [t for t in topics if t["id"] in args.only]

    llm = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                       embed_model=settings.embed_model, think=settings.think)
    report = []
    try:
        for t in topics:
            original = await ensure_sample(llm, t)
            start = time.monotonic()
            res = await run_deslopify(original, settings, args.rounds, True, include_history=True)
            (OUT / f"{t['id']}.rewritten.txt").write_text(res["text"], encoding="utf-8")
            for i, txt in enumerate(res["history"], 1):
                (OUT / f"{t['id']}.round{i}.txt").write_text(txt, encoding="utf-8")
            first, last = res["scores"][0], res["scores"][-1]
            row = {
                "id": t["id"],
                "words": len(original.split()),
                "before": {s["detector"]: s["ai_probability"] for s in first},
                "after_each_round": [{s["detector"]: s["ai_probability"] for s in r}
                                     for r in res["scores"]],
                "passed": res["passed"],
                "rounds": res["rounds"],
                "rejected_passes": [p for p in res["passes"] if not p["accepted"]],
                "passes": res["passes"],
                "seconds": round(time.monotonic() - start),
            }
            report.append(row)
            print(f"{t['id']:<22} {row['words']:>5}w  before {fmt(first)}  "
                  f"after {fmt(last)}  passed={res['passed']}  rounds={res['rounds']}  "
                  f"{row['seconds']}s", flush=True)
            (OUT / "report.json").write_text(json.dumps(report, indent=2))
    finally:
        await llm.aclose()
        await get_browser(settings).aclose()
    passed = sum(1 for r in report if r["passed"])
    print(f"\n{passed}/{len(report)} passed (threshold {settings.threshold:.0%})")
    return 0


def fmt(scores: list[dict]) -> str:
    return " ".join(f"{s['detector']}={s['ai_probability']:.0%}" for s in scores)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
