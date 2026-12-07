"""Score the voice model on ZeroGPT, next to your real writing and the AI drafts.

Run on the PC that runs the detector checks (see the main README), from the repo root:

    python finetune/eval_voice.py --model k-voice --limit 10
    python finetune/eval_voice.py --drafts bench/out --only-drafts   # AI samples only

For each held-out pair in finetune/data/test.jsonl it scores three texts:
  you    your real message (shows whether ZeroGPT flags YOUR writing at all)
  draft  the AI-style draft the model was given
  voice  the voice model's rewrite of that draft
With --drafts it also rewrites every *.original.txt / *.txt AI sample in that folder
(bench/out holds the step-4 samples) and scores draft and rewrite.

Writes finetune/out/eval.json and prints pass rates (AI score below the threshold,
DESLOPIFY_THRESHOLD, 20% by default).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.llm import OllamaClient  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402
from voice_prompt import SYSTEM  # noqa: E402


def load_cases(args) -> list[dict]:
    cases: list[dict] = []
    test_path = args.data / "test.jsonl"
    if not args.only_drafts and test_path.exists():
        for line in test_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = json.loads(line)
            if ex.get("kind", "draft") != "draft":
                continue
            draft = next(m["content"] for m in ex["prompt"] if m["role"] == "user")
            cases.append({"id": ex["id"], "you": ex["completion"][0]["content"], "draft": draft})
    if args.drafts:
        files = sorted(args.drafts.glob("*.original.txt")) or sorted(args.drafts.glob("*.txt"))
        for f in files:
            cases.append({"id": f.name, "you": None, "draft": f.read_text(encoding="utf-8").strip()})
    return cases[: args.limit] if args.limit else cases


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="k-voice")
    ap.add_argument("--data", type=Path, default=ROOT / "finetune" / "data")
    ap.add_argument("--drafts", type=Path, help="Folder of AI-written samples to rewrite too.")
    ap.add_argument("--only-drafts", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "finetune" / "out" / "eval.json")
    args = ap.parse_args()

    settings = Settings.from_env()
    cases = load_cases(args)
    if not cases:
        print("Nothing to evaluate: no test.jsonl and no --drafts folder.")
        return 1
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    llm = OllamaClient(args.model, settings.ollama_host, settings.timeout_s)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    try:
        for case in cases:
            case["voice"] = await llm.complete(SYSTEM, case["draft"], temperature=0.8)
            row = {"id": case["id"], "texts": {}, "scores": {}}
            for label in ("you", "draft", "voice"):
                text = case.get(label)
                if not text:
                    continue
                row["texts"][label] = text
                try:
                    row["scores"][label] = (await zerogpt.score(text)).ai_probability
                except Exception as exc:
                    row["scores"][label] = None
                    print(f"  ! {case['id']} {label}: {exc}")
            rows.append(row)
            s = row["scores"]
            print(f"{case['id']:<30} you={pct(s.get('you'))}  draft={pct(s.get('draft'))}  "
                  f"voice={pct(s.get('voice'))}", flush=True)
            args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        await llm.aclose()
        await get_browser(settings).aclose()

    print(f"\nPassed ZeroGPT (AI score < {settings.threshold:.0%}):")
    for label in ("you", "draft", "voice"):
        vals = [r["scores"][label] for r in rows if r["scores"].get(label) is not None]
        if vals:
            passed = sum(v < settings.threshold for v in vals)
            print(f"  {label:<6} {passed}/{len(vals)}   average AI score {sum(vals) / len(vals):.0%}")
    print(f"Texts and scores saved to {args.out}")
    return 0


def pct(x) -> str:
    return "  -" if x is None else f"{x:>3.0%}"


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
