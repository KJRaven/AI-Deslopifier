"""Control test: how does ZeroGPT score text we KNOW is human?

Put human-written texts in bench/control/*.txt (for example pre-2002 Enron work
emails), then run:

    python bench/control.py

For each file it scores the original and the rule-based paraphraser's rewrite,
so we learn both ZeroGPT's false-positive rate on this kind of text and whether
the paraphraser makes human text look more or less AI-like.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.paraphrase import Paraphraser  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402

HERE = Path(__file__).parent
SRC = HERE / "control"


async def main() -> int:
    settings = Settings.from_env()
    files = sorted(SRC.glob("*.txt"))
    if not files:
        print(f"No texts in {SRC}")
        return 1
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    rows = []
    try:
        for f in files:
            text = f.read_text(encoding="utf-8").strip()
            rewritten = Paraphraser(seed=11, intensity=1.0).rewrite(text)
            row = {"file": f.name, "words": len(text.split())}
            for label, t in (("human", text), ("paraphrased", rewritten)):
                try:
                    s = await zerogpt.score(t)
                    row[label] = s.ai_probability
                    row[label + "_label"] = (s.detail or {}).get("label")
                except Exception as exc:
                    row[label] = None
                    print(f"  ! {f.name} {label}: {exc}")
            rows.append(row)
            print(f"{f.name:<28} {row['words']:>4}w  human={pct(row['human'])}  "
                  f"paraphrased={pct(row['paraphrased'])}  ({row.get('human_label')})", flush=True)
            (HERE / "control-results.json").write_text(json.dumps(rows, indent=2))
    finally:
        await get_browser(settings).aclose()
    scored = [r for r in rows if r["human"] is not None]
    flagged = sum(1 for r in scored if r["human"] >= settings.threshold)
    print(f"\nHuman texts scored as AI (>= {settings.threshold:.0%}): {flagged}/{len(scored)}")
    if scored:
        print(f"Average AI score, human originals: "
              f"{sum(r['human'] for r in scored) / len(scored):.0%}")
    return 0


def pct(x) -> str:
    return "-" if x is None else f"{x:.0%}"


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
