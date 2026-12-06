"""Search test: many light, independent variants per sample; stop at the first pass.

    python bench/search_exp.py [--tries 8] [--only blog-remote-work email-meeting-move]

The restructuring test showed ZeroGPT's verdict on a long text can flip from 100% to
0% after a handful of small edits. So instead of piling edits on edits, this makes
independent variants of each sample and scores them until one passes:
  even tries: extract (keep ratio cycling 0.4 / 0.3 / 0.5) + rule paraphrase, new seed
  odd tries:  rule paraphrase of the full text, new seed
Results (every score tried, and the passing text) go to bench/search/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deslopifier.config import Settings  # noqa: E402
from deslopifier.paraphrase import Paraphraser  # noqa: E402
from deslopifier.restructure import extract_core  # noqa: E402
from deslopifier.server import build_detectors, get_browser  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "search"
RATIOS = [0.4, 0.3, 0.5]


def variant(text: str, t: int) -> tuple[str, str]:
    seed = 1000 + t
    if t % 2 == 0:
        r = RATIOS[(t // 2) % len(RATIOS)]
        return f"extract{r}+rules#{seed}", Paraphraser(seed=seed, intensity=0.7).rewrite(
            extract_core(text, keep_ratio=r))
    return f"rules#{seed}", Paraphraser(seed=seed, intensity=0.8).rewrite(text)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    settings = Settings.from_env()
    OUT.mkdir(exist_ok=True)
    samples = {p.name.split(".")[0]: p.read_text(encoding="utf-8")
               for p in sorted((HERE / "out").glob("*.original.txt"))}
    if args.only:
        samples = {k: v for k, v in samples.items() if k in args.only}
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    results: dict = {}
    try:
        for name, text in samples.items():
            tried = []
            for t in range(args.tries):
                label, out = variant(text, t)
                try:
                    score = (await zerogpt.score(out)).ai_probability
                except Exception as exc:
                    print(f"  ! {name}/{label}: {exc}")
                    continue
                tried.append({"variant": label, "zerogpt": score, "words": len(out.split())})
                print(f"  {name:<20} try {t + 1}: {label:<26} zerogpt={score:.0%} "
                      f"words {len(text.split())}->{len(out.split())}", flush=True)
                if score < settings.threshold:
                    (OUT / f"{name}__pass.txt").write_text(out, encoding="utf-8")
                    break
            results[name] = {"passed": any(x["zerogpt"] < settings.threshold for x in tried),
                             "tries": tried}
            (OUT / "results.json").write_text(json.dumps(results, indent=2))
    finally:
        await get_browser(settings).aclose()
    print("\nsample                passed  tries  best")
    for name, r in results.items():
        best = min((x["zerogpt"] for x in r["tries"]), default=None)
        print(f"{name:<22}{'yes' if r['passed'] else 'no':<8}{len(r['tries']):<7}"
              f"{'-' if best is None else f'{best:.0%}'}")
    print(f"passed {sum(r['passed'] for r in results.values())}/{len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
