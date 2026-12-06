"""Human-sentence mosaic: rebuild an AI email out of real human sentences.

    pip install numpy            # once
    python bench/mosaic.py build [--emails 3000]   # fetch + embed a human corpus
    python bench/mosaic.py test                    # score mosaics on ZeroGPT

The ablation showed ZeroGPT flags the *wording* a chat model produces, even on
human emails. So this tries keeping the words human: every sentence in the
output comes from a real pre-2002 work email (Hugging Face corbt/enron-emails).

build: downloads emails through the public datasets-server API, splits bodies
       into clean sentences (6-30 words, no quotes, URLs, addresses or headers),
       embeds them with the configured embedding model, and saves
       bench/corpus/sentences.json + embeddings.npy.
test:  for each AI email in bench/out (and the cut-down extract of each long text):
  mosaic          each sentence of the cut-down text replaced by its nearest human
                  sentence (no model; meaning will be loose)
  mosaic+fit      the chat model picks, for each point, one of the 5 nearest human
                  sentences and may change only names, numbers, dates and a few
                  nouns, so the wording stays human
  Each is scored on ZeroGPT with its embedding similarity to the original.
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
from deslopifier.paraphrase import _is_structural  # noqa: E402
from deslopifier.restructure import extract_core  # noqa: E402
from deslopifier.text_stats import split_sentences  # noqa: E402

HERE = Path(__file__).parent
CORPUS = HERE / "corpus"
OUT = HERE / "mosaic"
ROWS = "https://datasets-server.huggingface.co/rows"
DATASET = "corbt/enron-emails"

_BAD = re.compile(r"(@|https?://|www\.|-{3,}|={3,}|_{3,}|\*{3,}|^>|Original Message|"
                  r"Forwarded by|\bcc:|\bSubject:|\bFrom:|\bTo:|\bSent:|\d{1,2}/\d{1,2}/\d{2,4}|"
                  r"\b(?:AM|PM)\b|\.(?:doc|xls|pdf)\b|Enron|ECT|HOU|ENA|EES)", re.IGNORECASE)


def _body_field(row: dict) -> str:
    for k in ("body", "text", "content", "message"):
        if isinstance(row.get(k), str):
            return row[k]
    strings = [v for v in row.values() if isinstance(v, str)]
    return max(strings, key=len) if strings else ""


def clean_sentences(body: str) -> list[str]:
    # Stop at quoted or forwarded material.
    body = re.split(r"\n-+ ?(?:Original|Forwarded)|\n>|\nFrom: ", body)[0]
    lines = [l.strip() for l in body.splitlines() if l.strip() and not _is_structural(l)]
    out = []
    for s in split_sentences(" ".join(lines)):
        s = re.sub(r"\s+", " ", s).strip()
        n = len(s.split())
        if 6 <= n <= 30 and not _BAD.search(s) and s[:1].isupper() and s[-1:] in ".?!":
            out.append(s)
    return out


async def build(args, settings: Settings) -> int:
    import numpy as np
    CORPUS.mkdir(exist_ok=True)
    sentences: list[str] = []
    seen = set()
    async with httpx.AsyncClient(timeout=60) as http:
        for offset in range(0, args.emails, 100):
            r = await http.get(ROWS, params={"dataset": DATASET, "config": "default",
                                             "split": "train", "offset": offset, "length": 100})
            if r.status_code != 200:
                print(f"  ! rows offset {offset}: HTTP {r.status_code} {r.text[:200]}")
                break
            for item in r.json().get("rows", []):
                for s in clean_sentences(_body_field(item["row"])):
                    key = s.lower()
                    if key not in seen:
                        seen.add(key)
                        sentences.append(s)
            print(f"  fetched {offset + 100} emails, {len(sentences)} sentences", flush=True)
    sentences = sentences[: args.max_sentences]
    llm = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                       embed_model=settings.embed_model, think=False)
    vecs = []
    try:
        for i in range(0, len(sentences), 64):
            vecs.extend(await llm.embed(sentences[i:i + 64]))
            if i % 1280 == 0:
                print(f"  embedded {i + 64}/{len(sentences)}", flush=True)
    finally:
        await llm.aclose()
    arr = np.asarray(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    np.save(CORPUS / "embeddings.npy", arr)
    (CORPUS / "sentences.json").write_text(json.dumps(sentences), encoding="utf-8")
    print(f"saved {len(sentences)} sentences, dim {arr.shape[1]}")
    return 0


FIT_SYSTEM = (
    "You assemble a short message out of sentences real people wrote. For each "
    "numbered POINT you get up to 5 CANDIDATE sentences. For each point pick the one "
    "candidate that can best carry it and copy it, changing as few words as possible: "
    "only swap names, numbers, dates, times, places and at most two other words so it "
    "fits the point. Never rephrase a candidate in your own words. You may drop a point "
    "if no candidate fits. Keep the GREETING first and the SIGN-OFF last if given. Join "
    "the sentences into one or two paragraphs. Output only the message."
)


async def test(args, settings: Settings) -> int:
    import numpy as np
    from deslopifier.server import build_detectors, get_browser
    sentences = json.loads((CORPUS / "sentences.json").read_text(encoding="utf-8"))
    emb = np.load(CORPUS / "embeddings.npy")
    OUT.mkdir(exist_ok=True)
    samples = {p.name.split(".")[0]: p.read_text(encoding="utf-8")
               for p in sorted((HERE / "out").glob("*.original.txt"))}
    if args.only:
        samples = {k: v for k, v in samples.items() if k in args.only}
    llm = OllamaClient(settings.model, settings.ollama_host, settings.timeout_s,
                       embed_model=settings.embed_model, think=False)
    zerogpt = [d for d in build_detectors(settings) if d.name == "zerogpt"][0]
    results: dict = {}

    async def nearest(texts: list[str], k: int) -> list[list[str]]:
        q = np.asarray(await llm.embed(texts), dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        idx = np.argsort(-(q @ emb.T), axis=1)[:, :k]
        return [[sentences[j] for j in row] for row in idx]

    async def record(name, variant, original, text):
        (OUT / f"{name}__{variant}.txt").write_text(text, encoding="utf-8")
        check = await MeaningCheck(llm, min_similarity=0.0, min_name_recall=0.0,
                                   min_number_recall=0.0, max_length_change=None
                                   ).check(original, text)
        try:
            score = (await zerogpt.score(text)).ai_probability
        except Exception as exc:
            score = None
            print(f"  ! {name}/{variant}: {exc}")
        results.setdefault(name, {})[variant] = {"zerogpt": score, "words": len(text.split()),
                                                 "similarity": check.similarity}
        sim = "-" if check.similarity is None else f"{check.similarity:.2f}"
        print(f"  {name:<20} {variant:<12} zerogpt={'-' if score is None else f'{score:.0%}':>5}"
              f"  words {len(original.split())}->{len(text.split())}  sim {sim}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    try:
        for name, text in samples.items():
            core = extract_core(text, keep_ratio=0.4)
            paras = core.split("\n\n")
            head = [p for p in paras if all(_is_structural(l) for l in p.splitlines())
                    and paras.index(p) == 0]
            tail = [p for p in paras if all(_is_structural(l) for l in p.splitlines())
                    and paras.index(p) > 0]
            prose = " ".join(p for p in paras if p not in head and p not in tail)
            points = split_sentences(prose)[:10]
            if not points:
                continue
            cands = await nearest(points, 5)
            plain = "\n\n".join(head + [" ".join(c[0] for c in cands)] + tail)
            await record(name, "mosaic", text, plain)
            prompt = ""
            if head:
                prompt += "GREETING: " + " / ".join(head) + "\n"
            for i, (p, c) in enumerate(zip(points, cands), 1):
                prompt += f"\nPOINT {i}: {p}\n" + "".join(f"  CANDIDATE: {s}\n" for s in c)
            if tail:
                prompt += "\nSIGN-OFF: " + " / ".join(tail) + "\n"
            fit = _strip_preamble(await llm.complete(FIT_SYSTEM, prompt, temperature=0.3))
            await record(name, "mosaic+fit", text, fit)
    finally:
        await llm.aclose()
        await get_browser(settings).aclose()

    print("\nsample                 mosaic   mosaic+fit")
    for name, r in results.items():
        cells = [r.get(v, {}).get("zerogpt") for v in ("mosaic", "mosaic+fit")]
        print(f"{name:<22}" + "".join(f"{'-' if c is None else f'{c:.0%}':>9}" for c in cells))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "test"])
    ap.add_argument("--emails", type=int, default=3000)
    ap.add_argument("--max-sentences", type=int, default=12000)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    settings = Settings.from_env()
    return asyncio.run(build(args, settings) if args.step == "build" else test(args, settings))


if __name__ == "__main__":
    sys.exit(main())
