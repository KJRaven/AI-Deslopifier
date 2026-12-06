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
hybrid (default test variant): each sentence of the FULL text is swapped for its
                  nearest human sentence only if cosine >= threshold (0.85/0.8/0.75/0.7),
                  the rest kept, then a light rule paraphrase. Shows how many human
                  sentences ZeroGPT needs, and what that costs in meaning.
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
from deslopifier.paraphrase import Paraphraser, _is_structural  # noqa: E402
from deslopifier.restructure import extract_core  # noqa: E402
from deslopifier.text_stats import split_sentences  # noqa: E402

HERE = Path(__file__).parent
CORPUS = HERE / "corpus"
OUT = HERE / "mosaic"
ROWS = "https://datasets-server.huggingface.co/rows"
DATASET = "corbt/enron-emails"

_BAD = re.compile(r"(@|https?://|www\.|-{3,}|={3,}|_{3,}|\*{3,}|^>|Original Message|"
                  r"Forwarded by|\bcc:|\bSubject:|\bFrom:|\bTo:|\bSent:|\d{1,2}/\d{1,2}/\d{2,4}|"
                  r"\.(?:doc|xls|pdf)\b|Enron)", re.IGNORECASE)
_BAD_CASED = re.compile(r"\b(?:AM|PM|ECT|HOU|ENA|EES|EOL)\b")


def _body_field(row: dict) -> str:
    for k in ("body", "text", "content", "message"):
        if isinstance(row.get(k), str):
            return row[k]
    strings = [v for v in row.values() if isinstance(v, str)]
    return max(strings, key=len) if strings else ""


_OK_CAPS = {"I", "I'm", "I'll", "I've", "I'd", "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May",
            "June", "July", "August", "September", "October", "November", "December", "OK"}


def _has_names(sentence: str) -> bool:
    """Capitalised words after the first are usually people, firms or systems; leave
    those sentences out so no real person's details get mixed into new text."""
    return any(w[:1].isupper() and w.strip(".,;:!?'\"()") not in _OK_CAPS
               for w in sentence.split()[1:])


def clean_sentences(body: str) -> list[str]:
    # Stop at quoted or forwarded material.
    body = re.split(r"\n-+ ?(?:Original|Forwarded)|\n>|\nFrom: ", body)[0]
    lines = [l.strip() for l in body.splitlines() if l.strip() and not _is_structural(l)]
    out = []
    for s in split_sentences(" ".join(lines)):
        s = re.sub(r"\s+", " ", s).strip()
        n = len(s.split())
        if (6 <= n <= 30 and not _BAD.search(s) and not _BAD_CASED.search(s) and s[:1].isupper() and s[-1:] in ".?!"
                and not _has_names(s)):
            out.append(s)
    return out


async def build(args, settings: Settings) -> int:
    import numpy as np
    CORPUS.mkdir(exist_ok=True)
    sentences: list[str] = []
    seen = set()
    async with httpx.AsyncClient(timeout=60) as http:
        total = args.emails
        try:
            info = (await http.get("https://datasets-server.huggingface.co/size",
                                   params={"dataset": DATASET})).json()
            total = int(info["size"]["dataset"]["num_rows"])
        except Exception as exc:
            print(f"  ! size lookup failed ({exc}); reading from the start")
        # Spread the pages over the whole dataset: neighbouring rows repeat a lot.
        pages = max(1, args.emails // 100)
        stride = max(100, (total - 100) // pages)
        for offset in range(0, pages * stride, stride):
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
            print(f"  page at {offset}: {len(sentences)} sentences", flush=True)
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
    arr = np.asarray(vecs, dtype=np.float32)[:, : args.dims]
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
        q = np.asarray(await llm.embed(texts), dtype=np.float32)[:, : emb.shape[1]]
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        idx = np.argsort(-(q @ emb.T), axis=1)[:, :k]
        return [[sentences[j] for j in row] for row in idx]

    async def nearest_scored(texts: list[str]) -> list[tuple[str, float]]:
        out = []
        for i in range(0, len(texts), 32):
            q = np.asarray(await llm.embed(texts[i:i + 32]), dtype=np.float32)[:, : emb.shape[1]]
            q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
            sims = q @ emb.T
            best = np.argmax(sims, axis=1)
            out.extend((sentences[j], float(sims[r, j])) for r, j in enumerate(best))
        return out

    async def hybrid(text: str, t: float, seed: int) -> tuple[str, float]:
        """Swap a sentence for its nearest human sentence only when the match is
        close (cosine >= t); keep the rest, then a light rule-based paraphrase."""
        paras = text.strip().split("\n\n")
        swapped = total = 0
        out_paras = []
        for para in paras:
            lines = para.split("\n")
            if all(_is_structural(l) for l in lines):
                out_paras.append(para)
                continue
            sents = split_sentences(" ".join(l.strip() for l in lines if not _is_structural(l)))
            if not sents:
                out_paras.append(para)
                continue
            matches = await nearest_scored(sents)
            new = []
            for snt, (human, sim) in zip(sents, matches):
                total += 1
                if sim >= t:
                    new.append(human)
                    swapped += 1
                else:
                    new.append(snt)
            head = [l for l in lines if _is_structural(l) and lines.index(l) == 0]
            tail = [l for l in lines if _is_structural(l) and lines.index(l) > 0]
            out_paras.append("\n".join(head + [" ".join(new)] + tail))
        result = Paraphraser(seed=seed, intensity=0.5).rewrite("\n\n".join(out_paras))
        return result, (swapped / total if total else 0.0)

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
            if "hybrid" in args.variants:
                for t in args.thresholds:
                    out, frac = await hybrid(text, t, seed=int(t * 100))
                    await record(name, f"hybrid{t:.2f}", text, out)
                    results[name][f"hybrid{t:.2f}"]["swapped"] = round(frac, 2)
                    print(f"      swapped {frac:.0%} of sentences", flush=True)
            if not {"mosaic", "fit"} & set(args.variants):
                continue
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
            if "mosaic" in args.variants:
                await record(name, "mosaic", text, plain)
            if "fit" not in args.variants:
                continue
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

    variants = sorted({v for r in results.values() for v in r})
    print("\nsample                " + "".join(f"{v:>14}" for v in variants))
    for name, r in results.items():
        cells = [r.get(v, {}) for v in variants]
        print(f"{name:<22}" + "".join(
            f"{('-' if c.get('zerogpt') is None else format(c['zerogpt'], '.0%')) + ('/' + format(c['swapped'], '.0%') if 'swapped' in c else ''):>14}"
            for c in cells))
    print("(hybrid cells: ZeroGPT score / share of sentences swapped for human ones)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "test"])
    ap.add_argument("--emails", type=int, default=20000)
    ap.add_argument("--max-sentences", type=int, default=60000)
    ap.add_argument("--dims", type=int, default=1024,
                    help="keep the first N embedding dimensions (Qwen3 embeddings are "
                         "trained to allow this) to keep the index small")
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.85, 0.8, 0.75, 0.7])
    ap.add_argument("--variants", nargs="*", default=["hybrid"],
                    help="mosaic, fit, hybrid")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    settings = Settings.from_env()
    return asyncio.run(build(args, settings) if args.step == "build" else test(args, settings))


if __name__ == "__main__":
    sys.exit(main())
