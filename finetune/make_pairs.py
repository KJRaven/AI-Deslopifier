"""Turn your messages into training pairs: (AI-style draft -> your real wording).

    python finetune/make_pairs.py --model dyna-supreme --host http://192.168.1.200:11434

For each message in finetune/data/messages.jsonl a local Ollama model writes the
same message the way a polished AI assistant would. That draft becomes the input and
your original becomes the target, so the fine-tuned model learns to turn AI drafts
into your wording, which is exactly the job it does in the deslopifier.

--mode notes writes terse bullet notes instead of a draft (teaches "notes -> your
message"); --mode both writes one of each per message.

Writes finetune/data/train.jsonl and finetune/data/test.jsonl in the conversational
prompt-completion format TRL expects. Messages are split before pairing, so no test
message is ever seen in training. Safe to stop and rerun: finished drafts are cached
in finetune/data/drafts.jsonl. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voice_prompt import SYSTEM  # noqa: E402

DRAFT_PROMPT = (
    "Here is a message someone wrote. Write the same message again the way a helpful, "
    "polished AI assistant would write it if asked to draft it: clear structure, "
    "complete sentences, friendly professional tone. Keep every fact, name, number, "
    "date and request, and add no new facts. Reply with the message only.\n\n"
    "Message:\n{text}"
)
NOTES_PROMPT = (
    "Here is a message someone wrote. Write short, neutral bullet notes of what it "
    "says: who it is to if clear, the point, every fact, name, number, date and "
    "request. No wording from the original beyond names and numbers. Reply with the "
    "notes only.\n\nMessage:\n{text}"
)


def ollama_chat(host: str, model: str, prompt: str, timeout: float) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.7},
    }
    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = json.loads(resp.read())["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def to_example(source: str, target: str, meta: dict) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": source},
        ],
        "completion": [{"role": "assistant", "content": target}],
        **meta,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("finetune/data"))
    ap.add_argument("--model", default="dyna-supreme")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--mode", choices=["draft", "notes", "both"], default="draft")
    ap.add_argument("--test-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args(argv)

    messages = [json.loads(l) for l in (args.data / "messages.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not messages:
        print("No messages. Run collect.py first.")
        return 1

    cache_path = args.data / "drafts.jsonl"
    cache: dict[tuple[str, str], str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[(row["id"], row["kind"])] = row["source"]

    kinds = ["draft", "notes"] if args.mode == "both" else [args.mode]
    todo = [(m, k) for m in messages for k in kinds if (m["id"], k) not in cache]
    print(f"{len(messages)} messages, {len(todo)} drafts to write with {args.model}")
    with cache_path.open("a", encoding="utf-8") as fh:
        for i, (msg, kind) in enumerate(todo, 1):
            prompt = (DRAFT_PROMPT if kind == "draft" else NOTES_PROMPT).format(text=msg["text"])
            try:
                source = ollama_chat(args.host, args.model, prompt, args.timeout)
            except Exception as exc:  # keep going; a rerun retries the failures
                print(f"  ! {msg['id']} {kind}: {exc}")
                continue
            cache[(msg["id"], kind)] = source
            fh.write(json.dumps({"id": msg["id"], "kind": kind, "source": source}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    ids = [m["id"] for m in messages]
    random.Random(args.seed).shuffle(ids)
    n_test = max(1, round(len(ids) * args.test_fraction))
    test_ids = set(ids[:n_test])

    counts = {"train": 0, "test": 0}
    files = {split: (args.data / f"{split}.jsonl").open("w", encoding="utf-8") for split in counts}
    try:
        for msg in messages:
            split = "test" if msg["id"] in test_ids else "train"
            for kind in kinds:
                source = cache.get((msg["id"], kind))
                if not source:
                    continue
                ex = to_example(source, msg["text"], {"id": msg["id"], "kind": kind})
                files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
                counts[split] += 1
    finally:
        for fh in files.values():
            fh.close()
    print(f"Wrote {counts['train']} training and {counts['test']} test pairs to {args.data}")
    missing = len(messages) * len(kinds) - sum(counts.values())
    if missing:
        print(f"{missing} drafts failed; rerun to retry them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
