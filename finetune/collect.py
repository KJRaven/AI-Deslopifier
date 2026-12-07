"""Gather your own writing into one clean file of messages.

    python finetune/collect.py SOURCE_DIR [SOURCE_DIR ...] --out finetune/data/messages.jsonl

Reads, recursively:
  *.txt    one message per file, or several separated by a line that is just --- or ===
  *.eml    single emails (the plain-text part)
  *.mbox   mailboxes, e.g. Google Takeout "Sent" (use --from to keep only your mail)
  *.jsonl  one JSON object per line; the text is read from --field (default "text")
  *.csv    the text is read from --field (default "text")

Each message is cleaned (quoted replies, "On ... wrote:" blocks, forwarded headers,
signatures and "Sent from my phone" lines removed), filtered by length and
de-duplicated. Writes {"id", "source", "text"} per line and prints a word count.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import email
import email.policy
import hashlib
import json
import mailbox
import re
import sys
from email.utils import parseaddr
from pathlib import Path

# A reply's quoted history starts at one of these lines; everything from there is cut.
REPLY_MARKERS = [
    re.compile(r"^On .{0,200}wrote:\s*$", re.I),
    re.compile(r"^-{2,}\s*Original Message\s*-{2,}", re.I),
    re.compile(r"^-{2,}\s*Forwarded message\s*-{2,}", re.I),
    re.compile(r"^From:\s.+", re.I),  # Outlook-style quoted header block
    re.compile(r"^_{10,}\s*$"),  # Outlook separator line
]
SIG_MARKERS = [
    re.compile(r"^--\s*$"),
    re.compile(r"^Sent from my \w+", re.I),
    re.compile(r"^Get Outlook for", re.I),
]
SPLIT_LINE = re.compile(r"^\s*(---|===)\s*$", re.M)


def clean(text: str, extra_sig: list[str]) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if any(p.match(stripped) for p in REPLY_MARKERS + SIG_MARKERS):
            break
        if any(stripped.startswith(s) for s in extra_sig if s):
            break
        if stripped.startswith(">"):
            continue
        out.append(line.rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def plain_body(msg: email.message.Message) -> str | None:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                try:
                    return part.get_content()
                except Exception:
                    payload = part.get_payload(decode=True) or b""
                    return payload.decode(part.get_content_charset() or "utf-8", "replace")
        return None
    if msg.get_content_type() != "text/plain":
        return None
    try:
        return msg.get_content()
    except Exception:
        payload = msg.get_payload(decode=True) or b""
        return payload.decode(msg.get_content_charset() or "utf-8", "replace")


def from_ok(msg: email.message.Message, senders: list[str]) -> bool:
    if not senders:
        return True
    addr = parseaddr(str(msg.get("From", "")))[1].lower()
    return addr in senders


def read_source(path: Path, args) -> list[str]:
    suffix = path.suffix.lower()
    senders = [s.lower() for s in args.sender]
    if suffix == ".txt":
        return SPLIT_LINE.split(path.read_text(encoding="utf-8", errors="replace"))
    if suffix == ".eml":
        with path.open("rb") as fh:
            msg = email.message_from_binary_file(fh, policy=email.policy.default)
        body = plain_body(msg) if from_ok(msg, senders) else None
        return [body] if body else []
    if suffix == ".mbox":
        texts = []
        for msg in mailbox.mbox(str(path), factory=None):
            msg = email.message_from_bytes(msg.as_bytes(), policy=email.policy.default)
            if from_ok(msg, senders):
                body = plain_body(msg)
                if body:
                    texts.append(body)
        return texts
    if suffix == ".jsonl":
        texts = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                value = json.loads(line).get(args.field)
                if isinstance(value, str):
                    texts.append(value)
        return texts
    if suffix == ".csv":
        with path.open(encoding="utf-8", errors="replace", newline="") as fh:
            return [row[args.field] for row in csv.DictReader(fh) if row.get(args.field)]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("finetune/data/messages.jsonl"))
    ap.add_argument("--from", dest="sender", action="append", default=[],
                    help="Only keep emails sent from this address (repeatable).")
    ap.add_argument("--field", default="text", help="Text field/column for .jsonl and .csv.")
    ap.add_argument("--signature", action="append", default=[],
                    help="A line your signature starts with, e.g. 'Cheers,' (repeatable).")
    ap.add_argument("--min-words", type=int, default=15)
    ap.add_argument("--max-words", type=int, default=1200)
    args = ap.parse_args(argv)

    seen: set[str] = set()
    rows: list[dict] = []
    skipped = {"short": 0, "long": 0, "duplicate": 0}
    for root in args.sources:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            for raw in read_source(path, args):
                text = clean(raw or "", args.signature)
                words = len(text.split())
                if words < args.min_words:
                    skipped["short"] += 1
                    continue
                if words > args.max_words:
                    skipped["long"] += 1
                    continue
                key = hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()
                if key in seen:
                    skipped["duplicate"] += 1
                    continue
                seen.add(key)
                rows.append({"id": f"m{len(rows):05d}", "source": str(path), "text": text})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(len(r["text"].split()) for r in rows)
    print(f"Wrote {len(rows)} messages, {total:,} words, to {args.out}")
    print(f"Skipped: {skipped['short']} too short, {skipped['long']} too long, "
          f"{skipped['duplicate']} duplicates")
    if total < 20_000:
        print("Warning: under 20,000 words. The model will pick up your voice better with more.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
