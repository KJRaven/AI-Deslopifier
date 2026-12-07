"""Checks for the voice fine-tuning helpers (no GPU, model or network needed)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FT = Path(__file__).resolve().parents[1] / "finetune"
sys.path.insert(0, str(FT))

import collect  # noqa: E402
import make_pairs  # noqa: E402
from voice_prompt import SYSTEM  # noqa: E402


def test_clean_cuts_quoted_reply_and_signature():
    raw = (
        "hey, can we push friday to 3? traffic is mad\n\n"
        "Sent from my iPhone\n"
        "On Tue, 3 Dec 2026 at 10:00, Sam <sam@example.com> wrote:\n"
        "> Friday at 2 works?\n"
    )
    assert collect.clean(raw, []) == "hey, can we push friday to 3? traffic is mad"


def test_clean_custom_signature_and_quote_lines():
    raw = "ok sounds good\n> old stuff\nsee you then\nCheers,\nK"
    assert collect.clean(raw, ["Cheers,"]) == "ok sounds good\nsee you then"


def test_collect_txt_split_dedupe_and_length(tmp_path):
    words = " ".join(["word"] * 20)
    (tmp_path / "a.txt").write_text(f"{words} one\n---\n{words} one\n===\ntoo short\n", encoding="utf-8")
    out = tmp_path / "messages.jsonl"
    assert collect.main([str(tmp_path), "--out", str(out)]) == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["text"].endswith("one")


def test_collect_eml_filters_sender(tmp_path):
    body = " ".join(["text"] * 20)
    for name, sender in (("mine.eml", "me@example.com"), ("theirs.eml", "other@example.com")):
        (tmp_path / name).write_text(
            f"From: {sender}\nTo: x@example.com\nSubject: hi\n"
            f"Content-Type: text/plain; charset=utf-8\n\n{body} {name}\n",
            encoding="utf-8",
        )
    out = tmp_path / "m.jsonl"
    collect.main([str(tmp_path), "--out", str(out), "--from", "me@example.com"])
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["text"].split()[-1] for r in rows] == ["mine.eml"]


def test_make_pairs_splits_by_message(tmp_path, monkeypatch):
    msgs = [{"id": f"m{i}", "source": "x", "text": f"message {i}"} for i in range(20)]
    (tmp_path / "messages.jsonl").write_text("\n".join(json.dumps(m) for m in msgs))
    monkeypatch.setattr(make_pairs, "ollama_chat", lambda host, model, prompt, timeout: "DRAFT")
    assert make_pairs.main(["--data", str(tmp_path), "--mode", "both"]) == 0
    train = [json.loads(l) for l in (tmp_path / "train.jsonl").read_text().splitlines()]
    test = [json.loads(l) for l in (tmp_path / "test.jsonl").read_text().splitlines()]
    assert len(train) + len(test) == 40 and len(test) == 4
    assert not {e["id"] for e in train} & {e["id"] for e in test}
    ex = train[0]
    assert ex["prompt"][0] == {"role": "system", "content": SYSTEM}
    assert ex["completion"][0]["content"].startswith("message ")


def test_modelfile_matches_training_prompt():
    modelfile = (FT / "Modelfile").read_text()
    system = re.search(r'^SYSTEM """(.*?)"""', modelfile, re.S | re.M).group(1)
    assert system == SYSTEM
    template = re.search(r'^TEMPLATE """(.*?)"""', modelfile, re.S | re.M).group(1)
    rendered = template.replace("{{ .System }}", SYSTEM).replace("{{ .Prompt }}", "DRAFT")
    train_src = (FT / "train.py").read_text()
    ns: dict = {}
    exec(re.search(r"PROMPT_FORMAT = \(.*?\n\)", train_src, re.S).group(0), ns)
    expected = ns["PROMPT_FORMAT"].format(system=SYSTEM, draft="DRAFT")
    assert rendered.startswith(expected)
