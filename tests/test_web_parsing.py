import pytest

from deslopifier.detectors.web import build_web_detectors, parse_gptzero, parse_zerogpt, Browser

# Captured from the live pages on 2026-12-05.
ZEROGPT_RESULT = "Your Text is AI/GPT Generated\n\n100%\nAI GPT*\nIn today's fast-paced digital landsc"
ZEROGPT_HUMAN = "Your Text is Human written\n\n4.21%\nAI GPT*\nI went to the shop"
GPTZERO_PAGE = (
    "This text is under 100 words\n\nAI\nGPTZero AI Detection\nModel 5.0b\n"
    "We are highly confident this text was AI generated\nChance this entire text is...\n"
    "AI 100%\nMixed 0%\nHuman 0%\nAI Sentences"
)


def test_parse_zerogpt():
    s = parse_zerogpt(ZEROGPT_RESULT)
    assert s.ai_probability == 1.0
    assert s.detail["label"] == "AI/GPT Generated"
    h = parse_zerogpt(ZEROGPT_HUMAN)
    assert h.ai_probability == pytest.approx(0.0421)
    assert h.detail["label"] == "Human written"


def test_parse_gptzero():
    s = parse_gptzero(GPTZERO_PAGE)
    assert s.ai_probability == 1.0
    assert s.detail["human"] == 0.0
    assert "highly confident" in s.detail["label"]
    mixed = parse_gptzero("AI 10%\nMixed 30%\nHuman 60%")
    assert mixed.ai_probability == pytest.approx(0.4)


def test_parse_returns_none_before_result():
    assert parse_zerogpt("Detect Text Upload File 580/15,000 Characters") is None
    assert parse_gptzero("Enter at least 250 characters to scan") is None


def test_build_web_detectors():
    b = Browser()
    names = [d.name for d in build_web_detectors(["zerogpt", " GPTZero ", ""], b)]
    assert names == ["zerogpt", "gptzero"]
    with pytest.raises(ValueError):
        build_web_detectors(["turnitin"], b)
