"""Runs the real Playwright flow against local copies of the detector pages.

Skipped when no Chromium is available. Set DESLOPIFY_TEST_CHROMIUM to a
Chromium binary to run it.
"""

import os
from pathlib import Path

import pytest

from deslopifier.detectors.web import Browser, GPTZeroWeb, ZeroGPTWeb

CHROMIUM = os.environ.get("DESLOPIFY_TEST_CHROMIUM", "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome")
FIX = Path(__file__).parent / "fixtures"
AI_TEXT = ("In today's fast-paced digital landscape, effective communication matters more than ever. " * 4)
HUMAN_TEXT = ("I went to the shop and it was shut, so I came home and made toast instead. " * 4)

pytestmark = pytest.mark.skipif(not Path(CHROMIUM).exists(), reason="no Chromium for browser tests")


@pytest.fixture
async def browser(tmp_path):
    b = Browser(headless=True, profile_dir=tmp_path / "profile", executable_path=CHROMIUM)
    yield b
    await b.aclose()


async def test_zerogpt_flow(browser):
    det = ZeroGPTWeb(browser, timeout_s=10)
    det.url = (FIX / "zerogpt.html").as_uri()
    ai = await det.score(AI_TEXT)
    assert ai.ai_probability == 1.0
    assert ai.detail["flagged"] == [AI_TEXT.split(". ")[0] + "."]
    human = await det.score(HUMAN_TEXT)
    assert human.detail["flagged"] == []
    assert human.ai_probability == pytest.approx(0.035)
    assert human.detail["label"] == "Human written"


async def test_gptzero_flow(browser):
    det = GPTZeroWeb(browser, timeout_s=10)
    det.url = (FIX / "gptzero.html").as_uri()
    assert (await det.score(AI_TEXT)).ai_probability == 1.0
    assert (await det.score(HUMAN_TEXT)).ai_probability == pytest.approx(0.05)
