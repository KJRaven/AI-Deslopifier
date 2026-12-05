"""Detectors that drive the free ZeroGPT and GPTZero web pages with Playwright.

These run on your own computer: they open a real browser, paste the text,
press the site's scan button and read the score off the page. They are slow
(10 to 20 seconds per check) and will break if a site changes its page, so
the selectors and result parsing are kept small and in one place.

Free limits as of December 2026: ZeroGPT takes up to 15,000 characters per
check; GPTZero needs at least 250 characters and gives guests a monthly
credit allowance (about 10,000 words).
"""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from . import DetectorScore


class DetectorError(RuntimeError):
    pass


# ---------- result parsing (pure functions, unit tested) ----------

_ZEROGPT_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*AI GPT", re.IGNORECASE)
_ZEROGPT_LABEL = re.compile(r"Your (?:Text|File) is ([^\n]+)", re.IGNORECASE)


def parse_zerogpt(result_text: str) -> DetectorScore | None:
    m = _ZEROGPT_PCT.search(result_text)
    if not m:
        return None
    label = _ZEROGPT_LABEL.search(result_text)
    return DetectorScore(
        "zerogpt",
        float(m.group(1)) / 100,
        {"label": label.group(1).strip() if label else None},
    )


_GPTZERO_SPLIT = re.compile(
    r"AI\s*(\d+(?:\.\d+)?)%\s*Mixed\s*(\d+(?:\.\d+)?)%\s*Human\s*(\d+(?:\.\d+)?)%", re.IGNORECASE
)
_GPTZERO_LABEL = re.compile(r"(We are [^\n]*?(?:generated|human|mix)[^\n]*)", re.IGNORECASE)


def parse_gptzero(page_text: str) -> DetectorScore | None:
    m = _GPTZERO_SPLIT.search(page_text)
    if not m:
        return None
    ai, mixed, human = (float(x) / 100 for x in m.groups())
    label = _GPTZERO_LABEL.search(page_text)
    # Anything not judged human counts against the text.
    return DetectorScore(
        "gptzero",
        round(1 - human, 4),
        {"ai": ai, "mixed": mixed, "human": human,
         "label": label.group(1).strip() if label else None},
    )


# ---------- browser session ----------

DEFAULT_PROFILE = Path.home() / ".deslopifier" / "browser-profile"


class Browser:
    """One persistent browser profile shared by all web detectors.

    Persistent so cookie banners and site preferences are remembered between
    runs. Visible by default: the sites are more likely to block headless mode.
    """

    def __init__(
        self,
        headless: bool = False,
        profile_dir: Path = DEFAULT_PROFILE,
        executable_path: str | None = None,
        channel: str | None = None,
    ) -> None:
        self.channel = channel
        self.headless = headless
        self.profile_dir = profile_dir
        self.executable_path = executable_path
        self._pw = None
        self._ctx = None
        self._lock = asyncio.Lock()

    async def _ensure(self):
        if self._ctx is None:
            try:
                from playwright.async_api import async_playwright
            except ImportError as exc:
                raise DetectorError(
                    "Web detectors need Playwright: pip install 'deslopifier[web]' "
                    "&& playwright install chromium"
                ) from exc
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            self._pw = await async_playwright().start()
            try:
                self._ctx = await self._pw.chromium.launch_persistent_context(
                    str(self.profile_dir), headless=self.headless,
                    viewport={"width": 1280, "height": 900},
                    executable_path=self.executable_path,
                    channel=self.channel,
                )
            except Exception as exc:
                await self._pw.stop()
                self._pw = None
                raise DetectorError(
                    f"Could not start the browser for the detector checks ({exc}). "
                    "Run `playwright install chromium`, or set DESLOPIFY_BROWSER_PATH to an "
                    "installed Chrome (or DESLOPIFY_BROWSER_CHANNEL=chrome)."
                ) from exc
        return self._ctx

    @asynccontextmanager
    async def page(self) -> AsyncIterator:
        # One check at a time keeps us well inside the free sites' rate limits.
        async with self._lock:
            ctx = await self._ensure()
            page = await ctx.new_page()
            try:
                yield page
            finally:
                await page.close()

    async def aclose(self) -> None:
        if self._ctx is not None:
            await self._ctx.close()
            self._ctx = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None


async def _poll(page, read, parse, timeout_s: float):
    """Poll the page until parse(read()) returns a score or time runs out."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        try:
            score = parse(await read())
        except Exception:
            score = None
        if score is not None:
            return score
        await asyncio.sleep(1.0)
    return None


async def _goto(page, url: str) -> None:
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=45_000)
    except Exception as exc:
        raise DetectorError(f"Could not open {url}: {exc}") from exc


class ZeroGPTWeb:
    name = "zerogpt"
    url = "https://www.zerogpt.com/"
    max_chars = 15_000

    def __init__(self, browser: Browser, timeout_s: float = 60.0) -> None:
        self.browser = browser
        self.timeout_s = timeout_s

    async def score(self, text: str) -> DetectorScore:
        if len(text) > self.max_chars:
            raise DetectorError(f"ZeroGPT's free page takes at most {self.max_chars} characters")
        # The free page now and then never shows a result; a fresh page clears it.
        for attempt in (1, 2):
            score = await self._score_once(text, last=attempt == 2)
            if score is not None:
                return score
        raise DetectorError("ZeroGPT gave no result twice (page changed, captcha, or rate limit?)")

    async def _score_once(self, text: str, last: bool) -> DetectorScore | None:
        async with self.browser.page() as page:
            await _goto(page, self.url)
            box = page.locator("#textArea")
            await box.wait_for(timeout=30_000)
            await box.fill(text)
            await page.locator("button.scoreButton").first.click()
            card = page.locator(".result-card").first
            score = await _poll(page, lambda: card.inner_text(), parse_zerogpt, self.timeout_s)
            if score is not None:
                # ZeroGPT marks the sentences it thinks are AI-written; the targeted
                # filter rewrites just those next round.
                try:
                    flagged = await card.locator("mark.highlight").all_inner_texts()
                except Exception:
                    flagged = []
                score.detail["flagged"] = [f.strip() for f in flagged if f.strip()]
            elif last:
                # Keep evidence of what the page showed when it gave nothing.
                try:
                    await page.screenshot(
                        path=str(self.browser.profile_dir.parent / "zerogpt-fail.png"),
                        full_page=True,
                    )
                except Exception:
                    pass
        return score


class GPTZeroWeb:
    name = "gptzero"
    url = "https://app.gptzero.me/"
    min_chars = 250

    def __init__(self, browser: Browser, timeout_s: float = 90.0) -> None:
        self.browser = browser
        self.timeout_s = timeout_s

    async def score(self, text: str) -> DetectorScore:
        if len(text) < self.min_chars:
            raise DetectorError(f"GPTZero needs at least {self.min_chars} characters")
        async with self.browser.page() as page:
            await _goto(page, self.url)
            editor = page.locator(".ProseMirror").first
            await editor.wait_for(timeout=30_000)
            await editor.click()
            await page.keyboard.press("ControlOrMeta+a")
            await page.keyboard.press("Delete")
            await page.keyboard.insert_text(text)
            await page.get_by_role("button", name=re.compile(r"^\s*Scan\s*$")).last.click()
            score = await _poll(
                page, lambda: page.locator("body").inner_text(), parse_gptzero, self.timeout_s
            )
        if score is None:
            raise DetectorError("GPTZero gave no result (page changed, sign-in, or out of credits?)")
        return score


def build_web_detectors(names: list[str], browser: Browser) -> list:
    known = {"zerogpt": ZeroGPTWeb, "gptzero": GPTZeroWeb}
    out = []
    for n in names:
        n = n.strip().lower()
        if not n:
            continue
        if n not in known:
            raise ValueError(f"Unknown detector {n!r}; choose from {', '.join(known)}")
        out.append(known[n](browser))
    return out
