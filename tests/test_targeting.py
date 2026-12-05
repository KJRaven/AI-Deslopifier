from deslopifier.detectors import DetectorScore
from deslopifier.filters import RecomposeFilter, RoundContext, TargetedFilter
from deslopifier.pipeline import Pipeline, _context


class RecordingLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def complete(self, system, prompt, *, temperature=0.8, top_p=None):
        self.calls.append((system, prompt, temperature, top_p))
        return self.reply(system, prompt)


TEXT = "Intro line here. Nothing odd.\n\nWe must leverage synergies. Second line.\n\nBye now."


async def test_targeted_rewrites_only_flagged_paragraphs():
    llm = RecordingLLM(lambda s, p: "We should team up. Second line.")
    ctx = RoundContext(2, flagged=["We must leverage synergies."], flags_available=True)
    out = await TargetedFilter(llm).apply(TEXT, ctx)
    assert out == "Intro line here. Nothing odd.\n\nWe should team up. Second line.\n\nBye now."
    assert len(llm.calls) == 1
    assert "We must leverage synergies." in llm.calls[0][1]


async def test_targeted_noop_without_flags():
    llm = RecordingLLM(lambda s, p: "x")
    assert await TargetedFilter(llm).apply(TEXT, RoundContext(2)) == TEXT
    assert llm.calls == []


async def test_recompose_runs_round_one_then_defers_to_targeting():
    llm = RecordingLLM(lambda s, p: "- notes" if "terse notes" in s else "Fresh text.")
    f = RecomposeFilter(llm)
    assert await f.apply(TEXT, RoundContext(1)) == "Fresh text."
    assert len(llm.calls) == 2  # notes, then compose
    assert "About 13 words" in llm.calls[1][1] and llm.calls[1][3] == 0.95
    # Later round with flag data: leave it to the targeted filter.
    assert await f.apply(TEXT, RoundContext(2, flags_available=True)) == TEXT
    # Later round with no flag data: rebuild again.
    assert await f.apply(TEXT, RoundContext(2)) == "Fresh text."


def test_context_collects_flags():
    scores = [DetectorScore("zerogpt", 0.9, {"flagged": ["A.", "B."]}),
              DetectorScore("gptzero", 0.9, {"human": 0.1})]
    ctx = _context(3, scores)
    assert ctx.flagged == ["A.", "B."] and ctx.flags_available and ctx.round == 3
    assert not _context(1, [DetectorScore("x", 0.5)]).flags_available


class FlagDetector:
    name = "zerogpt"

    def __init__(self):
        self.n = 0

    async def score(self, text):
        self.n += 1
        if "team up" in text:
            return DetectorScore("zerogpt", 0.05, {"flagged": []})
        return DetectorScore("zerogpt", 0.9, {"flagged": ["We must leverage synergies."]})


async def test_pipeline_feeds_flags_to_targeted_filter_and_keeps_history():
    llm = RecordingLLM(lambda s, p: "We should team up. Second line.")
    result = await Pipeline([TargetedFilter(llm)], rounds=3, detectors=[FlagDetector()]).run(TEXT)
    assert result.passed and result.rounds == 1
    assert "We should team up." in result.text
    assert result.history == [result.text]
    assert result.to_dict()["scores"][0][0]["detail"]["flagged"] == 1
