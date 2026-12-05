import pytest

from deslopifier.filters import LLMRewriteFilter, RhythmFilter, RulesFilter, _strip_preamble
from deslopifier.meaning import CheckResult
from deslopifier.pipeline import Pipeline


class FakeLLM:
    def __init__(self, reply=lambda prompt: prompt.upper()):
        self.reply = reply
        self.calls = []

    async def complete(self, system, prompt, *, temperature=0.8):
        self.calls.append(prompt)
        return self.reply(prompt)


class ScriptedCheck:
    """Accepts or rejects candidates by a predicate."""

    def __init__(self, accept):
        self.accept = accept

    async def check(self, original, candidate):
        return CheckResult(True) if self.accept(candidate) else CheckResult(False, "nope")


async def test_pipeline_runs_each_filter_each_round():
    llm = FakeLLM(lambda p: p + "!")
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=3).run("hi")
    assert result.text == "hi!!!"
    assert result.rounds == 3
    assert [p.round for p in result.passes] == [1, 2, 3]


async def test_empty_output_keeps_previous_text():
    result = await Pipeline([LLMRewriteFilter(FakeLLM(lambda p: "   "))]).run("keep me")
    assert result.text == "keep me"
    assert result.passes[0].accepted is False


async def test_rejected_rewrite_is_retried_then_kept_out():
    replies = iter(["bad one", "good one"])
    llm = FakeLLM(lambda p: next(replies))
    check = ScriptedCheck(lambda c: c.startswith("good"))
    result = await Pipeline([LLMRewriteFilter(llm)], meaning_check=check, retries=1).run("start")
    assert result.text == "good one"
    assert result.passes[0].attempts == 2


async def test_all_attempts_rejected_keeps_last_good_text():
    llm = FakeLLM(lambda p: "drifted")
    check = ScriptedCheck(lambda c: False)
    result = await Pipeline([LLMRewriteFilter(llm)], meaning_check=check, retries=2).run("start")
    assert result.text == "start"
    rec = result.passes[0]
    assert (rec.accepted, rec.attempts, rec.note) == (False, 3, "nope")


async def test_rules_filter_not_checked():
    check = ScriptedCheck(lambda c: False)
    result = await Pipeline([RulesFilter()], meaning_check=check).run("We leverage it.")
    assert result.text == "We use it."


async def test_rhythm_skips_model_when_already_varied():
    llm = FakeLLM()
    varied = "Short. This one is a much longer sentence than the first one was."
    assert await RhythmFilter(llm).apply(varied) == varied
    assert llm.calls == []
    flat = "Same size here. Same size here. Same size here."
    await RhythmFilter(llm).apply(flat)
    assert llm.calls == [flat]


async def test_empty_input_rejected():
    with pytest.raises(ValueError):
        await Pipeline([LLMRewriteFilter(FakeLLM())]).run("  ")


def test_needs_filters_and_rounds():
    with pytest.raises(ValueError):
        Pipeline([])
    with pytest.raises(ValueError):
        Pipeline([LLMRewriteFilter(FakeLLM())], rounds=0)


def test_strip_preamble():
    assert _strip_preamble("Here is the rewritten text:\n\nHello there.") == "Hello there."
    assert _strip_preamble("Sure! Here's a revised version:\nHi") == "Hi"
    assert _strip_preamble('"Hello there."') == "Hello there."
    assert _strip_preamble("Hello there.") == "Hello there."
