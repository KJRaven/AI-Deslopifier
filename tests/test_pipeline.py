import pytest

from deslopifier.filters import LLMRewriteFilter, _strip_preamble
from deslopifier.pipeline import Pipeline


class FakeLLM:
    def __init__(self, reply=lambda prompt: prompt.upper()):
        self.reply = reply
        self.calls = []

    async def complete(self, system, prompt, *, temperature=0.8):
        self.calls.append(prompt)
        return self.reply(prompt)


async def test_pipeline_runs_each_filter_each_round():
    llm = FakeLLM(lambda p: p + "!")
    result = await Pipeline([LLMRewriteFilter(llm)], rounds=3).run("hi")
    assert result.text == "hi!!!"
    assert result.rounds == 3
    assert [p.round for p in result.passes] == [1, 2, 3]


async def test_empty_output_keeps_previous_text():
    result = await Pipeline([LLMRewriteFilter(FakeLLM(lambda p: "   "))]).run("keep me")
    assert result.text == "keep me"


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
    assert _strip_preamble("Here's a revised version:\nHi") == "Hi"
    assert _strip_preamble("Hello there.") == "Hello there."
