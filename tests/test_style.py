from deslopifier.style import StyleFilter, load_examples


class FakeChatLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.systems = []

    async def chat(self, system, prompt, *, temperature, min_p, logprobs):
        self.systems.append(system)
        return self.replies.pop(0)

    async def complete(self, *a, **k):
        raise AssertionError("should use chat")


async def test_picks_least_predictable_candidate_that_keeps_numbers():
    llm = FakeChatLLM([("Meet at 3 on Friday.", -0.5),
                       ("Friday at 3 works, see you.", -1.4),
                       ("Friday works, see you.", -2.0)])  # drops "3": rejected
    f = StyleFilter(llm, examples=["a " * 50, "b " * 50], candidates=3)
    out = await f.apply("Let's meet at 3 on Friday.")
    assert out == "Friday at 3 works, see you."
    assert f.last_choice["candidates"] == 2
    assert "EXAMPLE 1:" in llm.systems[0]


async def test_returns_input_when_all_candidates_fail():
    llm = FakeChatLLM([("no numbers", -2.0)])
    assert await StyleFilter(llm, candidates=1).apply("Pay $40 by May 3.") == "Pay $40 by May 3."


def test_load_examples(tmp_path):
    (tmp_path / "a.txt").write_text("word " * 60)
    (tmp_path / "short.txt").write_text("too short")
    assert len(load_examples(tmp_path)) == 1
    assert load_examples(tmp_path / "missing") == []
