from deslopifier.filters import RoundContext
from deslopifier.meaning import MeaningCheck
from deslopifier.restructure import ExtractFilter, RestructureFilter, extract_core

EMAIL = """Subject: Proposal to Move Our Weekly Meeting

Hi Team,

I hope this email finds you well. I wanted to reach out to propose moving our weekly team meeting from Monday to Wednesday at 10 am, starting March 6.

As we all know, Mondays can be hectic. Many of us are catching up on emails and planning the week ahead. This can make it challenging to fully engage in our discussions.

Moving the meeting to Wednesday would offer several benefits. It would give everyone time to settle into the week. It would also ensure that our discussions are more productive and focused. Ultimately, I believe this change would enhance our collaboration.

Please let me know your thoughts by Friday. I look forward to hearing from you.

Best regards,
Dana"""


def test_extract_keeps_point_specifics_and_frame():
    out = extract_core(EMAIL)
    assert out.startswith("Subject: Proposal to Move Our Weekly Meeting\n\nHi Team,")
    assert out.rstrip().endswith("Best regards,\nDana")
    assert "Wednesday at 10 am, starting March 6" in out
    assert "by Friday" in out
    assert "enhance our collaboration" not in out
    assert "I hope this email finds you well" not in out
    assert len(out.split()) < len(EMAIL.split()) * 0.7
    body = out.split("Hi Team,")[1].split("Best regards,")[0].strip()
    assert body.count("\n\n") <= 1  # at most two paragraphs


def test_extract_drops_headings():
    text = "## Why it matters\n\nRemote work saves 40 minutes a day of commuting. " \
           "It is important to consider the landscape. Teams at Acme cut office costs by 30%.\n\n" \
           "## Conclusion\n\nOverall, remote work is a valuable journey."
    out = extract_core(text, keep_ratio=0.5)
    assert "##" not in out and "Conclusion" not in out
    assert "40 minutes" in out and "30%" in out


async def test_extract_filter_runs_once():
    f = ExtractFilter()
    once = await f.apply(EMAIL, RoundContext(1))
    assert once != EMAIL
    assert await f.apply(once, RoundContext(2)) == once


class FakeChatLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, system, prompt, *, temperature, min_p=None, logprobs=False):
        self.calls.append((system, prompt))
        return self.replies.pop(0)


async def test_restructure_notes_then_least_predictable_message():
    llm = FakeChatLLM([
        ("POINT: move meeting to Wednesday 10 am\nFACT: starts March 6", None),
        ("Moving the meeting to Wed 10 am from March 6. Mondays are a mess.", -0.9),
        ("Can we do Wednesdays at 10 instead of Monday? From March 6.", -1.6),
        ("Wednesdays instead?", -2.5),  # lost "10" and "6": rejected
    ])
    f = RestructureFilter(llm, examples=["x " * 50], candidates=3)
    out = await f.apply(EMAIL, RoundContext(1))
    assert out.startswith("Can we do Wednesdays")
    assert "DRAFT:" in llm.calls[0][1]
    assert "NOTES:" in llm.calls[1][1] and "EXAMPLE 1:" in llm.calls[1][0]


async def test_restructure_later_rounds_start_from_source_and_reuse_notes():
    llm = FakeChatLLM([("POINT: x", None), ("first try", -1.0), ("second try", -1.0)])
    f = RestructureFilter(llm, candidates=1)
    first = await f.apply(EMAIL, RoundContext(1))
    await f.apply(first, RoundContext(2))
    assert len(llm.calls) == 3  # notes written once
    assert llm.calls[2][1].startswith("NOTES:")


async def test_relaxed_meaning_check_allows_shorter_text():
    strict = MeaningCheck()
    relaxed = MeaningCheck(min_name_recall=0.5, min_number_recall=0.5, max_length_change=None)
    short = extract_core(EMAIL)
    assert not (await strict.check(EMAIL, short)).ok or len(short.split()) > 0.6 * len(EMAIL.split())
    assert (await relaxed.check(EMAIL, short)).ok
    assert not (await relaxed.check(EMAIL, "Hi.")).ok


def test_extract_drops_unmarked_title_lines():
    text = ("The Remote Work Revolution: Pros and Cons for Small Businesses\n\n"
            "Remote work saves 40 minutes a day. Offices cost money.\n\n"
            "The Advantages of Remote Work\n\nA team of 10 can save $3,000 a month on rent.")
    out = extract_core(text, keep_ratio=1.0)
    assert "Revolution" not in out and "Advantages of" not in out
    assert "40 minutes" in out and "$3,000" in out
