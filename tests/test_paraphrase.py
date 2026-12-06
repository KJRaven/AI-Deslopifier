import pytest

from deslopifier.paraphrase import Paraphraser, inline_lists, swap_words
from deslopifier.paraphrase import syntax
from deslopifier.text_stats import numbers

EMAIL = """Subject: Meeting change

Hi Team,

I hope you're all having a great week. I'm writing to propose a small but meaningful change to our weekly meeting, moving it from Monday to Wednesday.

Moving the meeting to Wednesday would offer several benefits:

First, Wednesday tends to be a more stable day for the team. By then, we've had time to process Monday's rush and Tuesday's follow-ups, which means we can come to the meeting better prepared with clearer priorities and more thoughtful input.

I'd love to hear your thoughts—please reply by end of day Thursday.

Best,
[Your Name]"""


def test_deterministic_per_seed_and_varies_across_seeds():
    a = Paraphraser(seed=1, intensity=1.0).rewrite(EMAIL)
    assert a == Paraphraser(seed=1, intensity=1.0).rewrite(EMAIL)
    outs = {Paraphraser(seed=s, intensity=1.0).rewrite(EMAIL) for s in range(6)}
    assert len(outs) > 1


@pytest.mark.parametrize("seed", range(8))
def test_keeps_structure_and_facts(seed):
    out = Paraphraser(seed=seed, intensity=1.0).rewrite(EMAIL)
    assert out.startswith("Subject: Meeting change\n\nHi Team,")
    assert out.rstrip().endswith("Best,\n[Your Name]")
    for word in ("Monday", "Wednesday", "Thursday"):
        assert word in out
    assert "I hope you're all having" not in out          # boilerplate dropped
    assert "small but meaningful" not in out
    assert "First," not in out                            # ordinal signposting removed
    assert "—" not in out and ";" not in out


def test_flagged_sentences_get_rewritten():
    s = "We must utilize innovative strategies in order to foster growth."
    out = Paraphraser(seed=0, intensity=0.0, asides=False).rewrite("Intro here. " + s, flagged=[s])
    assert "utilize" not in out and "innovative" not in out
    # Unflagged at intensity 0, the lexicon only fires 20% of the time.
    kept = sum("innovative" in Paraphraser(seed=k, intensity=0.0, asides=False).rewrite(
        "Intro here. " + s) for k in range(20))
    assert kept >= 10


def test_swap_words_question_fix():
    import random
    out = swap_words("I'd love to hear your thoughts, please reply soon.", random.Random(0), 1.0)
    assert "?" in out and ", please" not in out


def test_inline_lists():
    text = "I can send:\n- The job description\n- My updated resume\n- Notes on projects\n\nThanks."
    out = inline_lists(text)
    assert "the job description, my updated resume and notes on projects." in out.lower()
    assert "- " not in out


def test_syntax_transforms():
    assert syntax.unfront_clause("When meetings run late, we lose focus.") == [
        "We lose focus when meetings run late."]
    assert syntax.front_clause("We moved the date because the venue was booked.") == [
        "Because the venue was booked, we moved the date."]
    assert syntax.passive_to_active("The report was reviewed by the finance team.") == [
        "The finance team reviewed the report."]
    assert syntax.there_is("There are many people who prefer email.") == [
        "Lots of people prefer email."]
    long = ("We spent most of the quarter rebuilding the onboarding flow for new customers, "
            "and the early numbers suggest that people now finish setup much faster than before.")
    parts = syntax.split_long(long)
    assert len(parts) == 2 and parts[0].endswith(".")


def test_numbers_survive_heavy_rewrite():
    text = ("Our Q3 revenue was $4.2 million, which means we grew 12% over Q2. Furthermore, "
            "it is important to note that 3 new clients signed in September.")
    for seed in range(10):
        out = Paraphraser(seed=seed, intensity=1.0).rewrite(text)
        assert numbers(text) <= numbers(out), out


def test_moved_clause_lowercases_common_words():
    from deslopifier.paraphrase import syntax
    syntax.LOWER_WORDS.set(frozenset({"communication"}))
    assert syntax.front_clause("Communication can become more complex when team members are "
                               "dispersed.") == ["When team members are dispersed, communication "
                                                 "can become more complex."]


async def test_fresh_filter_rewrites_its_first_input_each_round():
    from deslopifier.filters import RoundContext
    from deslopifier.paraphrase import ParaphraseFilter
    f = ParaphraseFilter(intensity=0.9, fresh=True)
    src = ("Furthermore, it is important to note that the meeting will be moved. "
           "We utilize the new room because it is larger and it has a projector.")
    a = await f.apply(src, RoundContext(1))
    b = await f.apply(a + " EXTRA", RoundContext(2))
    assert "EXTRA" not in b
