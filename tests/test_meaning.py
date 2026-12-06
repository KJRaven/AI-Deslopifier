from deslopifier.meaning import MeaningCheck, cosine
from deslopifier.text_stats import burstiness, numbers, proper_nouns, split_sentences

ORIGINAL = "We met Alice Chen in Boston on May 3. The budget is $4,500 for 12 people."


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        return [self.vectors.get(t, [0.0, 1.0]) for t in texts]


async def test_accepts_faithful_rewrite():
    ok = "We met up with Alice Chen in Boston on May 3. Budget's $4,500 for 12 people."
    assert (await MeaningCheck().check(ORIGINAL, ok)).ok


async def test_rejects_dropped_number():
    bad = "We met Alice Chen in Boston on May 3. The budget is $4,500 for a dozen people."
    res = await MeaningCheck().check(ORIGINAL, bad)
    assert not res.ok and "12" in res.reason


async def test_rejects_dropped_names():
    bad = "We met someone in a big city on May 3. The budget is $4,500 for 12 people here."
    res = await MeaningCheck().check(ORIGINAL, bad)
    assert not res.ok and "names" in res.reason


async def test_rejects_big_length_change():
    res = await MeaningCheck().check(ORIGINAL, "Short.")
    assert not res.ok and "length" in res.reason


async def test_similarity_threshold_and_original_cached():
    good = "We met Alice Chen in Boston on May 3. Budget is $4,500 for 12 people total."
    drift = "We met Alice Chen in Boston on May 3. The cost is $4,500 for 12 cats today."
    emb = FakeEmbedder({ORIGINAL: [1.0, 0.0], good: [0.99, 0.1], drift: [0.3, 0.95]})
    check = MeaningCheck(embedder=emb, min_similarity=0.85)
    assert (await check.check(ORIGINAL, good)).ok
    res = await check.check(ORIGINAL, drift)
    assert not res.ok and "drifted" in res.reason
    assert emb.calls == 3  # original embedded once, then each candidate


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0


def test_text_stats():
    assert split_sentences("One two. Three four five! Six?") == ["One two.", "Three four five!", "Six?"]
    assert burstiness("Same size here. Same size here. Same size here.") == 0.0
    assert burstiness("Short. This one is a much longer sentence than the first.") > 0.5
    assert numbers(ORIGINAL) == {"3", "4500", "12"}
    assert numbers("It is 3.5% of 1,000.") == {"3.5", "1000"}
    assert {"Alice", "Chen", "Boston", "May"} <= proper_nouns(ORIGINAL)


def test_names_skip_headings_hashtags_placeholders_and_line_starts():
    t = ("## The Pros and Cons of Remote Work\n\nMoving on. We met Alice Chen in Boston.\n"
         "Right now we use Slack.\n\n**Challenges and Navigating Them**\n"
         "Thanks for the [mention 1-2 skills] help.\n\n#CareerGrowth #NewRole")
    assert proper_nouns(t) == {"Alice", "Chen", "Boston", "Slack"}
    assert numbers(t) == set()


def test_contractions_and_possessives_not_names():
    t = "We met. By then I've seen Monday's rush and Tuesday's follow-ups with Alice."
    assert proper_nouns(t) == {"Monday", "Tuesday", "Alice"}
