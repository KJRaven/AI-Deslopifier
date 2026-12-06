from deslopifier.scrub import scrub

T = ("I am writing to inform you that we will not be able to attend. We purchased "
     "approximately 40 units. It is particularly important that you provide the documents, "
     "the receipts, and the forms prior to Friday. The team is ready. We start soon.")


def test_scrub_is_deterministic_and_keeps_facts():
    a, b = scrub(T, 3), scrub(T, 3)
    assert a == b
    assert "40" in a and "Friday" in a


def test_no_half_contractions():
    for seed in range(30):
        out = scrub(T, seed)
        assert "we'll not" not in out.lower() and "i'm not able" not in out.lower()


def test_typos_only_when_asked():
    assert scrub(T, 1) == scrub(T, 1, with_typos=False)
    assert any(scrub(T, s, with_typos=True) != scrub(T, s) for s in range(10))


def test_common_swaps():
    outs = {scrub("We purchased approximately 40 units prior to Friday.", s) for s in range(20)}
    assert "We bought about 40 units before Friday." in outs
