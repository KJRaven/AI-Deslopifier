from deslopifier.rules import strip_tells


def test_em_dashes_become_commas_and_ranges_hyphens():
    assert strip_tells("Our team — the best — won.") == "Our team, the best, won."
    assert strip_tells("It costs 3–5 dollars.") == "It costs 3-5 dollars."


def test_filler_removed_and_sentence_recapitalized():
    out = strip_tells("It's important to note that the plan works.")
    assert out == "The plan works."


def test_greeting_cliche_removed():
    assert strip_tells("I hope this email finds you well. Quick question.") == "Quick question."


def test_swaps_keep_case():
    assert strip_tells("Leverage the data.") == "Use the data."
    assert strip_tells("We will delve into it.") == "We will look at it."
    assert strip_tells("We did this in order to win.") == "We did this to win."


def test_starters_only_at_sentence_start():
    assert strip_tells("However, it works.") == "But it works."
    assert strip_tells("This, however, is fine.") == "This, however, is fine."
    assert strip_tells("The overall cost is low.") == "The overall cost is low."
    assert strip_tells("Done. In conclusion, it works.") == "Done. It works."
    assert strip_tells("Furthermore, we won.") == "Also, we won."


def test_markdown_and_curly_quotes():
    assert strip_tells("## Title\n\nThis is **key**.") == "Title\n\nThis is key."
    assert strip_tells("“Hi,” she said’s") == "\"Hi,\" she said's"


def test_plain_text_unchanged():
    text = "I went to the shop. It was shut, so I came home.\n\nTomorrow then."
    assert strip_tells(text) == text
