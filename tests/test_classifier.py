from mypocketai.classifier import classify


def test_single_keyword():
    assert classify("Video of someone applying lipstick") == "beauty"


def test_multiple_keywords():
    assert classify("Pasta recipe with garlic") == "food"


def test_punctuation_is_ignored():
    assert classify("Makeup, tutorial!") == "beauty"


def test_tie_returns_both_categories():
    assert classify("Makeup tutorial at the beach") == "beauty / travel"


def test_no_match_is_uncategorised():
    assert classify("Sunset") == "uncategorised"
