# These tests load the real AI model, so they take a few seconds.

from mypocketai.learning import add_correction
from mypocketai.semantic import classify_semantic


def test_understands_meaning_without_keywords():
    category, _similarity, _closest = classify_semantic("Smoky eye tutorial")
    assert category == "beauty"


def test_unrelated_description_is_uncategorised():
    category, _similarity, _closest = classify_semantic("Spreadsheet of my work taxes")
    assert category == "uncategorised"


def test_reports_closest_example():
    _category, _similarity, closest = classify_semantic("A sleepy kitten")
    assert closest == "A cat sleeping on the couch"


def test_correction_becomes_an_example():
    # A correction about a *different* lasagne sentence teaches the
    # classifier about lasagne in general
    add_correction("Homemade lasagne for the family", "food")
    assert classify_semantic("Grandma's lasagne")[0] == "food"
