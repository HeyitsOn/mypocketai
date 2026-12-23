# These tests load the real AI model, so they take a few seconds.

from mypocketai.learning import add_correction
from mypocketai.semantic import classify_semantic


def test_understands_meaning_without_keywords():
    assert classify_semantic("Smoky eye tutorial").category == "beauty"


def test_clear_match_is_sure():
    assert classify_semantic("Smoky eye tutorial").is_sure


def test_unrelated_description_is_uncategorised_and_not_sure():
    result = classify_semantic("Spreadsheet of my work taxes")
    assert result.category == "uncategorised"
    assert not result.is_sure


def test_ambiguous_description_is_not_sure():
    # Half pets, half travel: the AI should ask instead of guessing
    result = classify_semantic("My dog at the beach")
    assert {result.category, result.runner_up} == {"pets", "travel"}
    assert not result.is_sure


def test_reports_closest_example():
    assert classify_semantic("A sleepy kitten").closest_example == "A cat sleeping on the couch"


def test_correction_becomes_an_example():
    # A correction about a *different* lasagne sentence teaches the
    # classifier about lasagne in general
    add_correction("Homemade lasagne for the family", "food")
    result = classify_semantic("Grandma's lasagne")
    assert result.category == "food"
    assert result.closest_example == "Homemade lasagne for the family"
