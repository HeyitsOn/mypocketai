import pytest

from mypocketai.classifier import classify_with_confidence
from mypocketai.learning import add_correction


def test_no_match_has_zero_confidence():
    assert classify_with_confidence("Sunset") == ("uncategorised", 0.0)


def test_only_one_category_matches_is_fully_confident():
    assert classify_with_confidence("Pasta recipe with garlic") == ("food", 1.0)


def test_tie_is_fifty_percent():
    assert classify_with_confidence("Makeup tutorial at the beach") == ("beauty / travel", 0.5)


def test_mixed_evidence_gives_share_of_matches():
    # travel matches "beach" and "airport", pets matches "dog": 2 out of 3
    category, confidence = classify_with_confidence("Dog at the beach airport")
    assert category == "travel"
    assert confidence == pytest.approx(2 / 3)


def test_conflicting_correction_lowers_confidence():
    assert classify_with_confidence("Sunny beach") == ("travel", 1.0)
    add_correction("My dog at the beach", "pets")
    assert classify_with_confidence("Sunny beach") == ("pets / travel", 0.5)
