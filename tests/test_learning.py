import pytest

from mypocketai.classifier import classify
from mypocketai.learning import add_correction, corrections, learned_keywords


@pytest.fixture(autouse=True)
def empty_corrections():
    """Give every test a clean corrections log, and clean up afterwards."""
    corrections.clear()
    yield
    corrections.clear()


def test_unknown_word_is_uncategorised_before_learning():
    assert classify("Sunset from my balcony") == "uncategorised"


def test_correction_teaches_new_keyword():
    add_correction("Golden sunset over the sea", "travel")
    assert classify("Sunset from my balcony") == "travel"


def test_stop_words_are_not_learned():
    add_correction("Golden sunset over the sea", "travel")
    assert "the" not in learned_keywords()["travel"]
    assert "over" not in learned_keywords()["travel"]


def test_stop_words_do_not_outvote_real_keywords():
    add_correction("Golden sunset over the sea", "travel")
    add_correction("A photo of the hotel pool", "travel")
    assert classify("The cat on the sofa") == "pets"


def test_correction_can_create_new_category():
    add_correction("Grandma blowing out birthday candles", "family")
    assert classify("Birthday party") == "family"
