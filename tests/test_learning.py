import json

from mypocketai import learning
from mypocketai.classifier import classify
from mypocketai.learning import add_correction, corrections, learned_keywords, load_corrections

# Every test here starts with an empty log and a temporary file,
# thanks to the fixture in conftest.py.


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


def test_correction_is_saved_to_file():
    add_correction("Golden sunset over the sea", "travel")
    saved = json.loads(learning.CORRECTIONS_FILE.read_text(encoding="utf-8"))
    assert saved == [{"description": "Golden sunset over the sea", "category": "travel"}]


def test_learning_survives_restart():
    add_correction("Golden sunset over the sea", "travel")
    corrections.clear()  # simulate closing the program: memory is wiped
    assert classify("Sunset from my balcony") == "uncategorised"

    load_corrections()  # simulate starting the program again
    assert classify("Sunset from my balcony") == "travel"


def test_loading_with_no_file_gives_empty_log():
    load_corrections()
    assert corrections == []
