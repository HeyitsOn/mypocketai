# These tests load the CLIP model, so they take a few seconds.
#
# Test images are generated, never real photos. Each one simply shows a
# word in big letters: CLIP learned to read text in images during training,
# which makes these reliable stand-ins for real photos.

import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai.vision import classify_photo, embed_image, search_photos, softmax


def word_image(path, word):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    image.save(path)
    return path


# --- softmax (pure maths, no model needed) ---

def test_softmax_adds_up_to_one():
    assert sum(softmax([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_softmax_keeps_order():
    low, high = softmax([1.0, 5.0])
    assert high > low


def test_softmax_equal_scores_are_equal_probabilities():
    assert softmax([2.0, 2.0, 2.0, 2.0]) == pytest.approx([0.25, 0.25, 0.25, 0.25])


# --- CLIP ---

def test_image_becomes_512_numbers(tmp_path):
    assert len(embed_image(word_image(tmp_path / "a.png", "PIZZA"))) == 512


@pytest.mark.parametrize("word, category", [
    ("PIZZA", "food"),
    ("DOG", "pets"),
    ("LIPSTICK", "beauty"),
    ("BEACH", "travel"),
])
def test_classifies_photo(tmp_path, word, category):
    predicted, probability = classify_photo(word_image(tmp_path / f"{word}.png", word))
    assert predicted == category
    assert 0.0 <= probability <= 1.0


def test_search_finds_matching_photo_first(tmp_path):
    paths = [
        word_image(tmp_path / "pizza.png", "PIZZA"),
        word_image(tmp_path / "dog.png", "DOG"),
        word_image(tmp_path / "beach.png", "BEACH"),
    ]
    _score, best = search_photos("a puppy", paths, top=1)[0]
    assert best.name == "dog.png"
