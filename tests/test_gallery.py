# These tests use the CLIP model and generated word images,
# with the index stored in a temporary folder (never the real data/).

import os

import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai import gallery


def word_image(path, word):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    image.save(path)
    return path


@pytest.fixture
def photos(tmp_path, monkeypatch):
    """A folder with three fake photos, and an index file in a temporary place."""
    monkeypatch.setattr(gallery, "INDEX_FILE", tmp_path / "index.json")
    folder = tmp_path / "photos"
    folder.mkdir()
    word_image(folder / "pizza.png", "PIZZA")
    word_image(folder / "dog.png", "DOG")
    word_image(folder / "beach.png", "BEACH")
    return folder


def test_scan_indexes_every_photo_with_a_category(photos):
    index, analysed, removed = gallery.scan(photos)
    assert (analysed, removed) == (3, 0)
    assert index["pizza.png"]["category"] == "food"
    assert index["dog.png"]["category"] == "pets"
    assert len(index["dog.png"]["embedding"]) == 512


def test_index_is_saved_to_disk(photos):
    gallery.scan(photos)
    assert set(gallery.load_index()) == {"pizza.png", "dog.png", "beach.png"}


def test_rescan_skips_unchanged_photos(photos):
    gallery.scan(photos)
    _index, analysed, _removed = gallery.scan(photos)
    assert analysed == 0


def test_rescan_analyses_changed_photo(photos):
    gallery.scan(photos)
    word_image(photos / "dog.png", "PIZZA")  # replace the dog with pizza
    stat = (photos / "dog.png").stat()
    os.utime(photos / "dog.png", (stat.st_atime, stat.st_mtime + 10))  # make sure the time changes
    index, analysed, _removed = gallery.scan(photos)
    assert analysed == 1
    assert index["dog.png"]["category"] == "food"


def test_deleted_photo_is_removed_from_index(photos):
    gallery.scan(photos)
    (photos / "beach.png").unlink()
    index, _analysed, removed = gallery.scan(photos)
    assert removed == 1
    assert "beach.png" not in index


def test_users_correction_wins_and_survives_rescan(photos):
    gallery.scan(photos)
    assert gallery.correct("beach.png", "Holiday")
    index, _analysed, _removed = gallery.scan(photos)
    assert index["beach.png"]["category"] == "holiday"
    assert index["beach.png"]["corrected"] is True


def test_correcting_unknown_photo_fails(photos):
    gallery.scan(photos)
    assert gallery.correct("not-there.png", "food") is False


def test_group_by_category(photos):
    index, _analysed, _removed = gallery.scan(photos)
    groups = gallery.by_category(index)
    assert groups["food"] == ["pizza.png"]
    assert groups["pets"] == ["dog.png"]


def test_search_uses_saved_vectors(photos):
    index, _analysed, _removed = gallery.scan(photos)
    _score, best = gallery.search(index, "a puppy", top=1)[0]
    assert best == "dog.png"


def test_scan_never_changes_the_photos(photos):
    before = {p.name: p.read_bytes() for p in photos.iterdir()}
    gallery.scan(photos)
    after = {p.name: p.read_bytes() for p in photos.iterdir()}
    assert before == after
