# These tests use the CLIP model and generated word images,
# with the index stored in a temporary folder (never the real data/).

import os

import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai import gallery, vision
from tests.test_speech import make_video_with_speech
from tests.test_videos import make_video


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
    assert gallery.correct("beach.png", "Holiday") is not None
    index, _analysed, _removed = gallery.scan(photos)
    assert index["beach.png"]["category"] == "holiday"
    assert index["beach.png"]["corrected"] is True


def test_correcting_unknown_photo_fails(photos):
    gallery.scan(photos)
    assert gallery.correct("not-there.png", "food") is None


# --- speech in videos ---

def test_video_speech_is_indexed_and_searchable(photos):
    make_video_with_speech(photos / "tutorial.mp4")
    make_video(photos / "silent.mp4", ["DOG"] * 2)
    index, _analysed, _removed = gallery.scan(photos)

    assert any("eyeliner" in s["text"].lower() for s in index["tutorial.mp4"]["speech"])
    assert index["silent.mp4"]["speech"] == []

    heard = gallery.search_speech(index, "someone explaining how to apply makeup")
    assert [name for _score, name, _seconds, _text in heard] == ["tutorial.mp4"]
    _score, _name, seconds, text = heard[0]
    assert "eyeliner" in text.lower()
    assert seconds is not None


def blank_vector(tmp_path):
    """The CLIP vector of a plain white picture: CLIP can't tell what it is."""
    path = tmp_path / "blank.png"
    Image.new("RGB", (400, 300), "white").save(path)
    return vision.embed_image(path)


def test_clear_speech_decides_when_picture_is_unsure(tmp_path):
    spoken = [{"start": 2.0, "end": 5.0, "text": "Today I will show you how to apply eyeliner."}]
    category, confidence, decided_by = gallery.decide_category(blank_vector(tmp_path), spoken)
    assert confidence < vision.CONFIDENCE_THRESHOLD  # the picture alone was unsure
    assert (category, decided_by) == ("beauty", "speech")


def test_small_talk_does_not_decide(tmp_path):
    spoken = [{"start": 0.0, "end": 3.0, "text": "Hi Mom, can you hear me? I'll call you back later."}]
    _category, _confidence, decided_by = gallery.decide_category(blank_vector(tmp_path), spoken)
    assert decided_by == "picture"


def test_sure_picture_is_not_overruled_by_speech(photos):
    word_image(photos / "pizza2.png", "PIZZA")
    spoken = [{"start": 0.0, "end": 3.0, "text": "Today I will show you how to apply eyeliner."}]
    category, _confidence, decided_by = gallery.decide_category(
        vision.embed_image(photos / "pizza2.png"), spoken
    )
    assert (category, decided_by) == ("food", "picture")


def test_speech_video_is_categorised_and_not_flagged(photos):
    make_video_with_speech(photos / "tutorial.mp4")  # white screen + eyeliner talk
    index, _analysed, _removed = gallery.scan(photos)
    entry = index["tutorial.mp4"]
    assert (entry["category"], entry["decided_by"]) == ("beauty", "speech")
    assert "tutorial.mp4" not in gallery.needs_review(index)


def test_speech_search_ignores_unrelated_queries(photos):
    make_video_with_speech(photos / "tutorial.mp4")
    index, _analysed, _removed = gallery.scan(photos)
    assert gallery.search_speech(index, "renewing my car insurance") == []


# --- learning from photo corrections ---

def test_correction_with_nothing_else_to_move_still_counts_as_found(photos):
    gallery.scan(photos)
    assert gallery.correct("pizza.png", "food") == []  # found, nothing else moved


def test_new_category_is_learned_and_applied_to_other_photos(photos):
    word_image(photos / "grandma.png", "GRANDMA")
    word_image(photos / "grandpa.png", "GRANDPA")
    index, _analysed, _removed = gallery.scan(photos)
    assert index["grandpa.png"]["category"] != "family"  # no such category yet

    moved = gallery.correct("grandma.png", "family")
    assert moved == ["grandpa.png"]
    index = gallery.load_index()
    assert index["grandpa.png"]["category"] == "family"
    assert index["grandpa.png"]["corrected"] is False  # the AI's choice, not the user's
    assert index["pizza.png"]["category"] == "food"    # unrelated photos stay put


def test_new_photos_can_use_a_learned_category(photos):
    word_image(photos / "grandma.png", "GRANDMA")
    gallery.scan(photos)
    gallery.correct("grandma.png", "family")
    word_image(photos / "grandpa.png", "GRANDPA")  # arrives later
    index, _analysed, _removed = gallery.scan(photos)
    assert index["grandpa.png"]["category"] == "family"


def test_relearning_never_overrides_the_user(photos):
    gallery.scan(photos)
    gallery.correct("dog.png", "travel")  # odd, but the user decides
    gallery.correct("beach.png", "family")
    assert gallery.load_index()["dog.png"]["category"] == "travel"


def test_group_by_category(photos):
    index, _analysed, _removed = gallery.scan(photos)
    groups = gallery.by_category(index)
    assert groups["food"] == ["pizza.png"]
    assert groups["pets"] == ["dog.png"]


def test_search_uses_saved_vectors(photos):
    index, _analysed, _removed = gallery.scan(photos)
    _score, best, seconds = gallery.search(index, "a puppy", top=1)[0]
    assert best == "dog.png"
    assert seconds is None  # photos have no "moment"


def test_broken_file_is_skipped_not_crashed(photos):
    (photos / "broken.jpg").write_text("not really an image")
    index, analysed, _removed = gallery.scan(photos)
    assert analysed == 3
    assert "broken.jpg" not in index


# --- videos in the gallery ---

def test_scan_indexes_videos_too(photos):
    make_video(photos / "makeup.mp4", ["LIPSTICK"] * 4)
    index, analysed, _removed = gallery.scan(photos)
    assert analysed == 4
    entry = index["makeup.mp4"]
    assert entry["kind"] == "video"
    assert entry["category"] == "beauty"
    assert len(entry["frames"]) == 8


def test_search_finds_video_and_its_best_moment(photos):
    make_video(photos / "holiday.mp4", ["BEACH"] * 4 + ["DOG"] * 4)
    (photos / "dog.png").unlink()  # so the video is the only dog
    index, _analysed, _removed = gallery.scan(photos)
    _score, best, seconds = gallery.search(index, "a puppy", top=1)[0]
    assert best == "holiday.mp4"
    assert seconds >= 4  # the dog part of the video


def test_list_groups_photos_and_videos_together(photos):
    make_video(photos / "dinner.mp4", ["PIZZA"] * 4)
    index, _analysed, _removed = gallery.scan(photos)
    assert gallery.by_category(index)["food"] == ["dinner.mp4", "pizza.png"]


def test_scan_never_changes_the_photos(photos):
    before = {p.name: p.read_bytes() for p in photos.iterdir()}
    gallery.scan(photos)
    after = {p.name: p.read_bytes() for p in photos.iterdir()}
    assert before == after
